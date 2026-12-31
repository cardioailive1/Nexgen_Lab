"""AdamW with its two moment tensors stored in FP8 (EXPERIMENTAL).

Adam keeps two extra numbers per parameter (m and v). In float32 that is 8 bytes per parameter, more than the weights. Here both are stored as FP8 E4M3
(1 byte each) with one float32 scale per block of 128 values: about 2.03 bytes per parameter, roughly 4x less than float32 state.

Why stochastic rounding: v changes by about 0.1% per step (beta2 = 0.999), far below the 6% spacing of FP8 values, so ordinary rounding would freeze it.
Rounding up or down at random, with probability proportional to the distance, keeps the stored value right ON AVERAGE (tested), at the cost of noise.
The update itself is computed in float32 and the weights are untouched (stay in their own dtype).

Honest status: tested on CPU against torch's AdamW on a tiny model (it trains to a similar loss) and for memory, unbiased rounding and checkpoint
round-trips. NOT tested: large models, long runs, GPUs. 8-bit optimizer state is a known technique but it can hurt convergence on some models;
compare a short run against AdamW before relying on it. Not supported: FSDP/DTensor weights (shard_dense), sparse gradients.
Checkpoint note: state is saved as uint8 (the FP8 bits) so torch does not cast it when loading.
"""
import math

import torch

E4M3_MAX = 448.0
BLOCK = 128


def stochastic_round_e4m3(x, gen=None):
    """x (float32, already scaled into [-448, 448]) rounded to a value E4M3 can store, rounding up or down at random so that E[result] = x. Returns uint8 bits."""
    ax = x.abs()
    e = torch.floor(torch.log2(ax.clamp(min=2.0 ** -9))).clamp(min=-6)          # E4M3: 3 mantissa bits, smallest normal exponent -6 (subnormals share its spacing)
    step = torch.exp2(e - 3)
    noise = torch.rand(ax.shape, device=ax.device, generator=gen) if gen is not None else torch.rand_like(ax)
    r = torch.floor(ax / step + noise) * step
    r = r.clamp(max=E4M3_MAX)
    return (r * x.sign()).to(torch.float8_e4m3fn).view(torch.uint8)


def _blocks(t):
    n = t.numel()
    pad = (-n) % BLOCK
    f = t.reshape(-1).float()
    if pad:
        f = torch.cat([f, f.new_zeros(pad)])
    return f.view(-1, BLOCK), n


def quantize_blocks(t, gen=None):
    b, n = _blocks(t)
    scale = (b.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp(min=1e-30)
    return stochastic_round_e4m3(b / scale, gen), scale.squeeze(1)


def dequantize_blocks(q, scale, n, shape):
    return (q.view(torch.float8_e4m3fn).float() * scale[:, None]).reshape(-1)[:n].reshape(shape)


class Fp8AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, seed=None, shared_seed=12345):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        if seed is not None:
            torch.manual_seed(seed)
        self.rank_local = set()             # ids of params that exist on one rank only (experts); everything else is replicated and must round identically on every rank
        self.shared_seed = shared_seed
        self._shared_gen = {}

    def set_rank_local(self, params):
        """Tell the optimizer which params live on a single rank (the experts). The other (replicated) params draw their stochastic-rounding noise from a
        generator seeded the same on every rank, so the replicas stay identical; rank-local ones use the per-rank global seed."""
        self.rank_local = {id(p) for p in params}

    def _gen(self, p):
        if id(p) in self.rank_local:
            return None
        key = str(p.device)
        if key not in self._shared_gen:
            self._shared_gen[key] = torch.Generator(device=p.device).manual_seed(self.shared_seed)
        return self._shared_gen[key]

    def _direction(self, p, grad, group, b1, b2):
        """Advance p's FP8 Adam moments with `grad`; returns the float32 Adam update direction."""
        gen = self._gen(p)
        st = self.state[p]
        if not st:
            z = torch.zeros(p.shape, device=p.device)
            st['step'] = 0
            st['m_q'], st['m_s'] = quantize_blocks(z)
            st['v_q'], st['v_s'] = quantize_blocks(z)
        st['step'] += 1
        t = st['step']
        g = grad.float()
        m = dequantize_blocks(st['m_q'], st['m_s'], p.numel(), p.shape)
        v = dequantize_blocks(st['v_q'], st['v_s'], p.numel(), p.shape)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        st['m_q'], st['m_s'] = quantize_blocks(m, gen)
        st['v_q'], st['v_s'] = quantize_blocks(v, gen)
        # the update uses the exact float32 values just computed (the stored copy is the rounded one)
        return (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + group['eps'])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                if hasattr(p, 'to_local'):
                    raise RuntimeError('Fp8AdamW does not support FSDP/DTensor weights (shard_dense); use optimizer: adamw')
                if p.grad.is_sparse:
                    raise RuntimeError('Fp8AdamW does not support sparse gradients')
                upd = self._direction(p, p.grad, group, b1, b2)
                if group['weight_decay']:
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_((-group['lr'] * upd).to(p.dtype))
        return loss

    def state_bytes(self):
        """(bytes of optimizer state held, bytes the same state would take in float32)."""
        held = full = 0
        for st in self.state.values():
            for k in ('m_q', 'm_s', 'v_q', 'v_s'):
                if k in st:
                    held += st[k].numel() * st[k].element_size()
            full += 2 * 4 * st['m_q'].numel() if 'm_q' in st else 0
        return held, full

    def load_state_dict(self, sd):
        """Own loader: torch's would cast the float32 scales to the weights' dtype. Everything is put back as saved, on the weights' device."""
        groups = sd['param_groups']
        params = [p for g in self.param_groups for p in g['params']]
        for g, sg in zip(self.param_groups, groups):
            g.update({k: v for k, v in sg.items() if k != 'params'})
        self.state.clear()
        for i, st in sd['state'].items():
            p = params[int(i)]
            self.state[p] = {k: (v.to(p.device) if torch.is_tensor(v) else v) for k, v in st.items()}
