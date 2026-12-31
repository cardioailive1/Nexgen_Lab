"""FP8 trainable master weights (EXPERIMENTAL): the weight you train is itself stored in FP8, 1 byte per value plus a float32 scale per row.

Normal mixed precision keeps a float32 (or bf16) master copy of every weight. Here the stored weight is FP8 (E4M3, one scale per row), and an update is applied
to it with STOCHASTIC rounding, so that small updates are not lost but happen on average (E[new weight] = the exact updated value). To keep the scale from
re-rounding all values at every step, a row keeps its scale until its largest value leaves the range [1/4, 1] of the FP8 maximum.

How it fits PyTorch (a "gradient sink"):
  - The module's weight Parameter stays, but holds no data: a 1-value tensor expanded to the full shape (so shapes and counts are right and it costs ~0 memory).
    The FP8 bytes (`<name>_q`) and row scales (`<name>_s`) are buffers of the module.
  - The forward pass dequantises the rows into a normal tensor with `sink_weight`; its backward writes the weight gradient straight into `param.grad`
    (allocated on first use, accumulated across micro-batches). So gradient sync, clipping and accumulation work unchanged, on `param.grad`.
  - `Fp8MasterAdamW` reads `param.grad`, advances FP8 Adam moments (fp8_optim.py) and writes the new weight into the FP8 bytes. A normal optimizer on these
    parameters would update the dummy value and change nothing: `check_optimizer` refuses that.
Memory per weight: 1 B weight + 2 B gradient (bf16 grad) + ~2 B Adam state = ~5 B, against 4 (fp32 weight) + 2 + 8 = 14 B for fp32 weights with fp32 Adam
(or 6 B with a bf16 weight and FP8 Adam). The gradient is the next-largest cost; it is not reduced here.
Covers: Fp8Linear layers (attention, head, tower, router projections) and the experts (expert_impl: loop only). Other weights (embeddings, norms, plain
nn.Linear, gates) stay normal. Not supported with shard_dense. Tested on CPU only; whether training to quality works at scale is NOT shown.
"""
import torch
import torch.nn as nn

from fp8_store import quantize_rows, dequantize_rows
from fp8_optim import Fp8AdamW, BLOCK

E4M3_MAX = 448.0


class _Sink(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sink, q, s, idx, dtype):
        ctx.sink, ctx.idx = sink, idx
        qq, ss = (q, s) if idx is None else (q[idx], s[idx])
        return dequantize_rows(qq, ss, dtype)

    @staticmethod
    def backward(ctx, g):
        p, idx = ctx.sink, ctx.idx
        if p.grad is None:
            p.grad = torch.zeros(p.shape, dtype=g.dtype, device=g.device)
        if idx is None:
            p.grad += g.to(p.grad.dtype)
        else:
            p.grad[idx] += g.to(p.grad.dtype)
        return None, None, None, None, None


def sink_weight(module, name, idx=None, dtype=torch.float32):
    """The weight `name` (optionally one expert `idx`) as a normal tensor whose gradient lands in module.<name>.grad."""
    return _Sink.apply(getattr(module, name), getattr(module, name + '_q'), getattr(module, name + '_s'), idx, dtype)


def _flag(module, name, shared):
    p = getattr(module, name)
    p._fp8_master = (module, name)
    p._fp8_master_shared = shared                           # replicated across ranks (dense) or this rank's own (experts)


def _install_state_hooks(module, names):
    """Checkpoints hold the FP8 bytes and scales (buffers), not the placeholder weight. A normal checkpoint (with `name`) is quantised on load."""
    def save_hook(mod, sd, prefix, md):
        for n in names:
            sd.pop(prefix + n, None)

    def load_pre(sd, prefix, md, strict, missing, unexpected, errors):
        module._master_prefix = prefix
        for n in names:
            if prefix + n + '_q' not in sd and prefix + n in sd:
                sd[prefix + n + '_q'], sd[prefix + n + '_s'] = quantize_rows(sd[prefix + n])
            sd.pop(prefix + n, None)

    def load_post(mod, incompatible):
        pre = getattr(mod, '_master_prefix', None)
        if pre is not None:
            incompatible.missing_keys[:] = [k for k in incompatible.missing_keys if k not in {pre + n for n in names}]
    module.register_state_dict_post_hook(save_hook)
    module._register_load_state_dict_pre_hook(load_pre)
    module.register_load_state_dict_post_hook(load_post)


def _convert(module, names, shared):
    for n in names:
        p = getattr(module, n)
        q, s = quantize_rows(p.data)
        module.register_buffer(n + '_q', q); module.register_buffer(n + '_s', s)
        dummy = nn.Parameter(torch.zeros(1, device=p.device).expand(p.shape), requires_grad=True)
        setattr(module, n, dummy)
        _flag(module, n, shared)
    module.master = True
    _install_state_hooks(module, names)


def convert_to_master(model):
    """Turn the Fp8Linear layers and the experts of `model` (in place) into FP8 master weights. Call AFTER initialisation (and after moving to the device),
    BEFORE building the optimizer. Returns the number of weight values converted."""
    from fp8_linear import Fp8Linear
    from moe_model import Experts
    n = 0
    for m in model.modules():
        if isinstance(m, Fp8Linear) and not getattr(m, 'master', False):
            n += m.weight.numel(); _convert(m, ['weight'], shared=True)
        elif isinstance(m, Experts) and not getattr(m, 'master', False):
            if m.stored:
                raise ValueError('experts are already frozen FP8 (store_fp8): they cannot also be trainable masters')
            n += sum(getattr(m, k).numel() for k in ('w1', 'w3', 'w2')); _convert(m, ['w1', 'w3', 'w2'], shared=False)
    if n == 0:
        raise ValueError('nothing to convert: fp8_master_weights needs attn/head/tower/router_fp8_real or expert_fp8_real')
    return n


def master_params(model):
    return [p for p in model.parameters() if hasattr(p, '_fp8_master')]


def check_optimizer(opt, model):
    """Refuse an optimizer that would silently train nothing: master weights must be stepped by Fp8MasterAdamW."""
    if master_params(model) and not isinstance(opt, Fp8MasterAdamW):
        raise ValueError('this model has FP8 master weights; a normal optimizer would update the placeholder values and change nothing. Use Fp8MasterAdamW.')


def _sr_round(x, gen):
    from fp8_optim import stochastic_round_e4m3
    return stochastic_round_e4m3(x, gen)


class Fp8MasterAdamW(Fp8AdamW):
    """AdamW for FP8 master weights (and ordinary parameters too: those get the plain FP8-moment AdamW step of the parent class)."""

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
                    raise RuntimeError('FP8 master weights do not support FSDP/DTensor weights (shard_dense)')
                upd = self._direction(p, p.grad, group, b1, b2)
                if not hasattr(p, '_fp8_master'):
                    if group['weight_decay']:
                        p.mul_(1 - group['lr'] * group['weight_decay'])
                    p.add_((-group['lr'] * upd).to(p.dtype))
                    continue
                mod, name = p._fp8_master
                q, s = getattr(mod, name + '_q'), getattr(mod, name + '_s')
                w = dequantize_rows(q, s)
                if group['weight_decay']:
                    w = w * (1 - group['lr'] * group['weight_decay'])
                w = w - group['lr'] * upd
                amax = w.abs().amax(dim=-1)
                lo, hi = s * E4M3_MAX * 0.25, s * E4M3_MAX                       # keep the scale while the row fits in [1/4, 1] of the range
                keep = (amax <= hi) & (amax >= lo)
                new_s = torch.where(keep, s, (amax / E4M3_MAX).clamp(min=1e-30))
                gen = self._gen(p)
                q_new = _sr_round((w / new_s.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX), gen)
                q.copy_(q_new.reshape(q.shape)); s.copy_(new_s)
        return loss
