"""REAL FP8 matrix multiplies for the expert layers, through torch._scaled_mm (PyTorch's own FP8 GEMM; no extra library).

This is different from `expert_fp8` (an emulation that rounds to FP8 and multiplies in higher precision). Here the multiply itself runs on FP8 inputs:
  forward   y  = x @ w            x, w quantised to E4M3 (one scale per tensor, from the current max, "dynamic scaling")
  backward  dx = g @ w^T          g quantised to E5M2 (more range for gradients), w as saved
            dw = x^T @ g
Results come back in the input's dtype (bf16 on GPU). Weights stay in their normal dtype; only the multiply is FP8.

Hardware: the GPU kernels exist on compute capability 8.9 and up (H100/H200 = 9.0, L40S/RTX 40 = 8.9). An A100 (8.0) cannot run them. Every matrix dimension
must be a multiple of 16 (rows are padded here; d_model and expert_dim are checked by `check_fp8`).

STATUS: the numerics (forward, backward, scaling, padding) are tested on CPU, where torch._scaled_mm also runs. NOT tested: the CUDA kernels, speed, and
whether training converges at scale with FP8. `fp8_check.py` is the script to run once on an H100 pod: it measures all of that.
"""
import torch

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
MAX = {E4M3: 448.0, E5M2: 57344.0}


def fp8_available(device):
    """True if real FP8 matmuls can run on this device (a CUDA GPU with compute capability >= 8.9; the CPU build is allowed so the maths can be tested)."""
    device = torch.device(device)
    if device.type == 'cpu':
        return hasattr(torch, '_scaled_mm') and hasattr(torch, 'float8_e4m3fn')
    if device.type == 'cuda' and torch.cuda.is_available():
        return torch.cuda.get_device_capability(device) >= (8, 9) and hasattr(torch, '_scaled_mm')
    return False


def check_fp8(d_model, expert_dim, device):
    """Raise a clear error if real FP8 cannot be used for these sizes on this device (nothing falls back silently)."""
    if not fp8_available(device):
        raise RuntimeError('expert_fp8_real needs a CUDA GPU with compute capability 8.9 or higher (H100, H200, L40S, RTX 40xx); %s cannot run FP8 matmuls.' % (
            torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == 'cuda' and torch.cuda.is_available() else str(device)))
    if d_model % 16 or expert_dim % 16:
        raise RuntimeError('expert_fp8_real needs d_model (%d) and expert_dim (%d) to be multiples of 16.' % (d_model, expert_dim))


KIND = {'x': 0, 'w': 1, 'g': 2}


class DelayedScale(torch.nn.Module):
    """Delayed scaling: the FP8 scale of a tensor comes from the largest absolute value seen in the last `history` calls, not from the tensor being
    quantised now. That saves the max-reduction on the critical path of every matmul and is what FP8 training libraries do. The price: if a tensor
    suddenly grows past its history, the overshoot is clipped to the FP8 maximum for that call (and the history catches up for the next one).
    One history per (kind of tensor: input x, weight w, gradient g) and per slot. The histories are buffers, so they are saved in checkpoints.
    They are updated only in training mode (model.train()), not in eval. With activation checkpointing the recompute pass records the same maximum a second time,
    which is harmless. Not supported together with FSDP-sharded dense weights (the histories would differ between ranks)."""

    def __init__(self, n_slots=1, history=16):
        super().__init__()
        self.register_buffer('hist', torch.zeros(3, n_slots, history))

    def amax_for(self, kind, slot, t):
        cur = t.detach().abs().amax().float()
        h = self.hist[KIND[kind], slot]
        ref = h.max()
        use = torch.where(ref > 0, ref, cur)                           # first call: no history yet, use the current value
        if self.training:                                              # (inside an autograd Function, grad mode is off, so the module mode decides)
            self.hist[KIND[kind], slot] = torch.cat([cur.reshape(1), h[:-1]])
        return use.clamp(min=1e-12)


def quantize(t, dtype, scaler=None, kind='x', slot=0):
    """(t in FP8, the float32 scale such that t ~= q * scale). The scale comes from the current absolute maximum (dynamic scaling) or, with a DelayedScale,
    from its history."""
    amax = t.detach().abs().amax().float().clamp(min=1e-12) if scaler is None else scaler.amax_for(kind, slot, t)
    inv = MAX[dtype] / amax                                            # multiply by inv to fill the FP8 range
    q = (t.float() * inv).clamp(-MAX[dtype], MAX[dtype]).to(dtype)
    return q, (1.0 / inv).reshape(())


def _mm(a_q, a_scale, b_q_colmajor, b_scale, out_dtype):
    return torch._scaled_mm(a_q, b_q_colmajor, scale_a=a_scale, scale_b=b_scale, out_dtype=out_dtype)


def _colmajor(q):
    """The (K, N) matrix `q` laid out column-major, as _scaled_mm wants its second operand."""
    return q.t().contiguous().t()


def fp8_fwd(x, w, scaler=None, slot=0):
    """y = x @ w with FP8 inputs (x (M,K), w (K,N)); returns (y, what backward needs). M is padded to a multiple of 16."""
    M, K = x.shape
    pad = (-M) % 16
    xp = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x
    xq, sx = quantize(xp, E4M3, scaler, 'x', slot)
    wq, sw = quantize(w, E4M3, scaler, 'w', slot)
    y = _mm(xq, sx, _colmajor(wq), sw, x.dtype)
    return (y[:M] if pad else y), (xq, sx, wq, sw, M, pad, x.dtype, w.dtype)


def fp8_bwd(saved, g, scaler=None, slot=0, need_dw=True):
    """(dx, dw) for y = x @ w: gradients quantised to E5M2, the saved E4M3 x and w reused."""
    xq, sx, wq, sw, M, pad, xdt, wdt = saved
    gp = torch.nn.functional.pad(g, (0, 0, 0, pad)) if pad else g          # padded rows are zeros, so they add nothing to dw
    gq, sg = quantize(gp, E5M2, scaler, 'g', slot)
    dx = _mm(gq, sg, wq.t(), sw, xdt)                                       # wq is (K, N) row-major, so wq.t() is already the (N, K) column-major operand
    dw = _mm(xq.t().contiguous(), sx, _colmajor(gq), sg, wdt) if need_dw else None
    return (dx[:M] if pad else dx), dw


class Fp8Matmul(torch.autograd.Function):
    """y = x @ w with FP8 multiplies. x: (M, K), w: (K, N); M is padded to a multiple of 16 internally; K and N must be multiples of 16."""

    @staticmethod
    def forward(ctx, x, w, scaler=None, slot=0):
        y, saved = fp8_fwd(x, w, scaler, slot)
        ctx.save_for_backward(*saved[:4])
        ctx.rest, ctx.scaler, ctx.slot = saved[4:], scaler, slot
        return y

    @staticmethod
    def backward(ctx, g):
        dx, dw = fp8_bwd(tuple(ctx.saved_tensors) + tuple(ctx.rest), g, ctx.scaler, ctx.slot)
        return dx, dw, None, None


def fp8_matmul(x, w, scaler=None, slot=0):
    return Fp8Matmul.apply(x, w, scaler, slot)


class Fp8Linear(torch.nn.Linear):
    """nn.Linear (no bias) whose multiplies run in FP8 (forward E4M3, gradients E5M2). Same weights and state_dict keys as nn.Linear (plus the scale
    history buffer with delayed scaling), so checkpoints without FP8 load into it."""

    def __init__(self, i, o, scaling='dynamic', history=16):
        if i % 16 or o % 16:
            raise ValueError('Fp8Linear needs both sizes to be multiples of 16, got %d x %d' % (i, o))
        super().__init__(i, o, bias=False)
        self.scaler = DelayedScale(1, history) if scaling == 'delayed' else None

    def forward(self, x):
        shp = x.shape
        if getattr(self, 'master', False):                                 # FP8 master weight (fp8_master.py): dequantise the rows; the gradient goes to weight.grad
            from fp8_master import sink_weight
            w = sink_weight(self, 'weight', None, x.dtype)
        else:
            w = self.weight
        y = fp8_matmul(x.reshape(-1, shp[-1]), w.t(), self.scaler, 0)
        return y.reshape(*shp[:-1], self.out_features)


def make_linear(cfg, i, o, part='attn'):
    """A projection layer: FP8 if the config switch for this `part` ('attn', 'head', 'tower', 'router') is on, a normal nn.Linear otherwise."""
    if getattr(cfg, part + '_fp8_real', False):
        return Fp8Linear(i, o, cfg.fp8_scaling, cfg.fp8_history)
    return torch.nn.Linear(i, o, bias=False)


def check_model_fp8(mc, device):
    """Called by the training scripts at start: refuse clearly if the enabled FP8 features cannot run on this device or with these sizes."""
    if not (mc.expert_fp8_real or mc.attn_fp8_real or mc.head_fp8_real or mc.tower_fp8_real or mc.router_fp8_real):
        return
    dims = []
    if mc.expert_fp8_real:
        dims += [('d_model', mc.d_model), ('expert_dim', mc.expert_dim)]
    if mc.attn_fp8_real:
        hd = mc.head_dim
        dims += [('d_model', mc.d_model), ('n_heads*head_dim', mc.n_heads * hd)]
        if mc.attn_type == 'mla':
            dims += [('kv_lora_rank', mc.kv_lora_rank), ('mla_rope_dim', mc.mla_rope_dim), ('n_heads*(head_dim+mla_rope_dim)', mc.n_heads * (hd + mc.mla_rope_dim))]
        else:
            dims += [('n_kv_heads*head_dim', mc.n_kv_heads * hd)]
    if mc.head_fp8_real:
        dims += [('d_model', mc.d_model), ('vocab_size', mc.vocab_size)]
        if mc.multimodal:
            dims += [('audio_codebooks*audio_codebook_size', mc.audio_codebooks * mc.audio_codebook_size)]
    if mc.router_fp8_real:
        dims += [('d_model', mc.d_model), ('n_experts', mc.n_experts)]
    if mc.tower_fp8_real and mc.multimodal:
        p = mc.patch_size
        if not mc.vision_encoder:
            dims += [('3*patch_size^2', 3 * p * p), ('vision_dim', mc.vision_dim), ('d_model', mc.d_model)]
        if not mc.audio_encoder:
            dims += [('audio_dim', mc.audio_dim), ('d_model', mc.d_model)]
    bad = sorted({'%s=%d' % (n, v) for n, v in dims if v % 16})
    if not fp8_available(device):
        check_fp8(16, 16, device)                                      # raises the standard "needs compute capability 8.9" message
    if bad:
        raise RuntimeError('real FP8 needs these sizes to be multiples of 16: ' + ', '.join(bad))
