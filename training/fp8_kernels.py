"""Fused FP8 kernels (Triton) for the memory-bound steps around the FP8 matmuls, with a plain-torch version of each.

  quant_amax(x, inv, dtype)   one pass: q = fp8(x * inv) and the tensor's absolute max (the next delayed-scale history entry).
  swiglu_quant(a, b, inv)     one pass: h = silu(a) * b, then q = fp8(h * inv) and amax(h). Replaces three kernels and two round trips through memory
                              between the expert's first matmuls and its down matmul.
  pack_rows(x, dtype)         per-row scale: rows as [fp8 bytes | float32 scale], the all-to-all payload (fp8_a2a), in one pass.
  SwigluDown                  autograd Function: swiglu_quant followed by the FP8 down matmul; backward reuses the saved FP8 h.

What was tested: numerics on CPU through the Triton interpreter (TRITON_INTERPRET=1) against the torch version, to within one FP8 step (the interpreter rounds
FP8 casts differently from the hardware on ties). NOT tested: compiling for a GPU, speed, whether it beats torch.compile's own fusion. `available()` is True only
with Triton and a CUDA device; otherwise (or with the switch off) the torch versions run. Switch: fp8_kernels.USE (set from cfg.fused_fp8_kernels by the trainers).
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAVE = True
except Exception:                                                       # no triton: the torch versions are used
    _HAVE = False

USE = False
E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
MAXV = {E4: 448.0, E5: 57344.0}


def available(device=None):
    if not _HAVE or not USE:
        return False
    return (device is None or torch.device(device).type == 'cuda') or os.environ.get('TRITON_INTERPRET') == '1'


if _HAVE:
    @triton.jit
    def _quant_amax_k(x_ptr, q_ptr, amax_ptr, inv_ptr, n, MAXV: tl.constexpr, E5: tl.constexpr, BLOCK: tl.constexpr):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = o < n
        inv = tl.load(inv_ptr)
        x = tl.load(x_ptr + o, mask=m, other=0.0).to(tl.float32)
        y = tl.minimum(tl.maximum(x * inv, -MAXV), MAXV)
        if E5:
            q = y.to(tl.float8e5)
        else:
            q = y.to(tl.float8e4nv)
        tl.store(q_ptr + o, q.to(tl.uint8, bitcast=True), mask=m)
        tl.atomic_max(amax_ptr, tl.max(tl.abs(x), axis=0))

    @triton.jit
    def _swiglu_quant_k(a_ptr, b_ptr, q_ptr, amax_ptr, inv_ptr, n, BLOCK: tl.constexpr):
        o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = o < n
        inv = tl.load(inv_ptr)
        a = tl.load(a_ptr + o, mask=m, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + o, mask=m, other=0.0).to(tl.float32)
        h = a * (1.0 / (1.0 + tl.exp(-a))) * b
        y = tl.minimum(tl.maximum(h * inv, -448.0), 448.0)
        tl.store(q_ptr + o, y.to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=m)
        tl.atomic_max(amax_ptr, tl.max(tl.abs(h), axis=0))

    @triton.jit
    def _pack_rows_k(x_ptr, out_ptr, d, MAXV: tl.constexpr, E5: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0)
        o = tl.arange(0, BLOCK)
        m = o < d
        x = tl.load(x_ptr + r * d + o, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
        y = tl.minimum(tl.maximum(x * (MAXV / amax), -MAXV), MAXV)
        if E5:
            q = y.to(tl.float8e5)
        else:
            q = y.to(tl.float8e4nv)
        tl.store(out_ptr + r * (d + 4) + o, q.to(tl.uint8, bitcast=True), mask=m)


def _t(v, device):
    """The scale as a 1-element float32 tensor on the device (the kernel loads it, so there is no host sync)."""
    return v.detach().float().reshape(1).to(device) if torch.is_tensor(v) else torch.tensor([float(v)], device=device)


def _cfg(n):
    return dict(BLOCK=1024) if n > 1024 else dict(BLOCK=max(triton.next_power_of_2(n), 16))


def quant_amax(x, inv, dtype=E4, fused=None):
    """(q in `dtype`, amax float32 scalar) with q = fp8(clamp(x * inv))."""
    use = available(x.device) if fused is None else fused
    if not (use and _HAVE):
        return (x.float() * inv).clamp(-MAXV[dtype], MAXV[dtype]).to(dtype), x.detach().abs().amax().float()
    x = x.contiguous()
    q = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    amax = torch.zeros(1, dtype=torch.float32, device=x.device)
    n = x.numel()
    _quant_amax_k[(triton.cdiv(n, 1024),)](x, q, amax, _t(inv, x.device), n, MAXV=MAXV[dtype], E5=dtype == E5, BLOCK=1024)
    return q.view(dtype), amax[0]


def swiglu_quant(a, b, inv, fused=None):
    """(q E4M3 of silu(a) * b * inv, amax of silu(a) * b)."""
    use = available(a.device) if fused is None else fused
    if not (use and _HAVE):
        h = F.silu(a.float()) * b.float()
        return (h * inv).clamp(-448.0, 448.0).to(E4), h.abs().amax()
    a, b = a.contiguous(), b.contiguous()
    q = torch.empty(a.shape, dtype=torch.uint8, device=a.device)
    amax = torch.zeros(1, dtype=torch.float32, device=a.device)
    n = a.numel()
    _swiglu_quant_k[(triton.cdiv(n, 1024),)](a, b, q, amax, _t(inv, a.device), n, BLOCK=1024)
    return q.view(E4), amax[0]


def pack_rows(x, dtype=E4, fused=None):
    """[rows, d] -> uint8 [rows, d + 4]: FP8 values then the row's float32 scale (the fp8_a2a payload)."""
    use = available(x.device) if fused is None else fused
    rows, d = x.shape
    if not (use and _HAVE) or rows == 0:
        xf = x.float()
        amax = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        q = (xf * (MAXV[dtype] / amax)).clamp(-MAXV[dtype], MAXV[dtype]).to(dtype).view(torch.uint8)
        return torch.cat([q, (amax / MAXV[dtype]).contiguous().view(torch.uint8)], dim=1)
    x = x.contiguous()
    out = torch.empty(rows, d + 4, dtype=torch.uint8, device=x.device)
    _pack_rows_k[(rows,)](x, out, d, MAXV=MAXV[dtype], E5=dtype == E5, BLOCK=max(triton.next_power_of_2(d), 16))
    amax = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12)           # the scale column: one small reduction, kept in torch
    out[:, d:] = (amax / MAXV[dtype]).contiguous().view(torch.uint8)
    return out


class SwigluDown(torch.autograd.Function):
    """y = (silu(a) * b) @ w2 with the SwiGLU, the FP8 quantise and its amax in one kernel, then the FP8 down matmul.
    a, b: (M, F) the expert's two first-matmul outputs; w2: (F, D). Backward: the saved FP8 h gives dw2; the gradient through SwiGLU is plain torch."""

    @staticmethod
    def forward(ctx, a, b, w2, scaler=None, slot=0, fused=None):
        from fp8_linear import _mm, _colmajor, quantize, MAX
        M = a.shape[0]
        pad = (-M) % 16
        if pad:
            a, b = F.pad(a, (0, 0, 0, pad)), F.pad(b, (0, 0, 0, pad))
        if scaler is None:                                              # dynamic: needs the amax first (one extra read), then the fused quantise
            amax = (F.silu(a.float()) * b.float()).abs().amax().clamp(min=1e-12)
        else:
            from fp8_linear import KIND
            ref = scaler.hist[KIND['x'], slot].max()
            amax = torch.where(ref > 0, ref, (F.silu(a.float()) * b.float()).abs().amax()).clamp(min=1e-12)
        inv = MAX[E4] / amax
        hq, cur = swiglu_quant(a, b, inv, fused)
        if scaler is not None and scaler.training:
            from fp8_linear import KIND
            h = scaler.hist[KIND['x'], slot]
            scaler.hist[KIND['x'], slot] = torch.cat([cur.reshape(1).to(h.dtype), h[:-1]])
        sh = (1.0 / inv).reshape(())
        wq, sw = quantize(w2, E4, scaler, 'w', slot)
        y = _mm(hq, sh, _colmajor(wq), sw, a.dtype)
        ctx.save_for_backward(a, b, hq, sh, wq, sw)
        ctx.scaler, ctx.slot, ctx.pad, ctx.wdt = scaler, slot, pad, w2.dtype
        return y[:M] if pad else y

    @staticmethod
    def backward(ctx, g):
        from fp8_linear import _mm, _colmajor, quantize, E5M2
        a, b, hq, sh, wq, sw = ctx.saved_tensors
        gp = F.pad(g, (0, 0, 0, ctx.pad)) if ctx.pad else g
        gq, sg = quantize(gp, E5M2, ctx.scaler, 'g', ctx.slot)
        dh = _mm(gq, sg, wq.t(), sw, a.dtype)
        dw = _mm(hq.t().contiguous(), sh, _colmajor(gq), sg, ctx.wdt)
        s = torch.sigmoid(a.float())
        da = (dh.float() * b.float() * s * (1 + a.float() * (1 - s))).to(a.dtype)
        db = (dh.float() * F.silu(a.float())).to(b.dtype)
        M = a.shape[0] - ctx.pad
        return da[:M], db[:M], dw, None, None, None
