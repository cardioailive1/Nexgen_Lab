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


def quantize(t, dtype):
    """(t in FP8, the float32 scale such that t ~= q * scale). Scale from the current absolute maximum."""
    amax = t.detach().abs().amax().float().clamp(min=1e-12)
    inv = MAX[dtype] / amax                                            # multiply by inv to fill the FP8 range
    q = (t.float() * inv).clamp(-MAX[dtype], MAX[dtype]).to(dtype)
    return q, (1.0 / inv).reshape(())


def _mm(a_q, a_scale, b_q_colmajor, b_scale, out_dtype):
    return torch._scaled_mm(a_q, b_q_colmajor, scale_a=a_scale, scale_b=b_scale, out_dtype=out_dtype)


def _colmajor(q):
    """The (K, N) matrix `q` laid out column-major, as _scaled_mm wants its second operand."""
    return q.t().contiguous().t()


class Fp8Matmul(torch.autograd.Function):
    """y = x @ w with FP8 multiplies. x: (M, K), w: (K, N); M is padded to a multiple of 16 internally; K and N must be multiples of 16."""

    @staticmethod
    def forward(ctx, x, w):
        M, K = x.shape
        pad = (-M) % 16
        xp = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x
        xq, sx = quantize(xp, E4M3)
        wq, sw = quantize(w, E4M3)
        y = _mm(xq, sx, _colmajor(wq), sw, x.dtype)
        ctx.save_for_backward(xq, sx, wq, sw)
        ctx.M, ctx.pad, ctx.dtypes = M, pad, (x.dtype, w.dtype)
        return y[:M] if pad else y

    @staticmethod
    def backward(ctx, g):
        xq, sx, wq, sw = ctx.saved_tensors
        M, pad = ctx.M, ctx.pad
        gp = torch.nn.functional.pad(g, (0, 0, 0, pad)) if pad else g          # padded rows are zeros, so they add nothing to dw
        gq, sg = quantize(gp, E5M2)
        # dx (M, K) = g (M, N) @ w^T (N, K): wq is (K, N) row-major, so wq.t() is already the (N, K) column-major operand
        dx = _mm(gq, sg, wq.t(), sw, ctx.dtypes[0])
        # dw (K, N) = x^T (K, M) @ g (M, N)
        dw = _mm(xq.t().contiguous(), sx, _colmajor(gq), sg, ctx.dtypes[1])
        return (dx[:M] if pad else dx), dw


def fp8_matmul(x, w):
    return Fp8Matmul.apply(x, w)
