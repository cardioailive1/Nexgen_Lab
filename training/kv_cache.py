"""A KV cache for generation, with an optional FP8 (E4M3) copy of what is cached.

Until now `MoETransformer.generate` recomputed the whole sequence for every new token. `generate_cached` (moe_model.py) reads and writes these caches instead:
the prompt is processed once (prefill), then each new token costs one token of attention against the cache.

  - GQA layers cache keys and values: [batch, kv_heads, tokens, head_dim] each. MLA layers cache the compressed latent [batch, 1, tokens, kv_lora_rank]
    and the shared rope key [batch, 1, tokens, mla_rope_dim]; keys/values are rebuilt from the latent on every step (that is the point of MLA).
  - fp8=True stores each cached row (one token of one head) as FP8 bytes plus one float32 scale: `D + 4` bytes per row against `2D` for bf16 (about 0.53x
    for head_dim 128; for the small MLA rope key the scale overhead matters more). Rows are dequantised when read, so attention sees values rounded to FP8.
  - Sliding-window layers still keep every token (they only mask); a ring buffer that keeps just the window is not built.
  - The capacity is max_seq_len tokens (allocated up front). Generation beyond it is refused, not silently re-cropped.
Single process only (no expert or context parallelism), text prompts. Tested on CPU against full-recompute generation; NOT tested on GPUs or for speed.
"""
import torch

E4M3_MAX = 448.0


class TokenStore:
    """Rows of D numbers for [batch, heads, tokens], either in `dtype` or as FP8 bytes with a float32 scale per row."""

    def __init__(self, B, H, cap, D, fp8, dtype, device):
        self.fp8, self.dtype, self.cap = fp8, dtype, cap
        if fp8:
            self.q = torch.zeros(B, H, cap, D, dtype=torch.uint8, device=device)
            self.s = torch.zeros(B, H, cap, dtype=torch.float32, device=device)
        else:
            self.x = torch.zeros(B, H, cap, D, dtype=dtype, device=device)

    def write(self, pos0, x):
        t = x.shape[2]
        if pos0 + t > self.cap:
            raise ValueError('KV cache is full: %d tokens of room, %d needed' % (self.cap, pos0 + t))
        if self.fp8:
            xf = x.float()
            s = (xf.abs().amax(dim=-1) / E4M3_MAX).clamp(min=1e-30)
            self.q[:, :, pos0:pos0 + t] = (xf / s.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
            self.s[:, :, pos0:pos0 + t] = s
        else:
            self.x[:, :, pos0:pos0 + t] = x.to(self.dtype)

    def read(self, n, dtype):
        if self.fp8:
            return (self.q[:, :, :n].view(torch.float8_e4m3fn).float() * self.s[:, :, :n].unsqueeze(-1)).to(dtype)
        return self.x[:, :, :n].to(dtype)

    def nbytes(self, n):
        """Bytes used by the first n tokens."""
        if self.fp8:
            return self.q[:, :, :n].numel() + self.s[:, :, :n].numel() * 4
        return self.x[:, :, :n].numel() * self.x.element_size()


class LayerCache:
    def __init__(self, cfg, B, cap, fp8, dtype, device):
        if cfg.attn_type == 'mla':
            self.a = TokenStore(B, 1, cap, cfg.kv_lora_rank, fp8, dtype, device)       # latent
            self.b = TokenStore(B, 1, cap, cfg.mla_rope_dim, fp8, dtype, device)       # shared rope key
        else:
            self.a = TokenStore(B, cfg.n_kv_heads, cap, cfg.head_dim, fp8, dtype, device)   # keys
            self.b = TokenStore(B, cfg.n_kv_heads, cap, cfg.head_dim, fp8, dtype, device)   # values

    def nbytes(self, n):
        return self.a.nbytes(n) + self.b.nbytes(n)
