"""FP8 WEIGHT STORAGE: hold weights as FP8 bytes (1 byte per weight plus one float32 scale per row) instead of bf16/fp32.

What this is, and is not:
  - It is a storage format for FROZEN weights: a checkpoint written in FP8 (about half the size of bf16, a quarter of float32), and a model whose big weights
    are kept in FP8 in memory for inference / serving (`freeze_to_fp8_storage`). Values are dequantised on use, so every forward sees weights rounded to FP8
    (E4M3, nearest rounding, a scale per row of the matrix): a small, one-time error (about 2-3% relative per matrix; tested).
  - It is NOT a way to TRAIN with FP8 master weights. Training needs the weights to move in steps far smaller than the FP8 spacing, which needs a higher-
    precision master copy (this repo's trainable weights stay bf16/fp32; the FP8 optimizer in fp8_optim.py shrinks the optimizer state, not the weights).
    So training memory per parameter is still weight (2-4 B) + gradient (2-4 B) + optimizer state (about 2 B with adamw_fp8), not 1 B.
  - Experts: only the per-expert loop paths (`expert_impl: loop` and `expert_fp8_real`) dequantise ONE expert at a time. 'batched' and 'grouped' rebuild
    all local experts in bf16/fp32 for every call, which erases the memory saving; do not combine them with FP8 storage.
  - A model in FP8 storage has no trainable parameters for the stored tensors. Router, norms and small tensors stay in their normal precision.
Tested on CPU: round-trip error, checkpoint size, a stored model's outputs against the original, expert-by-expert dequantisation. NOT tested: GPUs, speed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

E4M3_MAX = 448.0
MIN_NUMEL = 4096                                                       # smaller tensors are kept as they are


def quantize_rows(t):
    """t (..., n) -> (uint8 bits of FP8 E4M3 with the same shape, float32 scale per row (shape t.shape[:-1])). Nearest rounding; value ~ q * scale."""
    flat = t.detach().reshape(-1, t.shape[-1]).float()
    scale = (flat.abs().amax(dim=1, keepdim=True) / E4M3_MAX).clamp(min=1e-30)
    q = (flat / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.reshape(t.shape), scale.reshape(t.shape[:-1])


def dequantize_rows(q, scale, dtype=torch.float32):
    return (q.view(torch.float8_e4m3fn).float() * scale.unsqueeze(-1)).to(dtype)


class StoredLinear(nn.Module):
    """A bias-free linear layer whose weight is held in FP8. If `fp8_compute`, the multiply itself also runs in FP8 (needs the hardware, see fp8_linear.py)."""

    def __init__(self, lin, fp8_compute=False):
        super().__init__()
        q, s = quantize_rows(lin.weight.data)
        self.register_buffer('wq', q); self.register_buffer('ws', s)
        self.in_features, self.out_features, self.fp8_compute = lin.in_features, lin.out_features, fp8_compute

    def forward(self, x):
        w = dequantize_rows(self.wq, self.ws, x.dtype)
        if self.fp8_compute:
            from fp8_linear import fp8_matmul
            return fp8_matmul(x.reshape(-1, x.shape[-1]), w.t()).reshape(*x.shape[:-1], self.out_features)
        return F.linear(x, w)


class StoredEmbedding(nn.Module):
    """An embedding table held in FP8, one scale per row; a lookup dequantises only the rows asked for. `.weight` (used by a tied output head) builds the
    whole table in float32 for the call."""

    def __init__(self, emb):
        super().__init__()
        q, s = quantize_rows(emb.weight.data)
        self.register_buffer('wq', q); self.register_buffer('ws', s)
        self.num_embeddings, self.embedding_dim = emb.num_embeddings, emb.embedding_dim

    @property
    def weight(self):
        return dequantize_rows(self.wq, self.ws)

    def forward(self, ids):
        return dequantize_rows(self.wq[ids], self.ws[ids])


def freeze_to_fp8_storage(model, min_numel=MIN_NUMEL):
    """Replace the big weights of `model` (in place) by FP8 storage: linear layers, the embedding table and the experts. Returns {'before_bytes', 'after_bytes'}
    for the weights it converted. The router and everything small stay as they are."""
    from moe_model import Experts
    before = after = 0

    def convert(parent):
        nonlocal before, after
        for name, child in list(parent.named_children()):
            if name == 'router':
                continue
            if isinstance(child, Experts):
                b = sum(p.numel() * p.element_size() for p in child.parameters())
                child.store_fp8()
                before += b; after += sum(x.numel() * x.element_size() for x in child.buffers() if x.dtype in (torch.uint8, torch.float32))
            elif isinstance(child, nn.Linear) and child.weight.numel() >= min_numel:
                before += child.weight.numel() * child.weight.element_size()
                new = StoredLinear(child, fp8_compute=type(child).__name__ == 'Fp8Linear')
                setattr(parent, name, new)
                after += new.wq.numel() + new.ws.numel() * 4
            elif isinstance(child, nn.Embedding) and child.weight.numel() >= min_numel:
                before += child.weight.numel() * child.weight.element_size()
                new = StoredEmbedding(child)
                setattr(parent, name, new)
                after += new.wq.numel() + new.ws.numel() * 4
            else:
                convert(child)
    convert(model)
    return {'before_bytes': before, 'after_bytes': after}


def pack_state_dict(sd, min_numel=MIN_NUMEL):
    """A checkpoint's weights in FP8: tensors with 2+ dims and at least `min_numel` values become (bits, row scales, dtype); the rest are kept as they are."""
    out = {'format': 'fp8-weights-v1', 'packed': {}, 'raw': {}}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point() and v.dim() >= 2 and v.numel() >= min_numel:
            q, s = quantize_rows(v)
            out['packed'][k] = {'q': q.cpu(), 's': s.cpu(), 'dtype': str(v.dtype).replace('torch.', '')}
        else:
            out['raw'][k] = v.cpu() if torch.is_tensor(v) else v
    return out


def unpack_state_dict(p):
    if p.get('format') != 'fp8-weights-v1':
        raise ValueError('not an FP8 weights file (format %r)' % p.get('format'))
    sd = dict(p['raw'])
    for k, d in p['packed'].items():
        sd[k] = dequantize_rows(d['q'], d['s'], getattr(torch, d['dtype']))
    return sd


def save_fp8_weights(model, path):
    """Write the model's weights as an FP8 file (about 1.03 bytes per large weight). For serving and archiving; it is not a training checkpoint
    (no optimizer state, weights rounded to FP8)."""
    torch.save(pack_state_dict(model.state_dict()), path)


def load_fp8_weights(model, path):
    model.load_state_dict(unpack_state_dict(torch.load(path, weights_only=False)))
