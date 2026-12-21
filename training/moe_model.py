"""Sparse Mixture-of-Experts decoder-only transformer, written from scratch for pretraining.

Design (one config describes every size, from a 1B proof model to a 96-layer, 512-expert design):
  - RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU experts.
  - Every layer's feed-forward is a sparse MoE: a router picks `top_k` of `n_experts` experts per token.
  - Router weights are the softmax probabilities of the chosen experts, renormalised to sum to 1.
  - Load-balancing loss (Switch style) and router z-loss keep experts used evenly and the router logits small.
  - Expert parallelism: with `ep_size` > 1 each rank holds n_experts / ep_size experts and tokens are sent to the
    rank that owns their expert with an all-to-all (and back). Everything else is replicated on every rank.

STATUS: tested on CPU (shapes, parameter count, a short training run, and expert-parallel output and gradients equal
to the single-process model on 2 processes). NEVER run on a GPU or a cluster. Read MOE_FROM_SCRATCH.md.

What is NOT here: sharding of the non-expert weights (attention, embeddings), pipeline or context parallelism,
grouped GEMM kernels (experts run in a Python loop, fine for a proof, slow at 512 experts), FP8 training.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, fields

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


@dataclass
class MoEConfig:
    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 16
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 0            # 0 -> d_model // n_heads
    n_experts: int = 64
    top_k: int = 8
    expert_dim: int = 384        # hidden width of one expert (SwiGLU: three d_model x expert_dim matrices)
    max_seq_len: int = 2048
    rope_theta: float = 10000.0  # raise this when extending the context (long-context stage)
    rms_eps: float = 1e-6
    tie_embeddings: bool = False
    aux_loss_coef: float = 0.01
    z_loss_coef: float = 0.001
    init_std: float = 0.02

    def __post_init__(self):
        if self.head_dim <= 0:
            self.head_dim = self.d_model // self.n_heads
        assert self.n_heads % self.n_kv_heads == 0, 'n_heads must be a multiple of n_kv_heads'
        assert 1 <= self.top_k <= self.n_experts, 'top_k must be between 1 and n_experts'

    @classmethod
    def from_dict(cls, d: dict) -> 'MoEConfig':
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)


def count_params(cfg: MoEConfig) -> dict:
    """Parameter counts from the config alone (no tensors). The Scale planner in the Lab uses the same formula."""
    d, L, E, f = cfg.d_model, cfg.n_layers, cfg.n_experts, cfg.expert_dim
    hq, hkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    embed = cfg.vocab_size * d
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    attn = d * hq * hd + 2 * d * hkv * hd + hq * hd * d
    norms = 2 * d
    router = d * E
    expert = 3 * d * f
    dense = embed + head + L * (attn + norms + router) + d          # everything except the experts
    total = dense + L * E * expert
    active = dense + L * cfg.top_k * expert
    return {'total': total, 'active': active, 'dense': dense, 'experts': L * E * expert,
            'embedding': embed + head, 'attention': L * attn, 'router': L * router,
            'per_expert': expert, 'active_fraction': active / total}


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(seq_len, head_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: [B, H, T, hd]; rotate pairs (even, odd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None, :x.shape[2]], sin[None, None, :x.shape[2]]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class Attention(nn.Module):
    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.q = nn.Linear(cfg.d_model, self.h * self.hd, bias=False)
        self.k = nn.Linear(cfg.d_model, self.kv * self.hd, bias=False)
        self.v = nn.Linear(cfg.d_model, self.kv * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.kv != self.h:
            rep = self.h // self.kv
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, self.h * self.hd))


class Experts(nn.Module):
    """The experts this rank owns, stored as stacked matrices. Input rows must be sorted by local expert id."""

    def __init__(self, n_local, d, f):
        super().__init__()
        self.n_local, self.d = n_local, d
        self.w1 = nn.Parameter(torch.empty(n_local, d, f))   # gate
        self.w3 = nn.Parameter(torch.empty(n_local, d, f))   # up
        self.w2 = nn.Parameter(torch.empty(n_local, f, d))   # down

    def forward(self, xs, counts):
        outs, start = [], 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = xs[start:start + c]
            start += c
            outs.append((F.silu(xe @ self.w1[e].to(xe.dtype)) * (xe @ self.w3[e].to(xe.dtype))) @ self.w2[e].to(xe.dtype))
        return torch.cat(outs, 0) if outs else xs.new_zeros(0, self.d)


class _AllToAll(torch.autograd.Function):
    """All-to-all along dim 0 with uneven splits. Written out (not the torch.distributed.nn helper, which is deprecated)
    so it works across torch versions. The backward pass is the same exchange with the splits swapped."""

    @staticmethod
    def forward(ctx, x, out_splits, in_splits, group):
        ctx.out_splits, ctx.in_splits, ctx.group = out_splits, in_splits, group
        out = x.new_empty((sum(out_splits),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)
        return out

    @staticmethod
    def backward(ctx, g):
        gi = g.new_empty((sum(ctx.in_splits),) + tuple(g.shape[1:]))
        dist.all_to_all_single(gi, g.contiguous(), ctx.in_splits, ctx.out_splits, group=ctx.group)
        return gi, None, None, None


def _a2a(x, out_splits, in_splits, group):
    return _AllToAll.apply(x, out_splits, in_splits, group)


class MoELayer(nn.Module):
    def __init__(self, cfg: MoEConfig, ep_size=1, ep_rank=0, ep_group=None):
        super().__init__()
        assert cfg.n_experts % ep_size == 0, 'n_experts must divide evenly across expert-parallel ranks'
        self.cfg, self.E, self.k = cfg, cfg.n_experts, cfg.top_k
        self.ep_size, self.ep_rank, self.ep_group = ep_size, ep_rank, ep_group
        self.e_local = cfg.n_experts // ep_size
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = Experts(self.e_local, cfg.d_model, cfg.expert_dim)
        self.last_load = None       # tokens per expert in the last forward (this rank's routing), for monitoring

    def forward(self, x):
        B, T, d = x.shape
        xf = x.reshape(-1, d)
        n = xf.shape[0]
        logits = self.router(xf).float()
        probs = logits.softmax(-1)
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        flat_e, flat_w = topi.reshape(-1), topv.reshape(-1)
        tok = torch.arange(n, device=x.device).repeat_interleave(self.k)

        load = torch.bincount(flat_e, minlength=self.E)
        self.last_load = load.detach()
        aux = self.E * ((load.float() / (n * self.k)) * probs.mean(0)).sum()      # Switch-style balance loss
        zloss = torch.logsumexp(logits, -1).pow(2).mean()

        order = torch.argsort(flat_e, stable=True)
        s_e, s_tok, s_w = flat_e[order], tok[order], flat_w[order]
        xs = xf[s_tok]
        if self.ep_size == 1:
            ys = self.experts(xs, torch.bincount(s_e, minlength=self.E).tolist())
        else:
            ys = self._expert_parallel(xs, s_e)
        out = torch.zeros(n, d, dtype=ys.dtype, device=x.device)
        out.index_add_(0, s_tok, ys * s_w.unsqueeze(1).to(ys.dtype))
        return out.view(B, T, d).to(x.dtype), aux, zloss

    def _expert_parallel(self, xs, s_e):
        g, R = self.ep_group, self.ep_size
        dest = torch.div(s_e, self.e_local, rounding_mode='floor')
        send = torch.bincount(dest, minlength=R)                      # rows going to each rank (s_e is sorted, so dest is too)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=g)
        send_l, recv_l = send.tolist(), recv.tolist()
        local_e = (s_e - dest * self.e_local).to(torch.int64)
        recv_e = torch.empty(sum(recv_l), dtype=torch.int64, device=xs.device)
        dist.all_to_all_single(recv_e, local_e, recv_l, send_l, group=g)
        rx = _a2a(xs, recv_l, send_l, g)
        lo = torch.argsort(recv_e, stable=True)                       # group received rows by local expert
        ys_sorted = self.experts(rx[lo], torch.bincount(recv_e, minlength=self.e_local).tolist())
        inv = torch.empty_like(lo)
        inv[lo] = torch.arange(lo.numel(), device=lo.device)
        return _a2a(ys_sorted[inv], send_l, recv_l, g)                # back to the rows' original order on the sender


class Block(nn.Module):
    def __init__(self, cfg, ep_size, ep_rank, ep_group):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model, cfg.rms_eps), RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = Attention(cfg)
        self.moe = MoELayer(cfg, ep_size, ep_rank, ep_group)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        y, aux, z = self.moe(self.n2(x))
        return x + y, aux, z


class MoETransformer(nn.Module):
    def __init__(self, cfg: MoEConfig, ep_size=1, ep_rank=0, ep_group=None):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, ep_size, ep_rank, ep_group) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.ep_size, self.ep_rank = ep_size, ep_rank
        self._rope = {}
        self.apply(self._init)

    def _init(self, m):
        std = self.cfg.init_std
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, std)
        if isinstance(m, Experts):
            for w in (m.w1, m.w3, m.w2):
                nn.init.normal_(w, 0.0, std)
        if isinstance(m, Attention):
            nn.init.normal_(m.o.weight, 0.0, std / math.sqrt(2 * self.cfg.n_layers))
        if isinstance(m, Experts):
            nn.init.normal_(m.w2, 0.0, std / math.sqrt(2 * self.cfg.n_layers))

    def _tables(self, T, device):
        key = (T, str(device))
        if key not in self._rope:
            self._rope = {key: rope_tables(max(T, self.cfg.max_seq_len), self.cfg.head_dim, self.cfg.rope_theta, device)}
        return self._rope[key]

    def forward(self, ids, targets=None):
        cos, sin = self._tables(ids.shape[1], ids.device)
        x = self.embed(ids)
        aux = z = ids.new_zeros(()).float()
        for b in self.blocks:
            x, a, zz = b(x, cos, sin)
            aux, z = aux + a, z + zz
        x = self.norm(x)
        logits = F.linear(x, self.embed.weight) if self.lm_head is None else self.lm_head(x)
        if targets is None:
            return logits
        ce = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        L = self.cfg.n_layers
        total = ce + self.cfg.aux_loss_coef * aux / L + self.cfg.z_loss_coef * z / L
        return logits, total, {'ce': ce.detach(), 'aux': (aux / L).detach(), 'z': (z / L).detach()}

    def expert_params(self):
        return [p for n, p in self.named_parameters() if '.experts.' in n]

    def dense_params(self):
        return [p for n, p in self.named_parameters() if '.experts.' not in n]

    def load_stats(self):
        """Per layer: busiest expert's share of tokens divided by an even share (1.0 is perfectly balanced)."""
        out = []
        for b in self.blocks:
            ld = b.moe.last_load
            out.append(float(ld.max() / ld.float().mean().clamp(min=1e-9)) if ld is not None else float('nan'))
        return out

    @torch.no_grad()
    def generate(self, ids, n_new, temperature=0.0):
        self.eval()
        for _ in range(n_new):
            logits = self(ids[:, -self.cfg.max_seq_len:])[:, -1]
            nxt = logits.argmax(-1, keepdim=True) if temperature <= 0 else torch.multinomial((logits / temperature).softmax(-1), 1)
            ids = torch.cat([ids, nxt], 1)
        return ids

    def load_full_state(self, full: dict):
        """Load a single-process model's state_dict into this (possibly expert-parallel) model by slicing the experts."""
        own = self.state_dict()
        lo, hi = self.ep_rank * self.blocks[0].moe.e_local, (self.ep_rank + 1) * self.blocks[0].moe.e_local
        for k, v in full.items():
            own[k].copy_(v[lo:hi] if '.experts.' in k and self.ep_size > 1 else v)


@torch.no_grad()
def sync_gradients(model: MoETransformer, world_size: int, group=None):
    """After backward, with every rank on a different batch and experts split across the same ranks.
    Non-expert weights are replicated: average their gradients. Expert weights are unique to one rank, and their
    gradient already holds the contributions of every rank's tokens (they arrived through the all-to-all), so only
    the 1/world_size of the data-parallel average is applied."""
    if world_size == 1:
        return
    for p in model.dense_params():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=group)
        p.grad.div_(world_size)
    for p in model.expert_params():
        if p.grad is not None:
            p.grad.div_(world_size)
