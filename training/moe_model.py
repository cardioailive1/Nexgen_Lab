"""Sparse Mixture-of-Experts decoder-only transformer, written from scratch for pretraining.

Design (one config describes every size, from a 1B proof model to a 96-layer, 512-expert design):
  - RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU experts.
  - Every layer's feed-forward is a sparse MoE: a router picks `top_k` of `n_experts` experts per token.
  - Router weights are the softmax probabilities of the chosen experts, renormalised to sum to 1.
  - Load-balancing loss (Switch style) and router z-loss keep experts used evenly and the router logits small.
  - Expert parallelism: with `ep_size` > 1 each rank holds n_experts / ep_size experts and tokens are sent to the
    rank that owns their expert with an all-to-all (and back). Everything else is replicated on every rank.

Multimodal (config `multimodal: true`): one decoder reads and writes everything as tokens in a single sequence.
  - Eyes:  a vision encoder (patchify + transformer, trained from scratch) turns each image into `(image_size/patch_size)^2` tokens
           that replace <image> placeholders in the text sequence.
  - Ears:  an audio encoder (log-mel + two strided convolutions + transformer) turns speech into tokens that replace <audio_in> placeholders.
  - Voice: the decoder writes speech as discrete audio codes (`audio_codebooks` codes per frame, from an audio codec). Each frame is one
           position; a frame's input is the sum of its code embeddings and one head per codebook predicts the next frame's codes.
           The codes must be turned back into a waveform by an audio codec decoder, which this repository does not contain.
  - Brain: the sparse MoE decoder below, shared by all of them.

STATUS: tested on CPU (shapes, parameter count, short training runs, each modality changing the output, and expert-parallel
output and gradients equal to the single-process model on 2 processes). NEVER run on a GPU or a cluster. Read MOE_FROM_SCRATCH.md.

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
    # ── multimodal (off by default). The last 4 ids of the vocabulary are reserved: <image>, <audio_in>, <audio_out>, </audio_out>.
    multimodal: bool = False
    image_size: int = 64          # eyes
    patch_size: int = 8
    vision_dim: int = 256
    vision_layers: int = 4
    vision_heads: int = 4
    n_mels: int = 80              # ears
    audio_dim: int = 256
    audio_layers: int = 4
    audio_heads: int = 4
    audio_codebooks: int = 4      # voice
    audio_codebook_size: int = 1024
    audio_loss_coef: float = 1.0

    def __post_init__(self):
        if self.head_dim <= 0:
            self.head_dim = self.d_model // self.n_heads
        assert self.n_heads % self.n_kv_heads == 0, 'n_heads must be a multiple of n_kv_heads'
        assert 1 <= self.top_k <= self.n_experts, 'top_k must be between 1 and n_experts'

    @property
    def image_tokens(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    def audio_tokens(self, frames: int) -> int:
        return -(-(-(-frames // 2)) // 2)          # two stride-2 convolutions: ceil(ceil(frames / 2) / 2)

    @property
    def special(self) -> dict:
        v = self.vocab_size
        return {'image': v - 4, 'audio_in': v - 3, 'audio_out': v - 2, 'audio_end': v - 1}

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
    mm = multimodal_params(cfg) if cfg.multimodal else {'vision': 0, 'audio_in': 0, 'audio_out': 0}
    dense += mm['vision'] + mm['audio_in'] + mm['audio_out']
    total = dense + L * E * expert
    active = dense + L * cfg.top_k * expert
    return {'total': total, 'active': active, 'dense': dense, 'experts': L * E * expert,
            'embedding': embed + head, 'attention': L * attn, 'router': L * router,
            'per_expert': expert, 'active_fraction': active / total, **mm}


def _enc_block_params(dim):
    return 12 * dim * dim + 2 * dim        # qkv + out (4 dim^2), two-layer MLP at 4x width (8 dim^2), two norms


def multimodal_params(cfg: MoEConfig) -> dict:
    """Parameters of the eyes, ears and voice parts, from the config alone."""
    vd, ad, d = cfg.vision_dim, cfg.audio_dim, cfg.d_model
    P = cfg.image_tokens
    vision = 3 * cfg.patch_size ** 2 * vd + P * vd + cfg.vision_layers * _enc_block_params(vd) + vd + vd * d
    audio_in = cfg.n_mels * ad * 3 + ad * ad * 3 + cfg.audio_layers * _enc_block_params(ad) + ad + ad * d
    C, K = cfg.audio_codebooks, cfg.audio_codebook_size
    audio_out = C * K * d + d * C * K        # code embeddings and one output head per codebook
    return {'vision': vision, 'audio_in': audio_in, 'audio_out': audio_out}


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


class EncBlock(nn.Module):
    """A plain (non-causal) transformer block for the eyes and ears: attention + 4x MLP, no biases."""

    def __init__(self, dim, heads, eps):
        super().__init__()
        self.h, self.n1, self.n2 = heads, RMSNorm(dim, eps), RMSNorm(dim, eps)
        self.qkv, self.o = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim, bias=False), nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.n2(x))))


class VisionEncoder(nn.Module):
    """Eyes: image [N, 3, H, W] (values 0..1) -> [N, (H/p)*(W/p), d_model]."""

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        p, vd = cfg.patch_size, cfg.vision_dim
        assert cfg.image_size % p == 0, 'image_size must be a multiple of patch_size'
        self.p = p
        self.patch = nn.Linear(3 * p * p, vd, bias=False)
        self.pos = nn.Parameter(torch.zeros(cfg.image_tokens, vd))
        self.blocks = nn.ModuleList([EncBlock(vd, cfg.vision_heads, cfg.rms_eps) for _ in range(cfg.vision_layers)])
        self.norm, self.proj = RMSNorm(vd, cfg.rms_eps), nn.Linear(vd, cfg.d_model, bias=False)

    def forward(self, img):
        N, C, H, W = img.shape
        x = img.unfold(2, self.p, self.p).unfold(3, self.p, self.p).permute(0, 2, 3, 1, 4, 5).reshape(N, -1, C * self.p * self.p)
        x = self.patch((x - 0.5) / 0.25) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.proj(self.norm(x))


def sinusoid(T, dim, device):
    pos = torch.arange(T, device=device).float()[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(T, dim, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class AudioEncoder(nn.Module):
    """Ears: log-mel spectrogram [N, n_mels, frames] -> [N, ceil(ceil(frames/2)/2), d_model] (4x fewer positions than frames)."""

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        ad = cfg.audio_dim
        self.conv1 = nn.Conv1d(cfg.n_mels, ad, 3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv1d(ad, ad, 3, stride=2, padding=1, bias=False)
        self.blocks = nn.ModuleList([EncBlock(ad, cfg.audio_heads, cfg.rms_eps) for _ in range(cfg.audio_layers)])
        self.norm, self.proj = RMSNorm(ad, cfg.rms_eps), nn.Linear(ad, cfg.d_model, bias=False)

    def forward(self, mel):
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + sinusoid(x.shape[1], x.shape[2], x.device).to(x.dtype)
        for b in self.blocks:
            x = b(x)
        return self.proj(self.norm(x))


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
        if cfg.multimodal:
            C, K = cfg.audio_codebooks, cfg.audio_codebook_size
            self.vision, self.audio_in = VisionEncoder(cfg), AudioEncoder(cfg)
            self.audio_embed = nn.Embedding(C * K, cfg.d_model)                      # one table, codebook c uses rows c*K .. c*K+K-1
            self.audio_head = nn.Linear(cfg.d_model, C * K, bias=False)               # one K-way head per codebook, side by side
            self.register_buffer('_cb_offsets', torch.arange(C) * K, persistent=False)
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

    def embed_inputs(self, ids, media=None):
        """Token embeddings, with the <image> / <audio_in> placeholders replaced by encoder outputs and audio-code frames embedded."""
        x = self.embed(ids)
        if not self.cfg.multimodal or not media:
            return x
        sp = self.cfg.special
        if media.get('images') is not None:
            v = self.vision(media['images'].to(x.dtype if x.dtype != torch.float16 else torch.float32)).to(x.dtype)
            mask = ids == sp['image']
            if int(mask.sum()) != v.shape[0] * v.shape[1]:
                raise ValueError(f"{int(mask.sum())} <image> placeholders but {v.shape[0]} images x {v.shape[1]} tokens = {v.shape[0] * v.shape[1]}")
            x = x.masked_scatter(mask.unsqueeze(-1), v.reshape(-1, v.shape[-1]))
        if media.get('mels') is not None:
            a = self.audio_in(media['mels']).to(x.dtype)
            mask = ids == sp['audio_in']
            if int(mask.sum()) != a.shape[0] * a.shape[1]:
                raise ValueError(f"{int(mask.sum())} <audio_in> placeholders but {a.shape[0]} clips x {a.shape[1]} tokens = {a.shape[0] * a.shape[1]}")
            x = x.masked_scatter(mask.unsqueeze(-1), a.reshape(-1, a.shape[-1]))
        codes = media.get('audio_codes')
        if codes is not None:
            m = codes[..., 0] >= 0
            if bool(m.any()):
                e = self.audio_embed(codes[m] + self._cb_offsets).sum(1).to(x.dtype)
                x = x.masked_scatter(m.unsqueeze(-1), e)
        return x

    def hidden(self, ids, media=None):
        cos, sin = self._tables(ids.shape[1], ids.device)
        x = self.embed_inputs(ids, media)
        aux = z = ids.new_zeros(()).float()
        for b in self.blocks:
            x, a, zz = b(x, cos, sin)
            aux, z = aux + a, z + zz
        return self.norm(x), aux, z

    def forward(self, ids, targets=None, media=None):
        """ids [B,T] text ids with placeholders; targets [B,T] next-token ids (-100 = no loss);
        media (optional dict): images [N,3,H,W], mels [N,n_mels,frames], audio_codes [B,T,C] (-1 where the position is not a speech
        frame), audio_targets [B,T,C] (-100 where the next position is not a speech frame)."""
        x, aux, z = self.hidden(ids, media)
        logits = F.linear(x, self.embed.weight) if self.lm_head is None else self.lm_head(x)
        if targets is None:
            return logits
        if bool((targets != -100).any()):
            ce = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        else:                                                                  # a batch whose only targets are speech frames
            ce = logits.float().sum() * 0
        L = self.cfg.n_layers
        total = ce + self.cfg.aux_loss_coef * aux / L + self.cfg.z_loss_coef * z / L
        parts = {'ce': ce.detach(), 'aux': (aux / L).detach(), 'z': (z / L).detach()}
        at = media.get('audio_targets') if (media and self.cfg.multimodal) else None
        if at is not None:
            tm = at[..., 0] != -100
            if bool(tm.any()):
                C, K = self.cfg.audio_codebooks, self.cfg.audio_codebook_size
                al = self.audio_head(x[tm]).float().view(-1, C, K)
                ace = F.cross_entropy(al.reshape(-1, K), at[tm].reshape(-1))
                total = total + self.cfg.audio_loss_coef * ace
                parts['audio_ce'] = ace.detach()
        return logits, total, parts

    @torch.no_grad()
    def speak(self, ids, n_frames, media=None):
        """Greedy speech generation: ids must end with the <audio_out> marker. Returns codes [B, n_frames, C] to be decoded by an
        audio codec. Recomputes the whole sequence for every frame (slow, fine for tests)."""
        self.eval()
        sp, C = self.cfg.special, self.cfg.audio_codebooks
        B = ids.shape[0]
        codes = torch.full((B, ids.shape[1], C), -1, dtype=torch.long, device=ids.device)
        frames = []
        for _ in range(n_frames):
            m = dict(media or {}, audio_codes=codes)
            x, _, _ = self.hidden(ids, m)
            h = x[:, -1]
            nxt = self.audio_head(h).view(B, C, self.cfg.audio_codebook_size).argmax(-1)     # next frame's codes
            frames.append(nxt)
            ids = torch.cat([ids, torch.full((B, 1), sp['audio_out'], dtype=ids.dtype, device=ids.device)], 1)
            codes = torch.cat([codes, nxt.unsqueeze(1)], 1)
        return torch.stack(frames, 1)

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
