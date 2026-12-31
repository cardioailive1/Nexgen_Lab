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
from torch.utils.checkpoint import checkpoint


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
    # ── long-context attention (off by default: every layer attends to everything, as before). With attn_window > 0, most layers only
    # look at the last attn_window tokens (a small, fixed KV cache) and every global_every-th layer (the last of each group) still sees the whole
    # sequence. No new parameters, so checkpoints trained either way load into either setting; but a model should be trained with the setting it will use.
    attn_window: int = 0
    global_every: int = 6
    kv_cache_fp8: bool = False   # generate_cached stores the KV cache as FP8 (E4M3) bytes with a scale per row (kv_cache.py)
    kv_cache_bytes: int = 2      # bytes per cached number: 2 = bf16, 1 = fp8 (planning only; used by kv_cache_gb)
    attn_impl: str = 'auto'      # how a windowed layer is computed: 'auto' | 'sdpa' (full mask, O(T^2) memory) | 'blocked' (O(T x window) memory, plain PyTorch) | 'flash' (flash-attn's window option; GPU, needs the flash_attn package)
    # ── compressed-KV attention (MLA, as in DeepSeek-V2/V3). 'gqa' = the normal grouped-query attention. 'mla' caches one small latent per token
    # (kv_lora_rank numbers) plus one shared rope key (mla_rope_dim numbers) instead of 2 x n_kv_heads x head_dim, and every head gets its own keys and values from it.
    # It adds different weights from 'gqa', so it must be chosen before training; n_kv_heads is ignored by 'mla'.
    attn_type: str = 'gqa'
    kv_lora_rank: int = 0        # 0 -> 4 x head_dim
    mla_rope_dim: int = 0        # 0 -> head_dim // 2 (must be even)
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
    # ── image generation (needs multimodal; off by default). The model DRAWS the way it speaks: it writes image_grid x image_grid discrete image codes
    # (image_codebook_size values each, from an image codec, see image_codec.py), which the codec turns back into pixels. Two more ids are reserved just below
    # the four media ids: <image_out> (v-6) and </image_out> (v-5), so text ids must stay below v-6.
    image_gen: bool = False
    image_codebook_size: int = 1024
    image_grid: int = 16          # tokens per side of a drawn image (16 -> 256 tokens)
    image_loss_coef: float = 1.0
    # ── optional PRETRAINED eyes and ears (instead of training them from scratch). '' = from scratch.
    vision_encoder: str = ''      # a Hugging Face id or folder of a SigLIP-style vision tower, e.g. 'google/siglip-base-patch16-224'. vision_dim must be its hidden size.
    vision_freeze: bool = True    # keep the pretrained tower fixed and train only the projection into the brain
    vision_mean: float = 0.5      # pixel normalisation the tower was trained with (SigLIP: 0.5 / 0.5)
    vision_std: float = 0.5
    audio_encoder: str = ''       # a Whisper-style encoder, e.g. 'openai/whisper-small'. audio_dim = its hidden size, n_mels = its mel bins; clips must be exactly 3000 frames (30 s)
    audio_freeze: bool = True
    audio_pool: int = 4           # average this many neighbouring Whisper positions into one token (1500 positions per 30 s clip otherwise)
    # ── speed and memory (do not change the parameter count or the maths)
    activation_checkpointing: bool = False   # recompute each layer in the backward pass: much less activation memory, about 30% more compute
    expert_impl: str = 'loop'                # 'loop': one matmul per expert; 'batched': all local experts in three batched matmuls (padded);
                                             # 'grouped': torch._grouped_mm, no padding (bf16/fp16, sizes multiple of 8; otherwise falls back to 'loop')
    head_fp8_real: bool = False              # REAL FP8 in the output head(s) (lm_head, audio_head, or the tied embedding used as the head). Off by default: the head sets the final logits
    fp8_master_weights: bool = False         # EXPERIMENTAL: train FP8 weights directly (Fp8Linear layers + experts), stochastic-rounded updates (fp8_master.py); needs optimizer adamw_fp8
    tower_fp8_pretrained: str = ''           # '' | 'store' | 'compute': freeze the PRETRAINED vision/audio tower's linear layers into FP8 (fp8_store.fp8_pretrained_tower); needs vision_freeze/audio_freeze
    tower_fp8_real: bool = False             # REAL FP8 in the from-scratch vision/audio towers (encoder blocks, patch and proj layers); pretrained towers stay as they are
    router_fp8_real: bool = False            # REAL FP8 in the router. Off by default: a rounding change can flip which experts run (fp8_check.py and the tests count how often)
    attn_fp8_real: bool = False              # REAL FP8 matmuls in the attention projections q/k/v/o (the dense layers of this model); same hardware rules as expert_fp8_real
    fp8_scaling: str = 'dynamic'             # 'dynamic': scale from the current tensor; 'delayed': scale from the last fp8_history maxima (see fp8_linear.DelayedScale)
    fp8_history: int = 16
    fused_fp8_kernels: bool = False          # Triton kernels for FP8 pack/quantise/SwiGLU (fp8_kernels.py); needs CUDA + triton, else the torch path runs. Untested on a GPU
    fp8_a2a: bool = False                    # send the expert-parallel all-to-all payloads as FP8 (E4M3 forward, E5M2 backward, one scale per row): half the bytes of bf16
    expert_fp8_real: bool = False            # REAL FP8 matmuls in the experts (torch._scaled_mm, fp8_linear.py): needs an H100-class GPU, sizes multiple of 16. GPU path untested
    expert_fp8: bool = False                 # EMULATED FP8 (E4M3) in the expert matmuls: values are rounded to FP8 and back so the numerics can be studied; NOT faster

    def __post_init__(self):
        if self.head_dim <= 0:
            self.head_dim = self.d_model // self.n_heads
        assert self.n_heads % self.n_kv_heads == 0, 'n_heads must be a multiple of n_kv_heads'
        assert 1 <= self.top_k <= self.n_experts, 'top_k must be between 1 and n_experts'
        assert self.expert_impl in ('loop', 'batched', 'grouped'), "expert_impl must be 'loop', 'batched' or 'grouped'"
        assert self.fp8_scaling in ('dynamic', 'delayed'), "fp8_scaling must be 'dynamic' or 'delayed'"
        assert self.fp8_history >= 1
        assert not (self.expert_fp8 and self.expert_fp8_real), 'use expert_fp8 (emulation) or expert_fp8_real, not both'
        assert self.attn_window >= 0 and self.global_every >= 1, 'attn_window must be >= 0 and global_every >= 1'
        assert self.attn_type in ('gqa', 'mla'), "attn_type must be 'gqa' or 'mla'"
        assert self.attn_impl in ('auto', 'sdpa', 'blocked', 'flash'), "attn_impl must be 'auto', 'sdpa', 'blocked' or 'flash'"
        if self.attn_type == 'mla':
            if self.kv_lora_rank <= 0:
                self.kv_lora_rank = 4 * self.head_dim
            if self.mla_rope_dim <= 0:
                self.mla_rope_dim = max(2, self.head_dim // 2)
            assert self.mla_rope_dim % 2 == 0, 'mla_rope_dim must be even'

    @property
    def rope_dim(self) -> int:
        return self.mla_rope_dim if self.attn_type == 'mla' else self.head_dim

    def layer_window(self, i: int) -> int:
        """Attention window of layer i: 0 = the whole sequence (global). Layers are grouped in sets of global_every; the last one of each set is global."""
        if self.attn_window <= 0 or (i + 1) % self.global_every == 0:
            return 0
        return self.attn_window

    def n_global_layers(self) -> int:
        return sum(1 for i in range(self.n_layers) if self.layer_window(i) == 0)

    @property
    def image_tokens(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    def audio_tokens(self, frames: int) -> int:
        if self.audio_encoder:
            return -(-(-(-frames // 2)) // self.audio_pool)       # Whisper: one stride-2 convolution, then pooling
        return -(-(-(-frames // 2)) // 2)          # two stride-2 convolutions: ceil(ceil(frames / 2) / 2)

    @property
    def special(self) -> dict:
        v = self.vocab_size
        sp = {'image': v - 4, 'audio_in': v - 3, 'audio_out': v - 2, 'audio_end': v - 1}
        if self.image_gen:
            sp.update(image_out=v - 6, image_end=v - 5)
        return sp

    @property
    def image_out_tokens(self) -> int:
        return self.image_grid ** 2

    @classmethod
    def from_dict(cls, d: dict) -> 'MoEConfig':
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)


def attn_params(cfg: MoEConfig) -> int:
    d, hq, hkv, hd = cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    if cfg.attn_type == 'mla':
        r, dr = cfg.kv_lora_rank, cfg.mla_rope_dim
        return d * hq * (hd + dr) + d * r + d * dr + r + 2 * r * hq * hd + hq * hd * d     # q, down-projection, rope key, latent norm, up-projections to keys and values, output
    return d * hq * hd + 2 * d * hkv * hd + hq * hd * d


def count_params(cfg: MoEConfig) -> dict:
    """Parameter counts from the config alone (no tensors). The Scale planner in the Lab uses the same formula."""
    d, L, E, f = cfg.d_model, cfg.n_layers, cfg.n_experts, cfg.expert_dim
    embed = cfg.vocab_size * d
    head = 0 if cfg.tie_embeddings else cfg.vocab_size * d
    attn = attn_params(cfg)
    norms = 2 * d
    router = d * E
    expert = 3 * d * f
    dense = embed + head + L * (attn + norms + router) + d          # everything except the experts
    mm = multimodal_params(cfg) if cfg.multimodal else {'vision': 0, 'audio_in': 0, 'audio_out': 0, 'image_out': 0}
    dense += mm['vision'] + mm['audio_in'] + mm['audio_out'] + mm['image_out']
    total = dense + L * E * expert
    active = dense + L * cfg.top_k * expert
    return {'total': total, 'active': active, 'dense': dense, 'experts': L * E * expert,
            'embedding': embed + head, 'attention': L * attn, 'router': L * router,
            'per_expert': expert, 'active_fraction': active / total, **mm}


def kv_cache_gb(cfg: MoEConfig, tokens: int, conversations: int = 1) -> float:
    """KV cache in GB for `tokens` of context per conversation. A global layer stores every token; a local layer stores at most its window.
    Same formula the Scale planner in the Lab uses."""
    if cfg.attn_type == 'mla':
        per_tok = (cfg.kv_lora_rank + cfg.mla_rope_dim) * cfg.kv_cache_bytes      # one latent + one shared rope key, one layer
    else:
        per_tok = 2 * cfg.n_kv_heads * cfg.head_dim * cfg.kv_cache_bytes          # keys + values, one layer
    total = 0
    for i in range(cfg.n_layers):
        w = cfg.layer_window(i)
        total += per_tok * (tokens if w == 0 else min(tokens, w))
    return total * conversations / 1e9


def _enc_block_params(dim):
    return 12 * dim * dim + 2 * dim        # qkv + out (4 dim^2), two-layer MLP at 4x width (8 dim^2), two norms


def multimodal_params(cfg: MoEConfig) -> dict:
    """Parameters of the eyes, ears and voice parts, from the config alone."""
    vd, ad, d = cfg.vision_dim, cfg.audio_dim, cfg.d_model
    P = cfg.image_tokens
    vision = 3 * cfg.patch_size ** 2 * vd + P * vd + cfg.vision_layers * _enc_block_params(vd) + vd + vd * d
    audio_in = cfg.n_mels * ad * 3 + ad * ad * 3 + cfg.audio_layers * _enc_block_params(ad) + ad + ad * d
    if cfg.vision_encoder:
        vision = vd * d            # only the projection is counted: the pretrained tower's own weights are not (see its model card)
    if cfg.audio_encoder:
        audio_in = ad * d
    C, K = cfg.audio_codebooks, cfg.audio_codebook_size
    audio_out = C * K * d + d * C * K        # code embeddings and one output head per codebook
    image_out = 2 * cfg.image_codebook_size * d if cfg.image_gen else 0         # code embeddings and the output head
    return {'vision': vision, 'audio_in': audio_in, 'audio_out': audio_out, 'image_out': image_out}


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


def blocked_local_attention(q, k, v, window):
    """Causal sliding-window attention in plain PyTorch with O(T x window) memory instead of O(T^2).
    The text is cut into blocks of `window` tokens; a block's queries look at their own block and the one before it, and a mask trims that to the window.
    q, k: [B,H,T,dq]; v: [B,H,T,dv] (same number of heads). Gives the same numbers as attention with a full window mask."""
    B, H, T, dq = q.shape
    dv, W = v.shape[-1], window
    nb = -(-T // W)
    pad = nb * W - T

    def blk(t):
        return F.pad(t, (0, 0, 0, pad)).view(B, H, nb, W, t.shape[-1])
    qb, kb, vb = blk(q), blk(k), blk(v)
    kk = torch.cat([F.pad(kb, (0, 0, 0, 0, 1, 0))[:, :, :-1], kb], 3)        # [B,H,nb,2W,dq]: previous block, then this one (zeros before the first)
    vv = torch.cat([F.pad(vb, (0, 0, 0, 0, 1, 0))[:, :, :-1], vb], 3)
    i = torch.arange(W, device=q.device)[:, None]
    j = torch.arange(2 * W, device=q.device)[None, :]
    rel = W + i - j                                                            # how far back key j is from query i
    mask = ((rel >= 0) & (rel < W))[None].repeat(nb, 1, 1)
    mask[0, :, :W] = False                                                     # the first block has no block before it
    mask = mask[None].expand(B, nb, W, 2 * W).reshape(B * nb, 1, W, 2 * W)
    y = F.scaled_dot_product_attention(qb.permute(0, 2, 1, 3, 4).reshape(B * nb, H, W, dq), kk.permute(0, 2, 1, 3, 4).reshape(B * nb, H, 2 * W, dq),
                                       vv.permute(0, 2, 1, 3, 4).reshape(B * nb, H, 2 * W, dv), attn_mask=mask)
    return y.view(B, nb, H, W, dv).permute(0, 2, 1, 3, 4).reshape(B, H, nb * W, dv)[:, :, :T]


from fp8_linear import make_linear


class Attention(nn.Module):
    """Grouped-query attention ('gqa') or compressed-KV attention ('mla'), global or sliding-window, on a whole sequence or on one
    shard of it (context parallelism: see MoETransformer.set_context_parallel)."""

    def __init__(self, cfg: MoEConfig, window: int = 0):
        super().__init__()
        self.h, self.kv, self.hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.window = window          # 0 = global; otherwise each token sees itself and the window-1 tokens before it
        self.impl = cfg.attn_impl
        self.mla = cfg.attn_type == 'mla'
        self.cp_group, self.cp_size, self.cp_rank = None, 1, 0
        d = cfg.d_model
        if self.mla:
            self.r, self.dr = cfg.kv_lora_rank, cfg.mla_rope_dim
            self.q = make_linear(cfg, d, self.h * (self.hd + self.dr))
            self.dkv = make_linear(cfg, d, self.r)           # the latent that is cached
            self.kvn = RMSNorm(self.r, cfg.rms_eps)
            self.kr = make_linear(cfg, d, self.dr)           # one rope key shared by all heads, also cached
            self.uk = make_linear(cfg, self.r, self.h * self.hd)
            self.uv = make_linear(cfg, self.r, self.h * self.hd)
        else:
            self.q = make_linear(cfg, d, self.h * self.hd)
            self.k = make_linear(cfg, d, self.kv * self.hd)
            self.v = make_linear(cfg, d, self.kv * self.hd)
        self.o = make_linear(cfg, self.h * self.hd, d)

    def _gather(self, t, dim):
        """Every rank's piece of a tensor, joined along `dim` in rank order. Gradients flow back to the rank that made each piece."""
        import torch.distributed.nn.functional as dnf
        return torch.cat(dnf.all_gather(t.contiguous(), group=self.cp_group), dim)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        cp = self.cp_size > 1
        flash = None
        if self.mla:
            q = self.q(x).view(B, T, self.h, self.hd + self.dr).transpose(1, 2)
            q_n, q_r = q[..., :self.hd], apply_rope(q[..., self.hd:], cos, sin)
            c = self.kvn(self.dkv(x))                                            # [B,T,r]
            kr = apply_rope(self.kr(x).view(B, T, 1, self.dr).transpose(1, 2), cos, sin)     # [B,1,T,dr]
            if cp:                                                               # share the small latent, not the expanded keys and values
                c, kr = self._gather(c, 1), self._gather(kr, 2)
            Tk = c.shape[1]
            k_n = self.uk(c).view(B, Tk, self.h, self.hd).transpose(1, 2)
            v = self.uv(c).view(B, Tk, self.h, self.hd).transpose(1, 2)
            q, k = torch.cat([q_n, q_r], -1), torch.cat([k_n, kr.expand(-1, self.h, -1, -1)], -1)
        else:
            q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
            k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            if cp:
                k, v = self._gather(k, 2), self._gather(v, 2)
            Tk = k.shape[2]
            if self.window and self.impl == 'flash' and not cp and q.is_cuda:
                flash = (q, k, v)
            elif self.kv != self.h:
                rep = self.h // self.kv
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        if flash is not None:
            try:
                from flash_attn import flash_attn_func
            except ImportError as e:
                raise RuntimeError("attn_impl='flash' needs the flash_attn package (pip install flash-attn); use 'blocked' instead") from e
            q, k, v = flash
            y = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True, window_size=(self.window - 1, 0)).transpose(1, 2)
        elif cp:
            off = self.cp_rank * T                                               # this rank holds tokens off .. off+T-1 of the whole text
            qp, kp = off + torch.arange(T, device=x.device), torch.arange(Tk, device=x.device)
            allow = qp[:, None] >= kp[None, :]
            if self.window:
                allow &= (qp[:, None] - kp[None, :]) < self.window
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        elif self.window and T > self.window:
            if self.impl == 'sdpa' or (self.impl == 'auto' and T <= 2 * self.window):
                i = torch.arange(T, device=x.device)
                allow = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < self.window)     # causal AND within the window
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
            else:
                y = blocked_local_attention(q, k, v, self.window)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)    # a window longer than the text is the same as global
        return self.o(y.transpose(1, 2).reshape(B, T, self.h * self.hd))

    def forward_cached(self, x, cos, sin, cache, pos0):
        """Inference only: attention for the T new tokens at positions pos0 .. pos0+T-1, reading and extending `cache` (kv_cache.LayerCache).
        cos/sin are the rope tables for those positions."""
        B, T, _ = x.shape
        n = pos0 + T
        if self.mla:
            q = self.q(x).view(B, T, self.h, self.hd + self.dr).transpose(1, 2)
            q_n, q_r = q[..., :self.hd], apply_rope(q[..., self.hd:], cos, sin)
            c = self.kvn(self.dkv(x)).unsqueeze(1)                                     # [B,1,T,r]
            kr = apply_rope(self.kr(x).view(B, T, 1, self.dr).transpose(1, 2), cos, sin)   # [B,1,T,dr]
            cache.a.write(pos0, c); cache.b.write(pos0, kr)
            ca, kra = cache.a.read(n, x.dtype).squeeze(1), cache.b.read(n, x.dtype)       # [B,n,r], [B,1,n,dr]
            k_n = self.uk(ca).view(B, n, self.h, self.hd).transpose(1, 2)
            v = self.uv(ca).view(B, n, self.h, self.hd).transpose(1, 2)
            q, k = torch.cat([q_n, q_r], -1), torch.cat([k_n, kra.expand(-1, self.h, -1, -1)], -1)
        else:
            q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
            k = self.k(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            cache.a.write(pos0, k); cache.b.write(pos0, v)
            k, v = cache.a.read(n, x.dtype), cache.b.read(n, x.dtype)
            if self.kv != self.h:
                rep = self.h // self.kv
                k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        qp, kp = pos0 + torch.arange(T, device=x.device), torch.arange(n, device=x.device)
        allow = qp[:, None] >= kp[None, :]
        if self.window:
            allow &= (qp[:, None] - kp[None, :]) < self.window
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        return self.o(y.transpose(1, 2).reshape(B, T, self.h * self.hd))


FP8_E4M3_MAX = 448.0


def fp8_roundtrip(t, dims=None):
    """Round `t` to FP8 E4M3 and back (dynamic scaling so the largest value maps to 448: per tensor, or per slice when `dims` names the dims to reduce over).
    The backward pass is straight-through. This EMULATES the rounding error of FP8 so the numerics can be studied on any hardware; it is not faster
    (real FP8 speed needs FP8 matmul kernels on H100-class GPUs, see SCALE_LADDER.md)."""
    if not hasattr(torch, 'float8_e4m3fn'):
        raise RuntimeError('this PyTorch has no float8_e4m3fn')
    amax = t.detach().abs().amax(dim=dims, keepdim=True) if dims is not None else t.detach().abs().amax()
    scale = FP8_E4M3_MAX / amax.clamp(min=1e-12).float()
    q = (t.detach().float() * scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float() / scale
    return t + (q.to(t.dtype) - t.detach())


class Experts(nn.Module):
    """The experts this rank owns, stored as stacked matrices. Input rows must be sorted by local expert id."""

    def __init__(self, n_local, d, f, fp8=False, fp8_real=False, scaling='dynamic', history=16):
        super().__init__()
        self.n_local, self.d, self.f, self.fp8, self.fp8_real = n_local, d, f, fp8, fp8_real
        self.stored = False
        self.scaler = None
        if fp8_real and scaling == 'delayed':
            from fp8_linear import DelayedScale
            self.scaler = DelayedScale(3 * n_local, history)                # one history per expert and matrix (w1, w3, w2)
        self.w1 = nn.Parameter(torch.empty(n_local, d, f))   # gate
        self.w3 = nn.Parameter(torch.empty(n_local, d, f))   # up
        self.w2 = nn.Parameter(torch.empty(n_local, f, d))   # down

    def store_fp8(self):
        """Keep the expert matrices as FP8 bytes (fp8_store.py): frozen weights, inference only. The per-expert paths dequantise one expert at a time."""
        from fp8_store import quantize_rows
        for n in ('w1', 'w3', 'w2'):
            q, s = quantize_rows(getattr(self, n).data)
            delattr(self, n)
            self.register_buffer(n + '_q', q); self.register_buffer(n + '_s', s)
        self.stored = True

    def _w(self, name, e, dtype):
        """The matrix of expert `e`; from FP8 storage this dequantises just that expert."""
        if getattr(self, 'master', False):                                 # FP8 master weights (fp8_master.py): the gradient goes to <name>.grad[e]
            from fp8_master import sink_weight
            return sink_weight(self, name, e, dtype)
        if self.stored:
            from fp8_store import dequantize_rows
            return dequantize_rows(getattr(self, name + '_q')[e], getattr(self, name + '_s')[e], dtype)
        return getattr(self, name)[e].to(dtype)

    def _weights_of(self, e, dtype):
        """One expert's three matrices, in `dtype`, with the FP8 emulation applied if it is on (one scale per matrix, as in `_weights`)."""
        ws = tuple(self._w(n, e, dtype) for n in ('w1', 'w3', 'w2'))
        return tuple(fp8_roundtrip(w) for w in ws) if self.fp8 else ws

    def _weights(self, dtype):
        if self.stored:
            from fp8_store import dequantize_rows
            return tuple(dequantize_rows(getattr(self, n + '_q'), getattr(self, n + '_s'), dtype) for n in ('w1', 'w3', 'w2'))
        w1, w3, w2 = self.w1.to(dtype), self.w3.to(dtype), self.w2.to(dtype)
        if self.fp8:
            w1, w3, w2 = (fp8_roundtrip(w, dims=(1, 2)) for w in (w1, w3, w2))      # one scale per expert matrix
        return w1, w3, w2

    def _q(self, t):
        return fp8_roundtrip(t) if self.fp8 else t

    def _grouped_ok(self, xs):
        return (hasattr(torch, '_grouped_mm') and xs.dtype in (torch.bfloat16, torch.float16) and self.d % 8 == 0 and self.f % 8 == 0)

    def _real_fp8(self, xs, counts):
        from fp8_linear import check_fp8, fp8_matmul
        import fp8_kernels
        check_fp8(self.d, self.f, xs.device)
        outs, start = [], 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = xs[start:start + c]
            start += c
            a, b = fp8_matmul(xe, self._w('w1', e, xe.dtype), self.scaler, 3 * e), fp8_matmul(xe, self._w('w3', e, xe.dtype), self.scaler, 3 * e + 1)
            if fp8_kernels.available(xe.device):                           # SwiGLU + quantise in one kernel, then the down matmul
                outs.append(fp8_kernels.SwigluDown.apply(a, b, self._w('w2', e, xe.dtype), self.scaler, 3 * e + 2, None))
            else:
                outs.append(fp8_matmul(F.silu(a) * b, self._w('w2', e, xe.dtype), self.scaler, 3 * e + 2))
        return torch.cat(outs, 0) if outs else xs.new_zeros(0, self.d)

    def forward(self, xs, counts, impl='loop'):
        if getattr(self, 'master', False) and impl != 'loop':
            raise ValueError("FP8 master weights work with expert_impl: loop only (got %r)" % impl)
        if self.fp8_real:                                                  # never a silent fallback: if it cannot run, it says so
            return self._real_fp8(xs, counts)
        if impl == 'batched' and xs.shape[0] > 0:
            return self._batched(xs, counts)
        if impl == 'grouped' and xs.shape[0] > 0 and self._grouped_ok(xs):
            return self._grouped(xs, counts)
        outs, start = [], 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            xe = self._q(xs[start:start + c])
            start += c
            w1, w3, w2 = (self._weights_of(e, xs.dtype))
            h = F.silu(xe @ w1) * (xe @ w3)
            outs.append(self._q(h) @ w2)
        return torch.cat(outs, 0) if outs else xs.new_zeros(0, self.d)

    def _grouped(self, xs, counts):
        """Same result as the loop with no padding and no Python loop: torch._grouped_mm multiplies each expert's contiguous block of rows by its own matrix
        in one call. Needs bf16/fp16 and sizes that are multiples of 8; the caller falls back to the loop otherwise. Only CPU numerics are tested."""
        offs = torch.cumsum(torch.as_tensor(counts, device=xs.device), 0).to(torch.int32)
        w1, w3, w2 = self._weights(xs.dtype)
        x = self._q(xs).contiguous()
        h = F.silu(torch._grouped_mm(x, w1, offs=offs)) * torch._grouped_mm(x, w3, offs=offs)
        return torch._grouped_mm(self._q(h).contiguous(), w2, offs=offs)

    def _batched(self, xs, counts):
        """Same result as the loop, in three batched matmuls (no Python loop over experts). Rows are padded to the busiest
        expert's count, so it wastes compute when the load is very uneven; the balance loss keeps it close to even."""
        cnt = torch.as_tensor(counts, device=xs.device)
        n, E = xs.shape[0], self.n_local
        eid = torch.repeat_interleave(torch.arange(E, device=xs.device), cnt, output_size=n)
        starts = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(n, device=xs.device) - starts[eid]
        cap = int(max(counts))
        pad = xs.new_zeros(E, cap, self.d)
        pad[eid, pos] = self._q(xs)
        w1, w3, w2 = self._weights(xs.dtype)
        h = F.silu(torch.bmm(pad, w1)) * torch.bmm(pad, w3)
        return torch.bmm(self._q(h), w2)[eid, pos]


class EncBlock(nn.Module):
    """A plain (non-causal) transformer block for the eyes and ears: attention + 4x MLP, no biases."""

    def __init__(self, dim, heads, eps, cfg=None):
        super().__init__()
        lin = (lambda i, o: make_linear(cfg, i, o, 'tower')) if cfg is not None else (lambda i, o: nn.Linear(i, o, bias=False))
        self.h, self.n1, self.n2 = heads, RMSNorm(dim, eps), RMSNorm(dim, eps)
        self.qkv, self.o = lin(dim, 3 * dim), lin(dim, dim)
        self.fc1, self.fc2 = lin(dim, 4 * dim), lin(4 * dim, dim)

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
        self.patch = make_linear(cfg, 3 * p * p, vd, 'tower')
        self.pos = nn.Parameter(torch.zeros(cfg.image_tokens, vd))
        self.blocks = nn.ModuleList([EncBlock(vd, cfg.vision_heads, cfg.rms_eps, cfg) for _ in range(cfg.vision_layers)])
        self.norm, self.proj = RMSNorm(vd, cfg.rms_eps), make_linear(cfg, vd, cfg.d_model, 'tower')

    def forward(self, img):
        N, C, H, W = img.shape
        x = img.unfold(2, self.p, self.p).unfold(3, self.p, self.p).permute(0, 2, 3, 1, 4, 5).reshape(N, -1, C * self.p * self.p)
        x = self.patch((x - 0.5) / 0.25) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.proj(self.norm(x))


class PretrainedVision(nn.Module):
    """Eyes from a pretrained SigLIP-style vision tower (any Hugging Face model with a `vision_model` or a plain vision transformer that
    returns last_hidden_state [N, patches, hidden]) plus a trained projection into the brain. Check the tower's licence before using it."""

    def __init__(self, cfg: MoEConfig, load=True):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        src = cfg.vision_encoder
        model = AutoModel.from_pretrained(src) if load else AutoModel.from_config(AutoConfig.from_pretrained(src))
        tower = getattr(model, 'vision_model', model)
        hc = tower.config
        if (hc.image_size, hc.patch_size, hc.hidden_size) != (cfg.image_size, cfg.patch_size, cfg.vision_dim):
            raise ValueError(f'{src} has image_size={hc.image_size}, patch_size={hc.patch_size}, hidden_size={hc.hidden_size}; the config says '
                             f'{cfg.image_size}, {cfg.patch_size}, {cfg.vision_dim} (vision_dim is the tower hidden size). Make them match.')
        self.tower, self.mean, self.std = tower, cfg.vision_mean, cfg.vision_std
        self.proj = make_linear(cfg, hc.hidden_size, cfg.d_model, 'tower')
        if cfg.vision_freeze:
            for p in self.tower.parameters():
                p.requires_grad_(False)
        if cfg.tower_fp8_pretrained:
            from fp8_store import fp8_pretrained_tower
            self.fp8_stats = fp8_pretrained_tower(self.tower, cfg.tower_fp8_pretrained)

    def forward(self, img):
        x = (img - self.mean) / self.std
        if all(not p.requires_grad for p in self.tower.parameters()):
            with torch.no_grad():
                h = self.tower(pixel_values=x).last_hidden_state
        else:
            h = self.tower(pixel_values=x).last_hidden_state
        return self.proj(h)


class PretrainedAudio(nn.Module):
    """Ears from a pretrained Whisper-style encoder plus pooling and a trained projection. Input must be [N, n_mels, 3000] log-mel (30 s)."""

    def __init__(self, cfg: MoEConfig, load=True):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        src = cfg.audio_encoder
        model = AutoModel.from_pretrained(src) if load else AutoModel.from_config(AutoConfig.from_pretrained(src))
        enc = model.get_encoder() if hasattr(model, 'get_encoder') else getattr(model, 'encoder', model)
        hc = enc.config
        if (hc.num_mel_bins, hc.d_model) != (cfg.n_mels, cfg.audio_dim):
            raise ValueError(f'{src} has {hc.num_mel_bins} mel bins and hidden size {hc.d_model}; the config says n_mels={cfg.n_mels}, audio_dim={cfg.audio_dim}. Make them match.')
        self.tower, self.pool = enc, cfg.audio_pool
        self.proj = make_linear(cfg, hc.d_model, cfg.d_model, 'tower')
        if cfg.audio_freeze:
            for p in self.tower.parameters():
                p.requires_grad_(False)
        if cfg.tower_fp8_pretrained:
            from fp8_store import fp8_pretrained_tower
            self.fp8_stats = fp8_pretrained_tower(self.tower, cfg.tower_fp8_pretrained)

    def forward(self, mel):
        if all(not p.requires_grad for p in self.tower.parameters()):
            with torch.no_grad():
                h = self.tower(mel).last_hidden_state
        else:
            h = self.tower(mel).last_hidden_state
        if self.pool > 1:
            h = F.avg_pool1d(h.transpose(1, 2), self.pool, self.pool, ceil_mode=True).transpose(1, 2)
        return self.proj(h)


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
        self.blocks = nn.ModuleList([EncBlock(ad, cfg.audio_heads, cfg.rms_eps, cfg) for _ in range(cfg.audio_layers)])
        self.norm, self.proj = RMSNorm(ad, cfg.rms_eps), make_linear(cfg, ad, cfg.d_model, 'tower')

    def forward(self, mel):
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + sinusoid(x.shape[1], x.shape[2], x.device).to(x.dtype)
        for b in self.blocks:
            x = b(x)
        return self.proj(self.norm(x))


def _exchange(x, out_splits, in_splits, group):
    out = x.new_empty((sum(out_splits),) + tuple(x.shape[1:]))
    dist.all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)
    return out


def _pack_fp8(x, dtype):
    """Rows of x as bytes: d FP8 values followed by the row's float32 scale (4 bytes), so one all-to-all carries both. One scale per row.
    With fused_fp8_kernels (and CUDA + triton) one kernel does the pass."""
    import fp8_kernels
    return fp8_kernels.pack_rows(x, dtype, fused=None)


def _unpack_fp8(b, dtype, out_dtype):
    q = b[:, :-4].contiguous().view(dtype).float()
    return (q * b[:, -4:].contiguous().view(torch.float32)).to(out_dtype)


def _exchange_fp8(x, out_splits, in_splits, group, dtype):
    """The same all-to-all with the payload sent as FP8 bytes (about half the bytes of bf16, a quarter of float32). The rounding is the FP8 rounding error,
    in the forward activations (E4M3) and in the gradients (E5M2). Whether it saves TIME depends on the network; the bytes are exactly (d + 4) per row."""
    got = _exchange(_pack_fp8(x, dtype), out_splits, in_splits, group)
    return _unpack_fp8(got, dtype, x.dtype)


class _AllToAll(torch.autograd.Function):
    """All-to-all along dim 0 with uneven splits. Written out (not the torch.distributed.nn helper, which is deprecated)
    so it works across torch versions. The backward pass is the same exchange with the splits swapped. With fp8=True the payload travels as FP8."""

    @staticmethod
    def forward(ctx, x, out_splits, in_splits, group, fp8=False):
        ctx.out_splits, ctx.in_splits, ctx.group, ctx.fp8 = out_splits, in_splits, group, fp8
        if fp8:
            return _exchange_fp8(x, out_splits, in_splits, group, torch.float8_e4m3fn)
        return _exchange(x, out_splits, in_splits, group)

    @staticmethod
    def backward(ctx, g):
        if ctx.fp8:
            return _exchange_fp8(g, ctx.in_splits, ctx.out_splits, ctx.group, torch.float8_e5m2), None, None, None, None
        return _exchange(g, ctx.in_splits, ctx.out_splits, ctx.group), None, None, None, None


def _a2a(x, out_splits, in_splits, group, fp8=False):
    return _AllToAll.apply(x, out_splits, in_splits, group, fp8)


class MoELayer(nn.Module):
    def __init__(self, cfg: MoEConfig, ep_size=1, ep_rank=0, ep_group=None):
        super().__init__()
        assert cfg.n_experts % ep_size == 0, 'n_experts must divide evenly across expert-parallel ranks'
        self.cfg, self.E, self.k = cfg, cfg.n_experts, cfg.top_k
        self.ep_size, self.ep_rank, self.ep_group = ep_size, ep_rank, ep_group
        self.e_local = cfg.n_experts // ep_size
        self.router = make_linear(cfg, cfg.d_model, cfg.n_experts, 'router')
        self.experts = Experts(self.e_local, cfg.d_model, cfg.expert_dim, fp8=cfg.expert_fp8, fp8_real=cfg.expert_fp8_real, scaling=cfg.fp8_scaling, history=cfg.fp8_history)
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
            ys = self.experts(xs, torch.bincount(s_e, minlength=self.E).tolist(), self.cfg.expert_impl)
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
        recv_e = _exchange(local_e, recv_l, send_l, g)
        rx = _a2a(xs, recv_l, send_l, g, self.cfg.fp8_a2a)
        lo = torch.argsort(recv_e, stable=True)                       # group received rows by local expert
        ys_sorted = self.experts(rx[lo], torch.bincount(recv_e, minlength=self.e_local).tolist(), self.cfg.expert_impl)
        if torch.is_grad_enabled() and not ys_sorted.requires_grad:
            # this rank received no rows at all: without a graph from the received rows to the output, its backward all-to-alls would be skipped
            # while the other ranks still run them, and the group would hang or fail with a size mismatch
            ys_sorted = ys_sorted + (rx.sum() + next(self.experts.parameters()).sum()) * 0.0
        inv = torch.empty_like(lo)
        inv[lo] = torch.arange(lo.numel(), device=lo.device)
        return _a2a(ys_sorted[inv], send_l, recv_l, g, self.cfg.fp8_a2a)                # back to the rows' original order on the sender


class Block(nn.Module):
    def __init__(self, cfg, ep_size, ep_rank, ep_group, layer=0):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model, cfg.rms_eps), RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = Attention(cfg, cfg.layer_window(layer))
        self.moe = MoELayer(cfg, ep_size, ep_rank, ep_group)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        y, aux, z = self.moe(self.n2(x))
        return x + y, aux, z

    def forward_cached(self, x, cos, sin, cache, pos0):
        x = x + self.attn.forward_cached(self.n1(x), cos, sin, cache, pos0)
        y, _, _ = self.moe(self.n2(x))
        return x + y


class MoETransformer(nn.Module):
    def __init__(self, cfg: MoEConfig, ep_size=1, ep_rank=0, ep_group=None, load_pretrained=True, layers=None):
        """layers=(lo, hi) builds only that slice of the layers (pipeline parallelism, see pipeline_moe.py): the embedding exists only if lo == 0,
        the final norm and output head only if hi == n_layers. Layer numbers stay global, so window/global layers are the same as in the whole model."""
        super().__init__()
        self.cfg = cfg
        lo, hi = layers if layers else (0, cfg.n_layers)
        self.layer_range = (lo, hi)
        if layers and (cfg.multimodal or cfg.tie_embeddings):
            raise ValueError('pipeline slices need a text-only model with untied embeddings')
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model) if lo == 0 else None
        self.blocks = nn.ModuleList([Block(cfg, ep_size, ep_rank, ep_group, i) for i in range(lo, hi)])
        last = hi == cfg.n_layers
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps) if last else None
        self.lm_head = None if (cfg.tie_embeddings or not last) else make_linear(cfg, cfg.d_model, cfg.vocab_size, 'head')
        self.ep_size, self.ep_rank = ep_size, ep_rank
        self._rope = {}
        if cfg.multimodal:
            C, K = cfg.audio_codebooks, cfg.audio_codebook_size
            self.vision = None if cfg.vision_encoder else VisionEncoder(cfg)
            self.audio_in = None if cfg.audio_encoder else AudioEncoder(cfg)
            self.audio_embed = nn.Embedding(C * K, cfg.d_model)                      # one table, codebook c uses rows c*K .. c*K+K-1
            self.audio_head = make_linear(cfg, cfg.d_model, C * K, 'head')               # one K-way head per codebook, side by side
            self.register_buffer('_cb_offsets', torch.arange(C) * K, persistent=False)
            if cfg.image_gen:
                self.image_embed = nn.Embedding(cfg.image_codebook_size, cfg.d_model)       # the code of the image token at this position (its input)
                self.image_head = make_linear(cfg, cfg.d_model, cfg.image_codebook_size, 'head')   # the next image token
        elif cfg.image_gen:
            raise ValueError('image_gen needs multimodal: true')
        self.apply(self._init)
        if cfg.multimodal:                                  # pretrained towers are created AFTER the random init so it cannot overwrite them
            if cfg.vision_encoder:
                self.vision = PretrainedVision(cfg, load_pretrained)
            if cfg.audio_encoder:
                self.audio_in = PretrainedAudio(cfg, load_pretrained)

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

    def set_context_parallel(self, group=None):
        """Split every sequence across the ranks of `group` (None turns it off). Each rank then passes ONLY its own piece of the text, in rank
        order: rank r holds tokens r*T .. (r+1)*T-1. Attention shares keys and values across the group (the small latent for MLA), positions are offset
        per rank, and each rank's loss covers only its piece. Weights are replicated across the group, so the training loop must SUM their gradients
        over the group (with the loss divided by the whole sequence's token count). Wired into train_moe_scratch.py via the cp_size config key."""
        size = 1 if group is None else torch.distributed.get_world_size(group)
        rank = 0 if group is None else torch.distributed.get_rank(group)
        self.cp_size, self.cp_rank = size, rank
        for b in self.blocks:
            b.attn.cp_group, b.attn.cp_size, b.attn.cp_rank = group, size, rank

    def _tables(self, T, device):
        cp_size, cp_rank = getattr(self, 'cp_size', 1), getattr(self, 'cp_rank', 0)
        key = (T, str(device), cp_size, cp_rank)
        if key not in self._rope:
            cos, sin = rope_tables(max(T * cp_size, self.cfg.max_seq_len), self.cfg.rope_dim, self.cfg.rope_theta, device)
            self._rope = {key: (cos[cp_rank * T:(cp_rank + 1) * T], sin[cp_rank * T:(cp_rank + 1) * T]) if cp_size > 1 else (cos, sin)}
        return self._rope[key]

    def embed_inputs(self, ids, media=None):
        """Token embeddings, with the <image> / <audio_in> placeholders replaced by encoder outputs and audio-code frames embedded."""
        x = self.embed(ids)
        self._used = set()
        if not self.cfg.multimodal or not media:
            return x
        sp = self.cfg.special
        if media.get('images') is not None:
            self._used.add('vision')
            v = self.vision(media['images'].to(x.dtype if x.dtype != torch.float16 else torch.float32)).to(x.dtype)
            mask = ids == sp['image']
            if int(mask.sum()) != v.shape[0] * v.shape[1]:
                raise ValueError(f"{int(mask.sum())} <image> placeholders but {v.shape[0]} images x {v.shape[1]} tokens = {v.shape[0] * v.shape[1]}")
            x = x.masked_scatter(mask.unsqueeze(-1), v.reshape(-1, v.shape[-1]))
        if media.get('mels') is not None:
            self._used.add('audio_in')
            a = self.audio_in(media['mels']).to(x.dtype)
            mask = ids == sp['audio_in']
            if int(mask.sum()) != a.shape[0] * a.shape[1]:
                raise ValueError(f"{int(mask.sum())} <audio_in> placeholders but {a.shape[0]} clips x {a.shape[1]} tokens = {a.shape[0] * a.shape[1]}")
            x = x.masked_scatter(mask.unsqueeze(-1), a.reshape(-1, a.shape[-1]))
        codes = media.get('audio_codes')
        if codes is not None:
            m = codes[..., 0] >= 0
            if bool(m.any()):
                self._used.add('audio_embed')
                e = self.audio_embed(codes[m] + self._cb_offsets).sum(1).to(x.dtype)
                x = x.masked_scatter(m.unsqueeze(-1), e)
        ic = media.get('image_codes')
        if ic is not None and self.cfg.image_gen:
            m = ic >= 0
            if bool(m.any()):
                self._used.add('image_embed')
                x = x.masked_scatter(m.unsqueeze(-1), self.image_embed(ic[m]).to(x.dtype))
        return x

    def hidden(self, ids, media=None):
        cos, sin = self._tables(ids.shape[1], ids.device)
        x = self.embed_inputs(ids, media)
        aux = z = ids.new_zeros(()).float()
        for b in self.blocks:
            if self.cfg.activation_checkpointing and self.training and torch.is_grad_enabled():
                x, a, zz = checkpoint(b, x, cos, sin, use_reentrant=False)    # the layer is recomputed in backward; every rank does it together
            else:
                x, a, zz = b(x, cos, sin)
            aux, z = aux + a, z + zz
        return self.norm(x), aux, z

    def _logits(self, x):
        if self.lm_head is not None:
            return self.lm_head(x)
        if self.cfg.head_fp8_real:                                    # tied embedding as the head, multiplied in FP8
            from fp8_linear import fp8_matmul
            return fp8_matmul(x.reshape(-1, x.shape[-1]), self.embed.weight.t().to(x.dtype)).reshape(*x.shape[:-1], -1)
        return F.linear(x, self.embed.weight)

    def forward(self, ids, targets=None, media=None):
        """ids [B,T] text ids with placeholders; targets [B,T] next-token ids (-100 = no loss);
        media (optional dict): images [N,3,H,W], mels [N,n_mels,frames], audio_codes [B,T,C] (-1 where the position is not a speech
        frame), audio_targets [B,T,C] (-100 where the next position is not a speech frame)."""
        x, aux, z = self.hidden(ids, media)
        logits = self._logits(x)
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
                self._used.add('audio_head')
                al = self.audio_head(x[tm]).float().view(-1, C, K)
                ace = F.cross_entropy(al.reshape(-1, K), at[tm].reshape(-1))
                total = total + self.cfg.audio_loss_coef * ace
                parts['audio_ce'] = ace.detach()
        it = media.get('image_targets') if (media and self.cfg.image_gen) else None
        if it is not None:
            im = it != -100
            if bool(im.any()):
                self._used.add('image_head')
                ice = F.cross_entropy(self.image_head(x[im]).float(), it[im])
                total = total + self.cfg.image_loss_coef * ice
                parts['image_ce'] = ice.detach()
        if getattr(self, '_touch_all', False) and self.cfg.multimodal and self.training:
            total = total + self._touch_unused(x)
        return logits, total, parts

    def _touch_unused(self, x):
        """With FSDP every rank must produce a gradient for the same set of weights on every step. A batch with no picture (or no speech) would
        leave the eyes (or ears, or voice) without one on that rank only. Run the unused parts on a blank input and add 0 times the result."""
        c, dev, dt = self.cfg, x.device, x.dtype
        used, extra = getattr(self, '_used', set()), x.new_zeros(()).float()
        if 'vision' not in used:
            extra = extra + self.vision(torch.zeros(1, 3, c.image_size, c.image_size, device=dev, dtype=dt)).float().sum() * 0
        if 'audio_in' not in used:
            extra = extra + self.audio_in(torch.zeros(1, c.n_mels, 8, device=dev, dtype=dt)).float().sum() * 0
        if 'audio_embed' not in used:
            extra = extra + self.audio_embed(self._cb_offsets.unsqueeze(0)).float().sum() * 0
        if 'audio_head' not in used:
            extra = extra + self.audio_head(x[:1, :1]).float().sum() * 0
        if c.image_gen:
            if 'image_embed' not in used:
                extra = extra + self.image_embed.weight[:1].float().sum() * 0
            if 'image_head' not in used:
                extra = extra + self.image_head(x[:1, :1]).float().sum() * 0
        return extra

    @torch.no_grad()
    def speak(self, ids, n_frames, media=None, stop_at_end=False):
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
            if stop_at_end and B == 1:
                lg = self._logits(h)
                if int(lg.argmax(-1)) == sp['audio_end']:                  # the model chose to stop talking
                    break
            frames.append(nxt)
            ids = torch.cat([ids, torch.full((B, 1), sp['audio_out'], dtype=ids.dtype, device=ids.device)], 1)
            codes = torch.cat([codes, nxt.unsqueeze(1)], 1)
        return torch.stack(frames, 1) if frames else torch.zeros(B, 0, C, dtype=torch.long, device=ids.device)

    @torch.no_grad()
    def draw(self, ids, cfg_scale=1.0, temperature=1.0, top_k=0, uncond_ids=None, generator=None, media=None):
        """Write an image: ids must end with the <image_out> marker (prompt text before it). Returns image codes [B, image_grid^2] (raster order, row by row)
        for the image codec to turn into pixels. Samples with `temperature` and `top_k` (temperature <= 0: greedy, which tends to make flat images).
        cfg_scale > 1 is classifier-free guidance: logits = uncond + scale * (cond - uncond), where uncond is the same position with the prompt removed
        (`uncond_ids`, default just the marker); it only helps if the training data had some examples with the prompt left out (see mm_data 'drop_prompt').
        Recomputes the whole sequence for every token: slow, fine for tests and small images."""
        if not self.cfg.image_gen:
            raise ValueError('this model was not built with image_gen')
        self.eval()
        sp, B, n = self.cfg.special, ids.shape[0], self.cfg.image_out_tokens
        if int(ids[0, -1]) != sp['image_out']:
            raise ValueError('ids must end with the <image_out> marker')
        if ids.shape[1] + n + 1 > self.cfg.max_seq_len:
            raise ValueError('prompt + %d image tokens exceed max_seq_len %d' % (n, self.cfg.max_seq_len))
        uids = uncond_ids if uncond_ids is not None else ids[:, -1:]
        codes_hist = []
        def logits_for(seq, hist):
            ic = torch.full(seq.shape, -1, dtype=torch.long, device=seq.device)
            if hist:
                ic[:, seq.shape[1] - len(hist):] = torch.stack(hist, 1)
            x, _, _ = self.hidden(seq, dict(media or {}, image_codes=ic) if hist else media)
            return self.image_head(x[:, -1]).float()
        seq_c, seq_u = ids, uids
        for _ in range(n):
            lg = logits_for(seq_c, codes_hist)
            if cfg_scale != 1.0:
                lu = logits_for(seq_u, codes_hist)
                lg = lu + cfg_scale * (lg - lu)
            if temperature <= 0:
                nxt = lg.argmax(-1)
            else:
                lg = lg / temperature
                if top_k:
                    kth = lg.topk(min(top_k, lg.shape[-1]), -1).values[:, -1:]
                    lg = lg.masked_fill(lg < kth, float('-inf'))
                nxt = torch.multinomial(lg.softmax(-1), 1, generator=generator)[:, 0]
            codes_hist.append(nxt)
            mark = torch.full((B, 1), sp['image_out'], dtype=ids.dtype, device=ids.device)
            seq_c, seq_u = torch.cat([seq_c, mark], 1), torch.cat([seq_u, mark], 1)
        return torch.stack(codes_hist, 1)

    def expert_params(self):
        return [p for n, p in self.named_parameters() if '.experts.' in n]

    def dense_params(self):
        return [p for n, p in self.named_parameters() if '.experts.' not in n and p.requires_grad]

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

    @torch.no_grad()
    def generate_cached(self, ids, n_new, temperature=0.0, kv_fp8=None, cache_dtype=None):
        """Same result as `generate` (greedy: identical tokens in fp32) but with a KV cache: the prompt is processed once, then one token per step.
        kv_fp8 (default cfg.kv_cache_fp8) stores the cache as FP8. Text ids only; single process (no expert/context parallelism); prompt + n_new must fit in
        max_seq_len. Afterwards `self.last_kv_bytes` is the bytes the cache used. Returns the ids with the new tokens appended."""
        from kv_cache import LayerCache
        if self.ep_size > 1 or getattr(self, 'cp_size', 1) > 1 or self.layer_range != (0, self.cfg.n_layers):
            raise ValueError('generate_cached runs on one process with the whole model (no expert/context/pipeline parallelism)')
        if ids.shape[1] + n_new > self.cfg.max_seq_len:
            raise ValueError('prompt (%d) + n_new (%d) exceeds max_seq_len (%d); the cache has no room, and it does not re-crop' % (ids.shape[1], n_new, self.cfg.max_seq_len))
        self.eval()
        fp8 = self.cfg.kv_cache_fp8 if kv_fp8 is None else kv_fp8
        B, T0 = ids.shape
        dt = cache_dtype or self.embed.weight.dtype
        caches = [LayerCache(self.cfg, B, self.cfg.max_seq_len, fp8, dt, ids.device) for _ in self.blocks]
        cos_all, sin_all = self._tables(self.cfg.max_seq_len, ids.device)
        cur, pos = ids, 0
        for step in range(n_new):
            new = cur[:, pos:]                                                  # the prompt on the first step, then the one new token
            x = self.embed(new)
            cos, sin = cos_all[pos:pos + new.shape[1]], sin_all[pos:pos + new.shape[1]]
            for b, c in zip(self.blocks, caches):
                x = b.forward_cached(x, cos, sin, c, pos)
            logits = self._logits(self.norm(x[:, -1:]))[:, -1]
            nxt = logits.argmax(-1, keepdim=True) if temperature <= 0 else torch.multinomial((logits / temperature).softmax(-1), 1)
            pos += new.shape[1]
            cur = torch.cat([cur, nxt], 1)
        self.last_kv_bytes = sum(c.nbytes(pos) for c in caches)
        return cur

    def load_full_state(self, full: dict):
        """Load a single-process model's state_dict into this (possibly expert-parallel) model by slicing the experts."""
        own = self.state_dict()
        lo, hi = self.ep_rank * self.blocks[0].moe.e_local, (self.ep_rank + 1) * self.blocks[0].moe.e_local
        for k, v in full.items():
            own[k].copy_(v[lo:hi] if '.experts.' in k and self.ep_size > 1 else v)


@torch.no_grad()
def sync_gradients(model: MoETransformer, world_size: int, group=None, dense_sharded=False):
    """After backward, with every rank on a different batch and experts split across the same ranks.
    Non-expert weights are replicated: average their gradients. Expert weights are unique to one rank, and their
    gradient already holds the contributions of every rank's tokens (they arrived through the all-to-all), so only
    the 1/world_size of the data-parallel average is applied."""
    if world_size == 1:
        return
    if dense_sharded and getattr(model, '_fsdp_sums', False):      # this FSDP summed the pieces instead of averaging (measured in shard_dense_weights)
        for p in model.dense_params():
            if p.grad is not None:
                p.grad.div_(world_size)
    for p in ([] if dense_sharded else model.dense_params()):
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=group)
        p.grad.div_(world_size)
    for p in model.expert_params():
        if p.grad is not None:
            p.grad.div_(world_size)


def _probe_fsdp_sums(device):
    """True if this PyTorch/backend's FSDP SUMS gradients across ranks, False if it already averages them."""
    from torch.distributed.fsdp import fully_shard
    world, rank = dist.get_world_size(), dist.get_rank()
    lin = nn.Linear(4, 4 * world, bias=False, device=device)
    with torch.no_grad():
        lin.weight.zero_()
    fully_shard(lin)
    lin(torch.full((1, 4), float(rank + 1), device=device)).sum().backward()
    g = lin.weight.grad
    g = (g.to_local() if hasattr(g, 'to_local') else g).float().mean().item()
    mean_expected = (world + 1) / 2
    return abs(g - mean_expected * world) < abs(g - mean_expected)


def shard_dense_weights(model: MoETransformer):
    """Fully shard the NON-expert weights (attention, embeddings, routers, eyes, ears, voice) across all ranks with PyTorch FSDP2
    (fully_shard): each layer's weights are gathered just before it runs and freed after, and gradients are reduce-scattered, so a rank
    holds 1/world of the dense weights, gradients and Adam state instead of a full copy. Expert weights are left alone (they are already
    split by expert parallelism). Call after moving the model to its device. Use sync_gradients(..., dense_sharded=True) afterwards.
    Only forward() is hooked: call the model through model(...), not model.hidden()/speak() directly."""
    from torch.distributed.fsdp import fully_shard
    experts = set(model.expert_params())
    model._touch_all = True
    for b in model.blocks:
        fully_shard(b, ignored_params=set(b.moe.experts.parameters()))
    fully_shard(model, ignored_params=experts)
    # FSDP's own divide-by-world differs between PyTorch versions and backends (found on torch 2.8: gradients came out world-size times too
    # large on the gloo backend). So measure it once with a tiny probe instead of assuming.
    model._fsdp_sums = _probe_fsdp_sums(next(model.parameters()).device)
    return model


def _is_sharded(p):
    return hasattr(p, 'to_local')


@torch.no_grad()
def clip_global_grad_norm(model: MoETransformer, max_norm: float, world_size: int, group=None):
    """Clip by the norm of the WHOLE model's gradient, identical on every rank. (Replicated dense weights are counted once;
    expert weights and FSDP-sharded dense weights are different pieces on every rank, so their squares are summed over ranks.)"""
    rep = pieces = 0.0
    dev = None
    expert_ids = {id(p) for p in model.expert_params()}
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.to_local() if _is_sharded(p.grad) else p.grad
        dev = g.device
        sq = g.float().pow(2).sum()
        if _is_sharded(p) or id(p) in expert_ids:
            pieces = pieces + sq
        else:
            rep = rep + sq
    if dev is None:
        return torch.zeros(())
    pieces = torch.as_tensor(pieces, device=dev, dtype=torch.float32)
    if world_size > 1:
        dist.all_reduce(pieces, group=group)
    total = (torch.as_tensor(rep, device=dev, dtype=torch.float32) + pieces).sqrt()
    coef = (max_norm / (total + 1e-6)).clamp(max=1.0)
    for p in model.parameters():
        if p.grad is not None:
            p.grad.mul_(coef)
    return total
