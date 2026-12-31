"""Shared by sft_moe.py and dpo_moe.py: start from a checkpoint (the model block is read FROM that checkpoint, so it cannot drift), distributed setup,
padding, and the checkpoint writer that records the stage."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

import stages
from moe_model import MoEConfig, MoETransformer
from train_moe_scratch import load_weights, save_ckpt

IGNORE = -100


def setup(device_arg=None):
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    device = device_arg or ('cuda' if torch.cuda.is_available() else 'cpu')
    if world > 1:
        if device == 'cuda':
            torch.cuda.set_device(local)
            device = f'cuda:{local}'
        dist.init_process_group('nccl' if device.startswith('cuda') else 'gloo')
    return world, rank, device


def load_parent(parent_dir, parent_meta, world, rank, device, seed=1, trainable=True):
    """Model with the parent's own config and weights. The parent must have been written by the same number of processes."""
    mc = MoEConfig.from_dict(parent_meta['model'])
    from fp8_linear import check_model_fp8
    check_model_fp8(mc, device)                                       # the FP8 switches come from the parent's config: refuse clearly if this device cannot run them
    if mc.n_experts % world:
        raise SystemExit(f'n_experts ({mc.n_experts}) must divide evenly by the number of processes ({world}).')
    f = Path(parent_dir) / f'rank{rank}.pt'
    if not f.exists():
        raise SystemExit(f'{f} not found: the checkpoint was written by a different number of processes than this run uses ({world}). Use the same number.')
    torch.manual_seed(seed)
    model = MoETransformer(mc, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD if world > 1 else None)
    ck = torch.load(f, map_location=device)
    missing = set(model.state_dict()) - set(ck['model'])
    if missing:
        raise SystemExit(f'checkpoint is missing {len(missing)} weights, e.g. {sorted(missing)[0]}.')
    model.to(device)
    load_weights(ck, model)
    del ck
    for p in model.parameters():
        p.requires_grad_(trainable)
    return model, mc


def make_optimizer(model, cfg, device):
    decay = [p for p in model.parameters() if p.dim() >= 2 and p.requires_grad]
    nodecay = [p for p in model.parameters() if p.dim() < 2 and p.requires_grad]
    groups = [{'params': decay, 'weight_decay': cfg.get('weight_decay', 0.0)}, {'params': nodecay, 'weight_decay': 0.0}]
    kind = cfg.get('optimizer', 'adamw')
    if kind == 'adamw_fp8':                                            # EXPERIMENTAL: Adam moments stored in FP8, see fp8_optim.py
        from fp8_optim import Fp8AdamW
        return Fp8AdamW(groups, lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))), seed=int(cfg.get('seed', 1)) + 31 * int(os.environ.get('RANK', 0)))
    if kind != 'adamw':
        raise SystemExit("optimizer must be 'adamw' or 'adamw_fp8'")
    return torch.optim.AdamW(groups, lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))), fused=device.startswith('cuda') or None)


def pad_batch(rows, pad_id, device):
    """rows: list of (ids, labels). Returns x, y: inputs ids[:-1] and targets labels[1:] right-padded (pad inputs, -100 targets)."""
    n = max(len(i) for i, _ in rows) - 1
    x = torch.full((len(rows), n), pad_id, dtype=torch.long)
    y = torch.full((len(rows), n), IGNORE, dtype=torch.long)
    for k, (ids, lab) in enumerate(rows):
        x[k, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[k, :len(ids) - 1] = torch.tensor(lab[1:])
    return x.to(device), y.to(device)


def sequence_logprobs(model, x, y):
    """Sum of log-probabilities of the target tokens (where y != -100), one value per row, plus the number of scored tokens."""
    logits = model(x)
    lp = torch.log_softmax(logits.float(), dim=-1)
    m = y != IGNORE
    tok = lp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1) * m
    return tok.sum(-1), m.sum(-1)


def save_stage(out, step, model, opt, rank, cfg, mc, stage, parent_dir, parent_meta, planned, tokens_this_stage):
    meta = stages.child_meta(stage, parent_dir, parent_meta, step, planned, tokens_this_stage)
    save_ckpt(out, step, model, opt, rank, {**cfg, 'stage': stage}, mc, meta)


def mean_over_ranks(x, world, device):
    t = torch.tensor([float(x)], device=device)
    if world > 1:
        dist.all_reduce(t)
        t /= world
    return float(t)
