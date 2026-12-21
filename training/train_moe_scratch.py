"""Pretrain a sparse Mixture-of-Experts transformer from scratch (not fine-tuning: the weights start random).

  Dry run, prints parameter counts and memory estimate, needs no data and no GPU:
      python train_moe_scratch.py --config config_moe_proof.yaml --dry-run
  One GPU:
      python train_moe_scratch.py --config config_moe_proof.yaml --max-steps 20
  Several GPUs on one or more machines, experts split across all of them (run the same command on every node):
      bash launch_moe.sh config_moe_proof.yaml --max-steps 20

STATUS: tested on CPU (including expert parallelism on 2 processes). Never run on a GPU or a cluster.
The target-size config (config_moe_target.yaml) is a design spec and refuses to start. Read MOE_FROM_SCRATCH.md.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from moe_model import MoEConfig, MoETransformer, count_params, sync_gradients
from mm_data import collate


def load_config(path):
    cfg = yaml.safe_load(open(path, encoding='utf-8'))
    for k in ('model', 'data_dir', 'output_dir'):
        if k not in cfg:
            raise SystemExit(f'{path}: missing "{k}".')
    return cfg


def memory_estimate_gb(mc: MoEConfig, world: int, micro_bs: int, seq_len: int, bf16: bool):
    """Per-GPU rough memory for this code's layout: experts split across ranks, everything else replicated.
    fp32 weights + fp32 gradients + two fp32 Adam moments = 16 bytes per parameter held; plus activations (rough)."""
    c = count_params(mc)
    held = c['dense'] + c['experts'] / world
    states = held * 16 / 1e9
    act_per_layer = micro_bs * seq_len * (mc.d_model * 34 + mc.top_k * mc.expert_dim * 6) * (2 if bf16 else 4) / 1e9 / 4   # checkpoint-free, rough
    return {'states_gb': states, 'activations_gb': act_per_layer * mc.n_layers, 'held_params': held}


class Shards:
    def __init__(self, d, split, seq_len, seed):
        meta = json.load(open(Path(d) / 'meta.json'))
        self.vocab = int(meta['vocab_size'])
        p = Path(d) / f'{split}.bin'
        if not p.exists():
            raise SystemExit(f'{p} not found. Run prepare_tokens.py first.')
        self.arr = np.memmap(p, dtype=np.dtype(meta['dtype']), mode='r')
        self.n, self.seq_len = len(self.arr), seq_len
        if self.n < seq_len + 2:
            raise SystemExit(f'{p} has only {self.n} tokens; need more than seq_len ({seq_len}). Add more text or lower seq_len.')
        self.rng = np.random.default_rng(seed)

    def batch(self, bs, device):
        starts = self.rng.integers(0, self.n - self.seq_len - 1, size=bs)
        x = np.stack([self.arr[s:s + self.seq_len + 1].astype(np.int64) for s in starts])
        t = torch.from_numpy(x)
        return t[:, :-1].to(device), t[:, 1:].to(device), None


class MMExamples:
    """Multimodal examples written by prepare_multimodal.py (lists of examples, held in memory: proof scale)."""

    def __init__(self, d, split, mc: MoEConfig, seed):
        meta = json.load(open(Path(d) / 'meta.json'))
        if not meta.get('multimodal'):
            raise SystemExit(f'{d} was made by prepare_tokens.py (text only). A multimodal model needs prepare_multimodal.py.')
        for k_data, k_model in (('image_size', 'image_size'), ('patch_size', 'patch_size'), ('n_mels', 'n_mels'), ('audio_codebooks', 'audio_codebooks'), ('audio_codebook_size', 'audio_codebook_size')):
            if meta[k_data] != getattr(mc, k_model):
                raise SystemExit(f'{d}/meta.json has {k_data}={meta[k_data]} but the model has {getattr(mc, k_model)}. Make them match.')
        p = Path(d) / f'{split}.pt'
        self.items = torch.load(p, weights_only=False) if p.exists() else []
        if not self.items:
            raise SystemExit(f'{p} is missing or empty. Run prepare_multimodal.py first.')
        longest = max(len(e['ids']) for e in self.items)
        if longest > mc.max_seq_len:
            raise SystemExit(f'The longest example has {longest} tokens but max_seq_len is {mc.max_seq_len}. Raise max_seq_len or re-run prepare_multimodal.py with a smaller --max-len.')
        self.mc, self.vocab, self.rng = mc, int(meta['vocab_size']), np.random.default_rng(seed)

    def batch(self, bs, device):
        pick = self.rng.integers(0, len(self.items), size=bs)
        return collate([self.items[i] for i in pick], self.mc, device)


def lr_at(step, cfg):
    warm, total, peak = cfg['warmup_steps'], cfg['max_steps'], cfg['lr']
    floor = peak * cfg.get('min_lr_ratio', 0.1)
    if step < warm:
        return peak * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * prog))


def save_ckpt(out, step, model, opt, rank, cfg, mc):
    d = Path(out) / f'step_{step}'
    d.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'step': step}, d / f'rank{rank}.pt')
    if rank == 0:
        json.dump({'step': step, 'model': mc.to_dict(), 'train': {k: v for k, v in cfg.items() if k != 'model'}}, open(d / 'meta.json', 'w'), indent=2)
        (Path(out) / 'latest').write_text(str(step))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--allow-spec-only', action='store_true', help='start a config marked spec_only (you must have the cluster)')
    ap.add_argument('--device', default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.max_steps:
        cfg['max_steps'] = a.max_steps
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    mcd = dict(cfg['model'])
    seq_len = int(cfg.get('seq_len', mcd.get('max_seq_len', 2048)))
    mcd['max_seq_len'] = max(seq_len, int(mcd.get('max_seq_len', seq_len)))

    if str(mcd.get('vocab_size', 'auto')) in ('auto', '0') and not a.dry_run:
        mcd['vocab_size'] = json.load(open(Path(cfg['data_dir']) / 'meta.json'))['vocab_size']
    elif str(mcd.get('vocab_size', 'auto')) in ('auto', '0'):
        mcd['vocab_size'] = 32000
    mc = MoEConfig.from_dict(mcd)

    c = count_params(mc)
    micro_bs, accum = int(cfg.get('micro_batch_size', 1)), int(cfg.get('grad_accum', 1))
    use_bf16 = bool(cfg.get('bf16', True))
    ep = int(cfg.get('ep_size', world))
    if ep != world:
        raise SystemExit(f'ep_size ({ep}) must equal the number of processes ({world}) in this version: experts are split across all ranks. '
                         f'Launch with {ep} processes or set ep_size: {world}.')
    if mc.n_experts % world:
        raise SystemExit(f'n_experts ({mc.n_experts}) must divide evenly by the number of processes ({world}).')
    mem = memory_estimate_gb(mc, world, micro_bs, seq_len, use_bf16)
    if rank == 0:
        print(f"model: {c['total'] / 1e9:.3f}B parameters, {c['active'] / 1e9:.3f}B active per token ({c['active_fraction'] * 100:.1f}%); "
              f"{mc.n_layers} layers, {mc.n_experts} experts, top-{mc.top_k}, vocab {mc.vocab_size}")
        if mc.multimodal:
            print(f"  eyes (vision) {c['vision'] / 1e6:.1f}M, ears (audio in) {c['audio_in'] / 1e6:.1f}M, voice (audio out) {c['audio_out'] / 1e6:.1f}M parameters; "
                  f"{mc.image_tokens} tokens per image, {mc.audio_codebooks} audio codes per speech frame")
        print(f"each of {world} GPU(s) holds {mem['held_params'] / 1e9:.3f}B parameters; rough memory {mem['states_gb']:.1f} GB for weights, gradients and Adam "
              f"+ about {mem['activations_gb']:.1f} GB activations (estimate)")
        tokens_step = micro_bs * accum * seq_len * world
        print(f"tokens per step: {tokens_step:,}; planned steps {cfg['max_steps']} -> {tokens_step * cfg['max_steps'] / 1e9:.3f}B tokens")
    if str(cfg.get('status', 'runnable')) == 'spec_only' and not a.allow_spec_only:
        raise SystemExit('This config is a design spec (status: spec_only). It has never been run and needs a large cluster. '
                         'Run the proof config first, or pass --allow-spec-only if you really have the hardware.')
    if a.dry_run:
        return

    device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if world > 1:
        if device == 'cuda':
            torch.cuda.set_device(local)
            device = f'cuda:{local}'
        dist.init_process_group('nccl' if device.startswith('cuda') else 'gloo')
    torch.manual_seed(int(cfg.get('seed', 1)))                       # same init on every rank for the replicated weights
    model = MoETransformer(mc, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD if world > 1 else None)
    # experts must differ across ranks, so re-seed just the expert weights per rank
    g = torch.Generator().manual_seed(int(cfg.get('seed', 1)) * 1000 + rank)
    for p in model.expert_params():
        p.data.normal_(0.0, mc.init_std, generator=g)
    model.to(device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': cfg.get('weight_decay', 0.1)}, {'params': nodecay, 'weight_decay': 0.0}],
                            lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))), fused=device.startswith('cuda'))
    out = cfg['output_dir']
    step0 = 0
    if a.resume and (Path(out) / 'latest').exists():
        s = int((Path(out) / 'latest').read_text())
        ck = torch.load(Path(out) / f'step_{s}' / f'rank{rank}.pt', map_location=device)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); step0 = ck['step']
        if rank == 0:
            print(f'resumed from step {step0}')

    if mc.multimodal:
        train = MMExamples(cfg['data_dir'], 'train', mc, 100 + rank)
        val = MMExamples(cfg['data_dir'], 'val', mc, 7) if (Path(cfg['data_dir']) / 'val.pt').exists() and torch.load(Path(cfg['data_dir']) / 'val.pt', weights_only=False) else None
    else:
        train = Shards(cfg['data_dir'], 'train', seq_len, 100 + rank)
        val = Shards(cfg['data_dir'], 'val', seq_len, 7) if (Path(cfg['data_dir']) / 'val.bin').exists() else None
    if train.vocab != mc.vocab_size:
        raise SystemExit(f'Data vocab ({train.vocab}) does not match the model vocab ({mc.vocab_size}). Set vocab_size: auto or re-run prepare_tokens.py.')
    amp = torch.autocast(device_type='cuda' if device.startswith('cuda') else 'cpu', dtype=torch.bfloat16, enabled=use_bf16 and device.startswith('cuda'))
    log_every, eval_every, save_every = cfg.get('log_every', 10), cfg.get('eval_every', 0), cfg.get('save_every', 0)
    Path(out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(out) / 'train_log.jsonl', 'a') if rank == 0 else None
    t0, tok_seen = time.time(), 0

    def reduce_mean(x):
        t = torch.tensor([float(x)], device=device)
        if world > 1:
            dist.all_reduce(t); t /= world
        return float(t)

    def speech_loss(total, n):
        t = torch.tensor([total, float(n)], device=device)
        if world > 1:
            dist.all_reduce(t)
        return round(float(t[0] / t[1]), 4) if float(t[1]) > 0 else None

    for step in range(step0, cfg['max_steps']):
        model.train()
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step, cfg)
        acc = {'ce': 0.0, 'aux': 0.0, 'z': 0.0}
        a_sum, a_n = 0.0, 0
        for _ in range(accum):
            x, y, media = train.batch(micro_bs, device)
            with amp:
                _, loss, parts = model(x, y, media)
            (loss / accum).backward()
            for k in acc:
                acc[k] += float(parts[k]) / accum
            if 'audio_ce' in parts:                       # only batches that contain speech to be spoken have a speech loss
                a_sum, a_n = a_sum + float(parts['audio_ce']), a_n + 1
            tok_seen += x.numel() * world
        sync_gradients(model, world)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.0))
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0 or step + 1 == cfg['max_steps']:
            row = {'step': step + 1, 'ce': round(reduce_mean(acc['ce']), 4), **({'audio_ce': speech_loss(a_sum, a_n)} if mc.multimodal else {}), 'aux': round(reduce_mean(acc['aux']), 4), 'z': round(reduce_mean(acc['z']), 4),
                   'lr': round(opt.param_groups[0]['lr'], 7), 'grad_norm': round(float(gn), 3),
                   'busiest_expert_x': round(max(model.load_stats()), 2), 'tokens_per_s': int(tok_seen / max(1e-9, time.time() - t0))}
            if rank == 0:
                print(json.dumps(row)); logf.write(json.dumps(row) + '\n'); logf.flush()
        if val is not None and eval_every and (step + 1) % eval_every == 0:
            model.eval()
            with torch.no_grad():
                ces = []
                for _ in range(cfg.get('eval_batches', 8)):
                    x, y, media = val.batch(micro_bs, device)
                    with amp:
                        _, _, parts = model(x, y, media)
                    ces.append(float(parts['ce']))
            v = reduce_mean(sum(ces) / len(ces))
            if rank == 0:
                print(json.dumps({'step': step + 1, 'val_ce': round(v, 4), 'val_ppl': round(math.exp(min(v, 20)), 2)}))
        if save_every and (step + 1) % save_every == 0:
            save_ckpt(out, step + 1, model, opt, rank, cfg, mc)
    save_ckpt(out, cfg['max_steps'], model, opt, rank, cfg, mc)
    if rank == 0:
        print(f'done. checkpoints in {out}/')
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
