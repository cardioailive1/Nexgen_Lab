"""Pretrain a sparse Mixture-of-Experts transformer from scratch (not fine-tuning: the weights start random).

  Dry run, prints parameter counts and memory estimate, needs no data and no GPU:
      python train_moe_scratch.py --config config_moe_proof.yaml --dry-run
  One GPU:
      python train_moe_scratch.py --config config_moe_proof.yaml --max-steps 20
  Several GPUs on one or more machines, experts split across all of them (run the same command on every node):
      bash launch_moe.sh config_moe_proof.yaml --max-steps 20

Config keys beyond the model block: stage/init_from (mid-training), cp_size (context parallelism), keep_checkpoints, max_bad_steps,
data_mix ({shard-name-substring: weight}), max_open_shards. Fault tolerance and the order to climb in: SCALE_LADDER.md.

STATUS: tested on CPU (including expert parallelism on 2 processes). On a GPU only 30 steps of the 1B proof on one A100 have run; never a cluster.
The target-size config (config_moe_target.yaml) is a design spec and refuses to start. Read MOE_FROM_SCRATCH.md.
"""
import argparse
import collections
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from moe_model import MoEConfig, MoETransformer, count_params, sync_gradients, shard_dense_weights, clip_global_grad_norm
from mm_data import collate
import stages


def load_config(path):
    cfg = yaml.safe_load(open(path, encoding='utf-8'))
    for k in ('model', 'data_dir', 'output_dir'):
        if k not in cfg:
            raise SystemExit(f'{path}: missing "{k}".')
    return cfg


def memory_estimate_gb(mc: MoEConfig, world: int, micro_bs: int, seq_len: int, bf16: bool, shard_dense: bool = False):
    """Per-GPU rough memory. Experts are split across ranks; the other weights are copied on every rank unless shard_dense (FSDP) is on.
    fp32 weights + fp32 gradients + two fp32 Adam moments = 16 bytes per parameter held; plus activations (rough).
    With activation checkpointing only each layer's input is kept (plus one layer being recomputed)."""
    c = count_params(mc)
    held = (c['dense'] / world if shard_dense else c['dense']) + c['experts'] / world
    states = held * 16 / 1e9
    act_per_layer = micro_bs * seq_len * (mc.d_model * 34 + mc.top_k * mc.expert_dim * 6) * (2 if bf16 else 4) / 1e9 / 4   # rough
    if mc.activation_checkpointing:
        acts = act_per_layer * 2 + mc.n_layers * micro_bs * seq_len * mc.d_model * (2 if bf16 else 4) / 1e9
    else:
        acts = act_per_layer * mc.n_layers
    return {'states_gb': states, 'activations_gb': acts, 'held_params': held}


class Shards:
    """Text tokens: either one train.bin (prepare_tokens.py) or many shard files listed in meta.json (prepare_tokens_sharded.py).
    Each step takes a random window from a random shard, chosen in proportion to its size; windows never cross shards. Sampling is with
    replacement (not epoch-exact), seeded per data-parallel group so groups see different data, and the seed includes the step a run resumed
    from, so a resumed run does not replay the data it already saw.
    Scale: shard files are opened on demand and at most `max_open` stay open (a trillion tokens is thousands of shards, more than the usual
    open-file limit). `mix` = {substring: weight} re-weights shards by file name, e.g. {'code': 2.0, 'web': 1.0}: a shard's chance is its size
    times the weight of the first substring its name contains (weight 1 if none matches)."""

    def __init__(self, d, split, seq_len, seed, mix=None, max_open=256):
        meta = json.load(open(Path(d) / 'meta.json'))
        self.vocab = int(meta['vocab_size'])
        files = (meta.get('shards') or {}).get(split) or [f'{split}.bin']
        dt = np.dtype(meta['dtype'])
        self.dt, self.paths, self.lens, self.names = dt, [], [], []
        for f in files:
            p = Path(d) / f
            if not p.exists():
                raise SystemExit(f'{p} not found. Run prepare_tokens.py or prepare_tokens_sharded.py first.')
            n = p.stat().st_size // dt.itemsize
            if n >= seq_len + 2:
                self.paths.append(p); self.lens.append(n); self.names.append(str(f))
        self.n, self.seq_len = sum(self.lens), seq_len
        if not self.paths:
            raise SystemExit(f'No {split} shard in {d} has more than seq_len ({seq_len}) tokens. Add more text or lower seq_len.')
        w = np.array([n - seq_len - 1 for n in self.lens], dtype=np.float64)
        for i, name in enumerate(self.names):
            for sub, wt in (mix or {}).items():
                if sub in name:
                    w[i] *= float(wt)
                    break
        if w.sum() <= 0:
            raise SystemExit('data_mix gives every shard weight 0.')
        self.p = w / w.sum()
        self.rng = np.random.default_rng(seed)
        self.max_open, self._open = max_open, collections.OrderedDict()

    def _arr(self, k):
        if k in self._open:
            self._open.move_to_end(k)
            return self._open[k]
        a = np.memmap(self.paths[k], dtype=self.dt, mode='r')
        self._open[k] = a
        while len(self._open) > self.max_open:
            self._open.popitem(last=False)
        return a

    def batch(self, bs, device):
        which = self.rng.choice(len(self.paths), size=bs, p=self.p)
        rows = []
        for k in which:
            s = int(self.rng.integers(0, self.lens[k] - self.seq_len - 1))
            rows.append(self._arr(k)[s:s + self.seq_len + 1].astype(np.int64))
        t = torch.from_numpy(np.stack(rows))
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
        if mc.image_gen or meta.get('image_gen'):
            for k in ('image_gen', 'image_grid', 'image_codebook_size'):
                if meta.get(k, False if k == 'image_gen' else None) != getattr(mc, k):
                    raise SystemExit(f'{d}/meta.json has {k}={meta.get(k)} but the model has {getattr(mc, k)}. Make them match (prepare_multimodal.py --image-pairs sets them).')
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


def _local(x):
    """FSDP pieces (DTensors) are saved as this rank's local shard; a checkpoint must be resumed with the same number of processes."""
    if hasattr(x, 'to_local'):
        return x.to_local().detach().cpu()
    if isinstance(x, dict):
        return {k: _local(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_local(v) for v in x]
    return x


def _atomic_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    json.dump(obj, open(tmp, 'w'), indent=2)
    os.replace(tmp, path)


def save_ckpt(out, step, model, opt, rank, cfg, mc, stage_meta=None, keep=0):
    """Every rank writes its own file to a temporary name and renames it when finished (a crash mid-write leaves no half file under the real
    name). Only after ALL ranks are done does rank 0 write meta.json, the COMPLETE marker and `latest`, so a checkpoint without COMPLETE
    is never resumed from. keep > 0 deletes all but the newest `keep` complete checkpoints."""
    d = Path(out) / f'step_{step}'
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'rank{rank}.pt'
    torch.save({'model': _local(model.state_dict()), 'opt': _local(opt.state_dict()), 'step': step}, str(f) + '.tmp')
    os.replace(str(f) + '.tmp', f)
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if world > 1:
        dist.barrier()
    if rank == 0:
        _atomic_json(d / 'meta.json', {'step': step, 'world_size': world, 'model': mc.to_dict(), 'train': {k: v for k, v in cfg.items() if k != 'model'}, **(stage_meta or {})})
        (d / 'COMPLETE').write_text(str(step))
        (Path(out) / 'latest').write_text(str(step))
        if keep and keep > 0:
            done = sorted((int(p.name[5:]) for p in Path(out).glob('step_*') if (p / 'COMPLETE').exists()))
            for old in done[:-keep]:
                shutil.rmtree(Path(out) / f'step_{old}', ignore_errors=True)
    if world > 1:
        dist.barrier()


def find_resume(out, world):
    """The newest checkpoint that is complete (COMPLETE marker, or the one `latest` points to for checkpoints written before the marker existed)
    and has a file for every rank. Returns (step_dir, step) or (None, 0). Raises if it was written by a different number of processes."""
    out = Path(out)
    legacy = int((out / 'latest').read_text()) if (out / 'latest').exists() else None
    cands = sorted((int(p.name[5:]) for p in out.glob('step_*') if p.name[5:].isdigit()), reverse=True)
    for st in cands:
        d = out / f'step_{st}'
        if not ((d / 'COMPLETE').exists() or st == legacy) or not (d / 'meta.json').exists():
            print(f'skipping step_{st}: not a complete checkpoint')
            continue
        w = json.load(open(d / 'meta.json')).get('world_size')
        if w is not None and w != world:
            raise SystemExit(f'step_{st} was written by {w} processes but this run has {world}. A checkpoint can only be resumed with the same number of processes.')
        missing = [r for r in range(world) if not (d / f'rank{r}.pt').exists()]
        if missing:
            print(f'skipping step_{st}: rank file(s) missing, e.g. rank{missing[0]}.pt')
            continue
        return d, st
    return None, 0


@torch.no_grad()
def v_shape(p, v):
    return p.shape if v.dim() == p.dim() else v.shape


@torch.no_grad()
def load_weights(ck, model):
    """Put saved local weight pieces back (shapes must match exactly; a mismatch is reported by name)."""
    own = dict(model.named_parameters())
    state = model.state_dict()
    for k, v in ck['model'].items():
        t = own.get(k)
        dst = state[k] if t is None else (t.to_local() if hasattr(t, 'to_local') else t.data)
        if tuple(dst.shape) != tuple(v.shape):
            raise SystemExit(f'checkpoint weight {k} has shape {tuple(v.shape)} but the model has {tuple(dst.shape)}: the model block of the config must match the checkpoint it starts from.')
        dst.copy_(v)


@torch.no_grad()
def load_ckpt(ck, model, opt, device):
    """Put saved local pieces back; for FSDP-sharded weights and Adam state the pieces are re-wrapped as DTensors."""
    load_weights(ck, model)
    sd = ck['opt']
    params = [p for g in opt.param_groups for p in g['params']]
    for i, st in sd['state'].items():
        p = params[i]
        if hasattr(p, 'to_local'):
            from torch.distributed.tensor import DTensor
            sd['state'][i] = {k: (DTensor.from_local(v.to(device), p.device_mesh, p.placements, run_check=False, shape=v_shape(p, v), stride=p.stride()) if torch.is_tensor(v) and v.dim() > 0 else v)
                              for k, v in st.items()}
    opt.load_state_dict(sd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--allow-spec-only', action='store_true', help='start a config marked spec_only (you must have the cluster)')
    ap.add_argument('--min-base-tokens', type=int, default=stages.DEFAULT_MIN_BASE_TOKENS, help='mid-training needs a pretrained base that saw at least this many tokens')
    ap.add_argument('--allow-weak-base', action='store_true', help='skip the minimum-token check on the base (pipeline tests only)')
    ap.add_argument('--device', default=None)
    ap.add_argument('--plan-gpus', type=int, default=0, help='with --dry-run: print the memory estimate as if this many GPUs were used')
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.max_steps:
        cfg['max_steps'] = a.max_steps
    world = int(os.environ.get('WORLD_SIZE', 1))
    if a.dry_run and a.plan_gpus:
        world = a.plan_gpus
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    mcd = dict(cfg['model'])
    seq_len = int(cfg.get('seq_len', mcd.get('max_seq_len', 2048)))
    mcd['max_seq_len'] = max(seq_len, int(mcd.get('max_seq_len', seq_len)))

    if str(mcd.get('vocab_size', 'auto')) in ('auto', '0'):
        meta_path = Path(cfg['data_dir']) / 'meta.json'
        if meta_path.exists():                                  # the real vocabulary, for training and for the dry run alike
            mcd['vocab_size'] = json.load(open(meta_path))['vocab_size']
        elif a.dry_run:
            mcd['vocab_size'] = 32000                            # no data yet: a placeholder so the size can still be planned
            print('note: no data in data_dir yet, so the plan uses a placeholder vocabulary of 32000 words')
        else:
            raise SystemExit(f"vocab_size is auto but {meta_path} does not exist. Run the data stage first (pipeline.py or prepare_*.py).")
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
    cp = int(cfg.get('cp_size', 1))
    if cp < 1 or world % cp:
        raise SystemExit(f'cp_size ({cp}) must divide the number of processes ({world}).')
    if cp > 1 and (seq_len % cp or mc.multimodal):
        raise SystemExit(f'cp_size {cp}: seq_len ({seq_len}) must divide evenly and the model must be text-only (context parallelism is not wired for pictures and speech).')
    shard_dense = bool(cfg.get('shard_dense', False))
    if shard_dense and world == 1:
        shard_dense = False                                   # nothing to shard across
    mem = memory_estimate_gb(mc, world, micro_bs, seq_len // cp, use_bf16, shard_dense)      # with context parallelism each GPU holds seq_len / cp tokens of one sequence
    if rank == 0:
        print(f"model: {c['total'] / 1e9:.3f}B parameters, {c['active'] / 1e9:.3f}B active per token ({c['active_fraction'] * 100:.1f}%); "
              f"{mc.n_layers} layers, {mc.n_experts} experts, top-{mc.top_k}, vocab {mc.vocab_size}")
        if mc.multimodal:
            print(f"  eyes (vision) {c['vision'] / 1e6:.1f}M, ears (audio in) {c['audio_in'] / 1e6:.1f}M, voice (audio out) {c['audio_out'] / 1e6:.1f}M parameters; "
                  f"{mc.image_tokens} tokens per image, {mc.audio_codebooks} audio codes per speech frame")
            if mc.image_gen:
                print(f"  drawing (image out) {c['image_out'] / 1e6:.2f}M parameters; {mc.image_out_tokens} image codes of {mc.image_codebook_size} values per picture")
        print(f"switches: activation_checkpointing={mc.activation_checkpointing}, expert_impl={mc.expert_impl}, expert_fp8_real={mc.expert_fp8_real}, expert_fp8_emulated={mc.expert_fp8}, shard_dense={shard_dense}")
        print(f"each of {world} GPU(s) holds {mem['held_params'] / 1e9:.3f}B parameters; rough memory {mem['states_gb']:.1f} GB for weights, gradients and Adam "
              f"+ about {mem['activations_gb']:.1f} GB activations (estimate)")
        tokens_step = micro_bs * accum * seq_len * (world // cp)
        print(f"context parallel: {cp} GPUs share each sequence; data-parallel groups: {world // cp}" if cp > 1 else "context parallel: off")
        print(f"tokens per step: {tokens_step:,}; planned steps {cfg['max_steps']} -> {tokens_step * cfg['max_steps'] / 1e9:.3f}B tokens")
    if str(cfg.get('status', 'runnable')) == 'spec_only' and not a.allow_spec_only:
        raise SystemExit('This config is a design spec (status: spec_only). It has never been run and needs a large cluster. '
                         'Run the proof config first, or pass --allow-spec-only if you really have the hardware.')
    if a.dry_run:
        return
    stage = str(cfg.get('stage', 'pretrain'))
    if stage not in ('pretrain', 'midtrain'):
        raise SystemExit(f'train_moe_scratch.py runs the "pretrain" and "midtrain" stages; "{stage}" has its own script (sft_moe.py, dpo_moe.py).')
    init_from = cfg.get('init_from')
    if stage == 'pretrain' and init_from:
        raise SystemExit('init_from is for stage: midtrain. Pretraining starts from scratch.')
    parent_dir, parent_meta = stages.check_parent(stage, init_from, a.min_base_tokens, a.allow_weak_base)

    device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if world > 1:
        if device == 'cuda':
            torch.cuda.set_device(local)
            device = f'cuda:{local}'
        dist.init_process_group('nccl' if device.startswith('cuda') else 'gloo')
    from fp8_linear import check_model_fp8
    check_model_fp8(mc, device)                                      # refuse at the start, not at step 1
    import fp8_kernels
    fp8_kernels.USE = bool(mc.fused_fp8_kernels)
    if fp8_kernels.USE and not fp8_kernels.available(device):
        print('WARNING: fused_fp8_kernels is on but triton/CUDA is not available here: the plain torch path runs instead')
    if mc.fp8_scaling == 'delayed' and (mc.expert_fp8_real or mc.attn_fp8_real) and shard_dense:
        raise SystemExit('fp8_scaling: delayed cannot be combined with shard_dense: the scale histories of replicated layers would differ between ranks.')
    if cfg.get('optimizer', 'adamw') == 'adamw_fp8' and shard_dense:
        raise SystemExit('optimizer: adamw_fp8 does not support shard_dense (FSDP weights).')
    torch.manual_seed(int(cfg.get('seed', 1)))                       # same init on every rank for the replicated weights
    model = MoETransformer(mc, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD if world > 1 else None)
    # experts must differ across ranks, so re-seed just the expert weights per rank
    g = torch.Generator().manual_seed(int(cfg.get('seed', 1)) * 1000 + rank)
    for p in model.expert_params():
        p.data.normal_(0.0, mc.init_std, generator=g)
    if cp > 1:
        groups = [dist.new_group(list(range(g * cp, (g + 1) * cp))) for g in range(world // cp)]      # every rank must create every group, in the same order
        model.set_context_parallel(groups[rank // cp])
    cp_rank, dp_index = rank % cp, rank // cp
    model.to(device)
    if mc.fp8_master_weights:                                        # EXPERIMENTAL: FP8 trainable master weights, see fp8_master.py
        if cfg.get('optimizer', 'adamw') != 'adamw_fp8':
            raise SystemExit('fp8_master_weights needs optimizer: adamw_fp8 (it steps the FP8 weights with stochastic rounding).')
        if mc.expert_impl != 'loop':
            raise SystemExit('fp8_master_weights works with expert_impl: loop only.')
        if shard_dense:
            raise SystemExit('fp8_master_weights does not support shard_dense.')
        from fp8_master import convert_to_master
        convert_to_master(model)
    if shard_dense:
        shard_dense_weights(model)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and p.requires_grad]            # frozen pretrained towers are not optimised
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2 and p.requires_grad]
    if cfg.get('optimizer', 'adamw') not in ('adamw', 'adamw_fp8'):
        raise SystemExit("optimizer must be 'adamw' or 'adamw_fp8'")
    groups = [{'params': decay, 'weight_decay': cfg.get('weight_decay', 0.1)}, {'params': nodecay, 'weight_decay': 0.0}]
    if cfg.get('optimizer', 'adamw') == 'adamw_fp8':                  # EXPERIMENTAL: moments stored in FP8, see fp8_optim.py
        from fp8_optim import Fp8AdamW
        from fp8_master import Fp8MasterAdamW
        opt = (Fp8MasterAdamW if mc.fp8_master_weights else Fp8AdamW)(groups, lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))), seed=int(cfg.get('seed', 1)) + 31 * rank)
        opt.set_rank_local(model.expert_params())
    else:
            opt = torch.optim.AdamW(groups,
                                lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))), fused=device.startswith('cuda') and not shard_dense, foreach=False if shard_dense else None)
    out = cfg['output_dir']
    step0 = 0
    resume_dir, resume_step = find_resume(out, world) if a.resume else (None, 0)
    resuming = resume_dir is not None
    if parent_dir is not None and not resuming:               # mid-training: the pretrained weights, a fresh optimiser and a fresh schedule
        ck0 = torch.load(parent_dir / f'rank{rank}.pt', map_location=device)
        missing = set(model.state_dict()) - set(ck0['model'])
        if missing:
            raise SystemExit(f'the model block does not match the checkpoint it starts from: {len(missing)} weights are missing, e.g. {sorted(missing)[0]}.')
        load_weights(ck0, model)
        del ck0
        if rank == 0:
            print(f'mid-training from {parent_dir} ({int(parent_meta["tokens"]):,} tokens seen): weights loaded, optimiser and schedule start fresh')
    if resuming:
        ck = torch.load(resume_dir / f'rank{rank}.pt', map_location=device)
        load_ckpt(ck, model, opt, device); step0 = ck['step']
        if rank == 0:
            print(f'resumed from step {step0}')
            Path(out).mkdir(parents=True, exist_ok=True)
            with open(Path(out) / 'train_log.jsonl', 'a') as lf:
                lf.write(json.dumps({'event': 'resumed', 'step': step0}) + '\n')           # the scale ladder checks that training continues smoothly after this

    if mc.multimodal:
        train = MMExamples(cfg['data_dir'], 'train', mc, 100 + rank)
        val = MMExamples(cfg['data_dir'], 'val', mc, 7) if (Path(cfg['data_dir']) / 'val.pt').exists() and torch.load(Path(cfg['data_dir']) / 'val.pt', weights_only=False) else None
    else:
        train = Shards(cfg['data_dir'], 'train', seq_len, 100 + dp_index + 1000003 * step0, mix=cfg.get('data_mix'), max_open=int(cfg.get('max_open_shards', 256)))      # ranks of one context-parallel group read the SAME sequence
        val = Shards(cfg['data_dir'], 'val', seq_len, 7, max_open=int(cfg.get('max_open_shards', 256))) if ((Path(cfg['data_dir']) / 'val.bin').exists() or json.load(open(Path(cfg['data_dir']) / 'meta.json')).get('shards', {}).get('val')) else None
    if train.vocab != mc.vocab_size:
        raise SystemExit(f'Data vocab ({train.vocab}) does not match the model vocab ({mc.vocab_size}). Set vocab_size: auto or re-run prepare_tokens.py.')
    amp = torch.autocast(device_type='cuda' if device.startswith('cuda') else 'cpu', dtype=torch.bfloat16, enabled=use_bf16 and device.startswith('cuda'))
    log_every, eval_every, save_every = cfg.get('log_every', 10), cfg.get('eval_every', 0), cfg.get('save_every', 0)
    Path(out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(out) / 'train_log.jsonl', 'a') if rank == 0 else None
    t0, tok_seen = time.time(), 0
    tokens_step = micro_bs * accum * seq_len * (world // cp)
    keep = int(cfg.get('keep_checkpoints', 0))
    stop = {'sig': 0}
    for sg in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sg, lambda n, f: stop.__setitem__('sig', n))        # preemption: finish the step, save, exit; run again with --resume
    skipped, bad_run = 0, 0
    max_bad = int(cfg.get('max_bad_steps', 5))

    def piece(x, y):
        if cp == 1:
            return x, y
        w = x.shape[1] // cp
        return x[:, cp_rank * w:(cp_rank + 1) * w], y[:, cp_rank * w:(cp_rank + 1) * w]

    def stage_meta(step):
        return stages.child_meta(stage, parent_dir, parent_meta, step, cfg['max_steps'], step * tokens_step)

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
        a_sum, a_n, i_sum, i_n = 0.0, 0, 0.0, 0
        for _ in range(accum):
            x, y, media = train.batch(micro_bs, device)
            x, y = piece(x, y)
            with amp:
                _, loss, parts = model(x, y, media)
            (loss / accum).backward()
            for k in acc:
                acc[k] += float(parts[k]) / accum
            if 'audio_ce' in parts:                       # only batches that contain speech to be spoken have a speech loss
                a_sum, a_n = a_sum + float(parts['audio_ce']), a_n + 1
            if 'image_ce' in parts:                       # likewise for drawing: only batches with a picture to draw
                i_sum, i_n = i_sum + float(parts['image_ce']), i_n + 1
            tok_seen += x.numel() * world
        sync_gradients(model, world, dense_sharded=shard_dense)
        gn = clip_global_grad_norm(model, cfg.get('grad_clip', 1.0), world)
        if not math.isfinite(float(gn)):                      # the norm is the same on every rank, so every rank skips together
            skipped += 1; bad_run += 1
            opt.zero_grad(set_to_none=True)
            if rank == 0:
                print(json.dumps({'step': step + 1, 'skipped': 'non-finite gradient', 'skipped_steps': skipped}))
            if bad_run >= max_bad:
                raise SystemExit(f'{bad_run} steps in a row had a non-finite gradient (max_bad_steps={max_bad}). Stopping instead of saving a broken model. '
                                 f'Resume from the last checkpoint with a lower lr.')
        else:
            bad_run = 0
            opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0 or step + 1 == cfg['max_steps']:
            row = {'step': step + 1, 'ce': round(reduce_mean(acc['ce']), 4), **({'audio_ce': speech_loss(a_sum, a_n)} if mc.multimodal else {}), **({'image_ce': speech_loss(i_sum, i_n)} if mc.image_gen else {}), 'aux': round(reduce_mean(acc['aux']), 4), 'z': round(reduce_mean(acc['z']), 4),
                   'lr': round(opt.param_groups[0]['lr'], 7), 'grad_norm': round(float(gn), 3),
                   'busiest_expert_x': round(max(model.load_stats()), 2), 'tokens_per_s': int(tok_seen / max(1e-9, time.time() - t0)), 'skipped_steps': skipped,
                   **({'max_mem_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)} if device.startswith('cuda') else {})}
            if rank == 0:
                print(json.dumps(row)); logf.write(json.dumps(row) + '\n'); logf.flush()
        if val is not None and eval_every and (step + 1) % eval_every == 0:
            model.eval()
            with torch.no_grad():
                ces = []
                for _ in range(cfg.get('eval_batches', 8)):
                    x, y, media = val.batch(micro_bs, device)
                    x, y = piece(x, y)
                    with amp:
                        _, _, parts = model(x, y, media)
                    ces.append(float(parts['ce']))
            v = reduce_mean(sum(ces) / len(ces))
            if rank == 0:
                print(json.dumps({'step': step + 1, 'val_ce': round(v, 4), 'val_ppl': round(math.exp(min(v, 20)), 2)}))
        hit = torch.tensor([float(stop['sig'])], device=device)
        if world > 1:
            dist.all_reduce(hit, op=dist.ReduceOp.MAX)                       # any rank told to stop -> all stop at the same step
        if float(hit) > 0:
            save_ckpt(out, step + 1, model, opt, rank, cfg, mc, stage_meta(step + 1), keep)
            if rank == 0:
                print(f'stopped by signal after step {step + 1}: checkpoint saved. Run the same command with --resume to continue.')
            if world > 1:
                dist.barrier(); dist.destroy_process_group()
            sys.exit(143)
        if save_every and (step + 1) % save_every == 0:
            save_ckpt(out, step + 1, model, opt, rank, cfg, mc, stage_meta(step + 1), keep)
    save_ckpt(out, cfg['max_steps'], model, opt, rank, cfg, mc, stage_meta(cfg['max_steps']), keep)
    if rank == 0:
        print(f'done. checkpoints in {out}/')
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
