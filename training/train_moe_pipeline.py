"""Pretrain (or mid-train) the Axiom MoE with PIPELINE parallelism: the layers are cut into `pp_size` stages (pipeline_moe.py).

  torchrun --nproc_per_node 4 train_moe_pipeline.py --config config.yaml        # config adds:  pp_size: 2   (world 4 = 2 stages x 2 expert-parallel ranks)
  bash launch_moe.sh ...  uses train_moe_scratch.py; use this script when the model does not fit with expert parallelism alone.

Config: the same keys as train_moe_scratch.py, plus  pp_size (stages; must divide the number of processes),  pp_layers (optional list: layers per stage),
micro_batch_size and grad_accum (= microbatches per step; use grad_accum >= 4 x pp_size so the pipeline bubble stays small).
Experts are split across the processes of ONE stage (world / pp_size), so n_experts must divide by that. Text-only, untied embeddings.
Not supported here: context parallelism, FSDP-sharded dense weights, multimodal data. Checkpoints can only be resumed with the same pp_size and process count.
The fault tolerance of train_moe_scratch.py applies: atomic checkpoints with COMPLETE, --resume, SIGTERM saves and exits 143, non-finite steps skipped.
STATUS: tested on CPU (2, 3 stages and 2 x 2 processes). Never run on GPUs.
"""
import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

import stages
from moe_model import MoEConfig, count_params
from pipeline_moe import Pipeline, bubble_fraction, split_layers
from train_moe_scratch import Shards, find_resume, load_ckpt, load_config, lr_at, save_ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--allow-spec-only', action='store_true')
    ap.add_argument('--min-base-tokens', type=int, default=stages.DEFAULT_MIN_BASE_TOKENS)
    ap.add_argument('--allow-weak-base', action='store_true')
    ap.add_argument('--device', default=None)
    ap.add_argument('--plan-gpus', type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.max_steps:
        cfg['max_steps'] = a.max_steps
    world = int(os.environ.get('WORLD_SIZE', 1))
    if a.dry_run and a.plan_gpus:
        world = a.plan_gpus
    rank, local = int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
    pp = int(cfg.get('pp_size', 1))
    if pp < 2:
        raise SystemExit('pp_size must be 2 or more here; for a single stage use train_moe_scratch.py.')
    if world % pp:
        raise SystemExit(f'pp_size ({pp}) must divide the number of processes ({world}).')
    ep = world // pp
    mcd = dict(cfg['model'])
    seq_len = int(cfg.get('seq_len', mcd.get('max_seq_len', 2048)))
    mcd['max_seq_len'] = max(seq_len, int(mcd.get('max_seq_len', seq_len)))
    if str(mcd.get('vocab_size', 'auto')) in ('auto', '0'):
        mp_ = Path(cfg['data_dir']) / 'meta.json'
        if mp_.exists():
            mcd['vocab_size'] = json.load(open(mp_))['vocab_size']
        elif a.dry_run:
            mcd['vocab_size'] = 32000
        else:
            raise SystemExit(f'vocab_size is auto but {mp_} does not exist.')
    mc = MoEConfig.from_dict(mcd)
    if mc.multimodal or mc.tie_embeddings:
        raise SystemExit('pipeline parallelism needs a text-only model with tie_embeddings: false.')
    if int(cfg.get('cp_size', 1)) > 1 or cfg.get('shard_dense'):
        raise SystemExit('cp_size and shard_dense are not supported with pipeline parallelism yet.')
    if mc.n_experts % ep:
        raise SystemExit(f'n_experts ({mc.n_experts}) must divide by processes / pp_size = {ep}.')
    ranges = split_layers(mc.n_layers, pp, cfg.get('pp_layers'))
    micro_bs, accum = int(cfg.get('micro_batch_size', 1)), int(cfg.get('grad_accum', 1))
    tokens_step = micro_bs * accum * seq_len * ep
    c = count_params(mc)
    if rank == 0:
        print(f"model: {c['total'] / 1e9:.3f}B parameters, {c['active'] / 1e9:.3f}B active; {pp} stages x {ep} expert-parallel ranks; layers per stage: {[h - l for l, h in ranges]}")
        print(f"microbatches per step {accum}; pipeline bubble {bubble_fraction(pp, accum) * 100:.1f}% of the time" + ('  (use grad_accum >= 4 x pp_size)' if accum < 4 * pp else ''))
        print(f"tokens per step: {tokens_step:,}; planned steps {cfg['max_steps']} -> {tokens_step * cfg['max_steps'] / 1e9:.3f}B tokens")
    if str(cfg.get('status', 'runnable')) == 'spec_only' and not a.allow_spec_only:
        raise SystemExit('This config is a design spec (status: spec_only). It has never been run and needs a large cluster. Pass --allow-spec-only if you really have the hardware.')
    if a.dry_run:
        return
    stage_name = str(cfg.get('stage', 'pretrain'))
    if stage_name not in ('pretrain', 'midtrain'):
        raise SystemExit('this script runs the pretrain and midtrain stages')
    if cfg.get('init_from'):
        raise SystemExit('init_from (mid-training) is not supported with pipeline parallelism yet: the pretrained checkpoint is per-rank and shaped for another layout.')
    parent_dir = parent_meta = None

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
    torch.manual_seed(int(cfg.get('seed', 1)) + 17 * (rank // ep))
    pipe = Pipeline(mc, pp, world, rank, cfg.get('pp_layers'), device)
    model = pipe.model
    g = torch.Generator().manual_seed(int(cfg.get('seed', 1)) * 1000 + rank)
    for p in model.expert_params():
        p.data.normal_(0.0, mc.init_std, generator=g)
    if mc.fp8_master_weights:                                        # EXPERIMENTAL: FP8 trainable master weights, see fp8_master.py
        if cfg.get('optimizer', 'adamw') != 'adamw_fp8':
            raise SystemExit('fp8_master_weights needs optimizer: adamw_fp8 (it steps the FP8 weights with stochastic rounding).')
        if mc.expert_impl != 'loop':
            raise SystemExit('fp8_master_weights works with expert_impl: loop only.')
        pass
        from fp8_master import convert_to_master
        convert_to_master(model)
    decay = [p for p in model.parameters() if p.dim() >= 2 and p.requires_grad]
    nodecay = [p for p in model.parameters() if p.dim() < 2 and p.requires_grad]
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
                                lr=cfg['lr'], betas=tuple(cfg.get('betas', (0.9, 0.95))), fused=device.startswith('cuda'))
    out = cfg['output_dir']
    step0 = 0
    rdir, _ = find_resume(out, world) if a.resume else (None, 0)
    if rdir is not None:
        m = json.load(open(rdir / 'meta.json'))
        if m.get('pp_size') != pp or m.get('stage_layers') != [list(r) for r in ranges]:
            raise SystemExit(f"the checkpoint was written with pp_size {m.get('pp_size')} / layers {m.get('stage_layers')}; this run is {pp} / {[list(r) for r in ranges]}.")
        ck = torch.load(rdir / f'rank{rank}.pt', map_location=device)
        load_ckpt(ck, model, opt, device); step0 = ck['step']
        if rank == 0:
            print(f'resumed from step {step0}')
            Path(out).mkdir(parents=True, exist_ok=True)
            with open(Path(out) / 'train_log.jsonl', 'a') as lf:
                lf.write(json.dumps({'event': 'resumed', 'step': step0}) + '\n')
    # the first and last stage of one column read the SAME batches (same seed), so no targets travel through the pipeline
    needs_data = pipe.first or pipe.last
    col = rank % ep
    train = Shards(cfg['data_dir'], 'train', seq_len, 100 + col + 1000003 * step0, mix=cfg.get('data_mix'), max_open=int(cfg.get('max_open_shards', 256))) if needs_data else None
    val = None
    if needs_data and cfg.get('eval_every'):
        try:
            val = Shards(cfg['data_dir'], 'val', seq_len, 7)
        except SystemExit:
            val = None
    have_val = torch.tensor([1.0 if (val is not None or not needs_data) else 0.0], device=device)
    if world > 1:
        dist.all_reduce(have_val, op=dist.ReduceOp.MIN)                       # every rank must agree, or the pipeline would hang in evaluation
    eval_ok = bool(float(have_val))
    if rank == 0 and cfg.get('eval_every') and not eval_ok:
        print('note: no usable validation shard, skipping evaluation')
    from contextlib import nullcontext
    amp = torch.autocast(device_type='cuda', dtype=torch.bfloat16) if (bool(cfg.get('bf16', True)) and device.startswith('cuda')) else nullcontext()
    Path(out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(out) / 'train_log.jsonl', 'a') if rank == 0 else None
    stop = {'sig': 0}
    for sg in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sg, lambda n, f: stop.__setitem__('sig', n))
    keep, skipped, bad_run, max_bad = int(cfg.get('keep_checkpoints', 0)), 0, 0, int(cfg.get('max_bad_steps', 5))
    log_every, eval_every, save_every = cfg.get('log_every', 10), cfg.get('eval_every', 0), cfg.get('save_every', 0)
    shape = (micro_bs, seq_len)
    t0, tok = time.time(), 0

    def stage_meta(step):
        m = stages.child_meta(stage_name, parent_dir, parent_meta, step, cfg['max_steps'], step * tokens_step)
        m.update({'pp_size': pp, 'stage_layers': [list(r) for r in ranges]})
        return m

    for step in range(step0, cfg['max_steps']):
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step, cfg)
        batches = []
        for _ in range(accum):
            if needs_data:
                x, y, _m = train.batch(micro_bs, device)
                batches.append((x if pipe.first else None, y if pipe.last else None))
            else:
                batches.append((None, None))
        ce = pipe.run_step(batches, shape, amp)
        pipe.sync()
        gn = pipe.grad_norm_clip(cfg.get('grad_clip', 1.0))
        if not math.isfinite(float(gn)):
            skipped += 1; bad_run += 1
            opt.zero_grad(set_to_none=True)
            if rank == 0:
                print(json.dumps({'step': step + 1, 'skipped': 'non-finite gradient', 'skipped_steps': skipped}))
            if bad_run >= max_bad:
                raise SystemExit(f'{bad_run} steps in a row had a non-finite gradient (max_bad_steps={max_bad}). Stopping instead of saving a broken model.')
        else:
            bad_run = 0
            opt.step(); opt.zero_grad(set_to_none=True)
        tok += tokens_step
        if (step + 1) % log_every == 0 or step + 1 == cfg['max_steps']:
            v = torch.tensor([ce if ce is not None else 0.0], device=device)
            if world > 1:
                dist.all_reduce(v)
            row = {'step': step + 1, 'ce': round(float(v) / ep, 4), 'lr': round(opt.param_groups[0]['lr'], 7), 'grad_norm': round(float(gn), 3),
                   'busiest_expert_x': round(max(model.load_stats()), 2), 'tokens_per_s': int(tok / max(1e-9, time.time() - t0)), 'skipped_steps': skipped,
                   'pp_size': pp, **({'max_mem_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)} if device.startswith('cuda') else {})}
            if rank == 0:
                print(json.dumps(row)); logf.write(json.dumps(row) + '\n'); logf.flush()
        if eval_every and eval_ok and (step + 1) % eval_every == 0:
            vb = []
            for _ in range(int(cfg.get('eval_batches', 4))):
                if needs_data and val is not None:
                    x, y, _m = val.batch(micro_bs, device)
                    vb.append((x if pipe.first else None, y if pipe.last else None))
                else:
                    vb.append((None, None))
            vce = pipe.eval_batches(vb, shape)
            if rank == 0:
                print(json.dumps({'step': step + 1, 'val_ce': round(vce, 4), 'val_ppl': round(math.exp(min(vce, 20)), 2)}))
        hit = torch.tensor([float(stop['sig'])], device=device)
        if world > 1:
            dist.all_reduce(hit, op=dist.ReduceOp.MAX)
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
