"""Stage 3 of Axiom training: supervised fine-tuning on Behavior Lab data, from a FINISHED pretrained (or mid-trained) checkpoint.

  python prepare_sft.py --input axiom_train.jsonl --pretrain-data data/moe_proof --out data/axiom_sft
  python sft_moe.py --config config_moe_sft.yaml            (several GPUs: the same launcher as pretraining, with the same number of processes)

The model block is read from the checkpoint it starts from. The loss is on the assistant's words and <|end|> only (prepare_sft.py wrote -100
everywhere else). The guard in stages.py refuses a base that did not finish, or that saw too few tokens (--min-base-tokens, default 1B;
--allow-weak-base for a pipeline test). The output checkpoint is stamped stage: sft with its parent, so preference tuning can require it.
STATUS: tested on CPU with a tiny model only.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml

import stages
from finetune_common import setup, load_parent, make_optimizer, pad_batch, save_stage, mean_over_ranks
from moe_model import sync_gradients, clip_global_grad_norm
from train_moe_scratch import lr_at


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--min-base-tokens', type=int, default=stages.DEFAULT_MIN_BASE_TOKENS)
    ap.add_argument('--allow-weak-base', action='store_true')
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    for k in ('init_from', 'data_dir', 'output_dir'):
        if k not in cfg:
            raise SystemExit(f'{a.config}: missing "{k}".')
    parent_dir, parent_meta = stages.check_parent('sft', cfg['init_from'], a.min_base_tokens, a.allow_weak_base)   # before anything is loaded

    sft_meta = json.load(open(Path(cfg['data_dir']) / 'meta.json'))
    if int(sft_meta['vocab_size']) != int(parent_meta['model']['vocab_size']):
        raise SystemExit(f"The fine-tuning data was tokenised for a vocabulary of {sft_meta['vocab_size']} but the checkpoint has {parent_meta['model']['vocab_size']}. "
                         f"Run prepare_sft.py with --pretrain-data pointing at the corpus the checkpoint was pretrained on.")
    world, rank, device = setup(a.device)
    model, mc = load_parent(parent_dir, parent_meta, world, rank, device, int(cfg.get('seed', 1)))
    rows = torch.load(Path(cfg['data_dir']) / 'train.pt')
    val = torch.load(Path(cfg['data_dir']) / 'val.pt')
    pad = int(json.load(open(Path(sft_meta['pretrain_data']) / 'meta.json')).get('pad', 0)) if (Path(sft_meta['pretrain_data']) / 'meta.json').exists() else 0
    micro, accum = int(cfg.get('micro_batch_size', 4)), int(cfg.get('grad_accum', 1))
    per_step = micro * accum * world
    steps_per_epoch = max(1, len(rows) // per_step)
    cfg['max_steps'] = a.max_steps or int(cfg.get('max_steps') or steps_per_epoch * int(cfg.get('epochs', 2)))
    cfg.setdefault('warmup_steps', max(1, cfg['max_steps'] // 20))
    opt = make_optimizer(model, cfg, device)
    out = cfg['output_dir']
    Path(out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(out) / 'train_log.jsonl', 'a') if rank == 0 else None
    g = torch.Generator().manual_seed(int(cfg.get('seed', 1)) * 7 + rank)
    order, pos = torch.randperm(len(rows), generator=g).tolist(), 0

    def next_rows(n):
        nonlocal order, pos
        got = []
        while len(got) < n:
            if pos >= len(order):
                order, pos = torch.randperm(len(rows), generator=g).tolist(), 0
            got.append(rows[order[pos]]); pos += 1
        return [(r['ids'], r['labels']) for r in got]

    if rank == 0:
        print(f"SFT from {parent_dir} (stage {parent_meta['stage']}, {int(parent_meta['tokens']):,} tokens seen): {len(rows)} rows, {cfg['max_steps']} steps "
              f"({per_step} rows per step, about {cfg['max_steps'] * per_step / len(rows):.1f} epochs)")
    tokens = 0
    t0 = time.time()
    for step in range(cfg['max_steps']):
        model.train()
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step, cfg)
        ce_sum = 0.0
        for _ in range(accum):
            x, y = pad_batch(next_rows(micro), pad, device)
            _, loss, parts = model(x, y)
            (loss / accum).backward()
            ce_sum += float(parts['ce']) / accum
            tokens += int((y != -100).sum()) * world
        sync_gradients(model, world)
        gn = clip_global_grad_norm(model, cfg.get('grad_clip', 1.0), world)
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % cfg.get('log_every', 10) == 0 or step + 1 == cfg['max_steps']:
            row = {'step': step + 1, 'ce': round(mean_over_ranks(ce_sum, world, device), 4), 'lr': round(opt.param_groups[0]['lr'], 7), 'grad_norm': round(float(gn), 3),
                   'assistant_tokens_seen': tokens}
            if rank == 0:
                print(json.dumps(row)); logf.write(json.dumps(row) + '\n'); logf.flush()
        if val and cfg.get('eval_every') and (step + 1) % cfg['eval_every'] == 0:
            model.eval()
            with torch.no_grad():
                ces = []
                for i in range(0, min(len(val), micro * cfg.get('eval_batches', 4)), micro):
                    x, y = pad_batch([(r['ids'], r['labels']) for r in val[i:i + micro]], pad, device)
                    ces.append(float(model(x, y)[2]['ce']))
            v = mean_over_ranks(sum(ces) / len(ces), world, device)
            if rank == 0:
                print(json.dumps({'step': step + 1, 'val_ce': round(v, 4), 'val_ppl': round(math.exp(min(v, 20)), 2)}))
        if cfg.get('save_every') and (step + 1) % cfg['save_every'] == 0 and step + 1 < cfg['max_steps']:
            save_stage(out, step + 1, model, opt, rank, cfg, mc, 'sft', parent_dir, parent_meta, cfg['max_steps'], tokens)
    save_stage(out, cfg['max_steps'], model, opt, rank, cfg, mc, 'sft', parent_dir, parent_meta, cfg['max_steps'], tokens)
    if rank == 0:
        print(f'done. checkpoints in {out}/')
    if world > 1:
        import torch.distributed as dist
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
