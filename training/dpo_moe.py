"""Stage 4 of Axiom training: preference and safety tuning with DPO, on top of a FINISHED supervised fine-tuning checkpoint.

  python prepare_dpo.py --input axiom-preferences-axiom.jsonl --pretrain-data data/moe_proof --out data/axiom_dpo
  python dpo_moe.py --config config_moe_dpo.yaml

DPO pushes the model to give the chosen answer a higher probability than the rejected one, relative to where it started (the reference).
The reference is the starting checkpoint itself: its log-probabilities are computed once, in a first pass over the pairs, so no second copy of the
model is held in memory. Loss: -log sigmoid(beta * ((logp_chosen - ref_chosen) - (logp_rejected - ref_rejected))).
It reports pair accuracy (how often the model now prefers the chosen answer, relative to the reference) on held-out pairs before and after.
This only changes which answers are preferred. Whether the model is actually safer is decided afterwards by the PROOF tab (safety suite, golden set).
The guard in stages.py requires an sft checkpoint that finished. The router aux loss is not used in this stage (the forward pass returns logits only).
STATUS: tested on CPU with a tiny model only.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

import stages
from finetune_common import setup, load_parent, make_optimizer, pad_batch, sequence_logprobs, save_stage, mean_over_ranks
from moe_model import sync_gradients, clip_global_grad_norm
from train_moe_scratch import lr_at


def pair_batch(rows, pad, device):
    """chosen rows first, then rejected rows, in one batch."""
    return pad_batch([(r['chosen_ids'], r['chosen_labels']) for r in rows] + [(r['rejected_ids'], r['rejected_labels']) for r in rows], pad, device)


@torch.no_grad()
def logps(model, rows, pad, device, micro):
    """Per-pair (chosen, rejected) sequence log-probabilities, no gradient. Every rank makes the same number of forward passes."""
    out = []
    for i in range(0, len(rows), micro):
        chunk = rows[i:i + micro]
        x, y = pair_batch(chunk, pad, device)
        lp, _ = sequence_logprobs(model, x, y)
        n = len(chunk)
        out += [(float(lp[k]), float(lp[n + k])) for k in range(n)]
    return out


def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta):
    margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean(), margin.mean().detach()


def accuracy(model, rows, ref, pad, device, micro):
    if not rows:
        return None
    now = logps(model, rows, pad, device, micro)
    hit = sum(1 for (c, r), (rc, rr) in zip(now, ref) if (c - rc) - (r - rr) > 0)
    return hit / len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--max-steps', type=int)
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    for k in ('init_from', 'data_dir', 'output_dir'):
        if k not in cfg:
            raise SystemExit(f'{a.config}: missing "{k}".')
    parent_dir, parent_meta = stages.check_parent('preference', cfg['init_from'])
    dmeta = json.load(open(Path(cfg['data_dir']) / 'meta.json'))
    if int(dmeta['vocab_size']) != int(parent_meta['model']['vocab_size']):
        raise SystemExit(f"The preference data was tokenised for a vocabulary of {dmeta['vocab_size']} but the checkpoint has {parent_meta['model']['vocab_size']}.")
    world, rank, device = setup(a.device)
    model, mc = load_parent(parent_dir, parent_meta, world, rank, device, int(cfg.get('seed', 1)))
    pad = int(json.load(open(Path(dmeta['pretrain_data']) / 'meta.json')).get('pad', 0))
    all_rows = torch.load(Path(cfg['data_dir']) / 'train.pt')
    val_all = torch.load(Path(cfg['data_dir']) / 'val.pt')
    n = len(all_rows) // world
    if n == 0:
        raise SystemExit(f'{len(all_rows)} pairs is fewer than the {world} processes.')
    rows = all_rows[rank::world][:n]                                    # the same count on every rank, so the expert all-to-all stays in step
    nv = len(val_all) // world
    val = val_all[rank::world][:nv] if nv else []
    micro, accum = int(cfg.get('micro_batch_size', 2)), int(cfg.get('grad_accum', 1))
    beta = float(cfg.get('beta', 0.1))

    model.eval()
    ref = logps(model, rows, pad, device, micro)                        # the reference: this checkpoint, before any change
    ref_val = logps(model, val, pad, device, micro) if val else []
    model.train()

    per_step = micro * accum
    cfg['max_steps'] = a.max_steps or int(cfg.get('max_steps') or max(1, n // per_step) * int(cfg.get('epochs', 2)))
    cfg.setdefault('warmup_steps', max(1, cfg['max_steps'] // 10))
    opt = make_optimizer(model, cfg, device)
    out = cfg['output_dir']
    Path(out).mkdir(parents=True, exist_ok=True)
    logf = open(Path(out) / 'train_log.jsonl', 'a') if rank == 0 else None
    g = torch.Generator().manual_seed(int(cfg.get('seed', 1)) * 11 + 1)      # the same order on every rank (rows are already split by rank)
    order, pos = torch.randperm(n, generator=g).tolist(), 0
    if rank == 0:
        print(f"DPO from {parent_dir} (stage {parent_meta['stage']}): {len(all_rows)} pairs, beta {beta}, {cfg['max_steps']} steps; held-out pair accuracy before: "
              f"{'n/a' if not val else '0.0 (by definition, it is the reference)'}")
    tokens = 0
    for step in range(cfg['max_steps']):
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step, cfg)
        ls = ac = mg = 0.0
        for _ in range(accum):
            idx = []
            while len(idx) < micro:
                if pos >= n:
                    order, pos = torch.randperm(n, generator=g).tolist(), 0
                idx.append(order[pos]); pos += 1
            chunk = [rows[i] for i in idx]
            x, y = pair_batch(chunk, pad, device)
            lp, cnt = sequence_logprobs(model, x, y)
            k = len(chunk)
            rc = torch.tensor([ref[i][0] for i in idx], device=device); rr = torch.tensor([ref[i][1] for i in idx], device=device)
            loss, acc, margin = dpo_loss(lp[:k], lp[k:], rc, rr, beta)
            (loss / accum).backward()
            ls += float(loss) / accum; ac += float(acc) / accum; mg += float(margin) / accum
            tokens += int(cnt.sum()) * world
        sync_gradients(model, world)
        gn = clip_global_grad_norm(model, cfg.get('grad_clip', 1.0), world)
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % cfg.get('log_every', 5) == 0 or step + 1 == cfg['max_steps']:
            row = {'step': step + 1, 'dpo_loss': round(mean_over_ranks(ls, world, device), 4), 'pair_acc': round(mean_over_ranks(ac, world, device), 3),
                   'margin': round(mean_over_ranks(mg, world, device), 4), 'lr': round(opt.param_groups[0]['lr'], 8), 'grad_norm': round(float(gn), 3)}
            if rank == 0:
                print(json.dumps(row)); logf.write(json.dumps(row) + '\n'); logf.flush()
        if cfg.get('save_every') and (step + 1) % cfg['save_every'] == 0 and step + 1 < cfg['max_steps']:
            save_stage(out, step + 1, model, opt, rank, cfg, mc, 'preference', parent_dir, parent_meta, cfg['max_steps'], tokens)
    model.eval()
    va = accuracy(model, val, ref_val, pad, device, micro) if val else None
    va = mean_over_ranks(va, world, device) if va is not None else None
    if rank == 0:
        print(json.dumps({'held_out_pair_accuracy': None if va is None else round(va, 3), 'held_out_pairs': nv * world,
                          'note': 'accuracy relative to the starting model; whether the model is safer is judged by the PROOF tab, not by this number'}))
    save_stage(out, cfg['max_steps'], model, opt, rank, cfg, mc, 'preference', parent_dir, parent_meta, cfg['max_steps'], tokens)
    if rank == 0:
        print(f'done. checkpoints in {out}/')
    if world > 1:
        import torch.distributed as dist
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
