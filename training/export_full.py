"""Merge the per-rank checkpoint files of a training run into ONE model file that a single process (or GPU) can load for speaking/testing.

  python export_full.py --run checkpoints/moe-proof-mm [--step 200] [--out model_full.pt]

Experts (split across ranks) are joined; with shard_dense: true the FSDP pieces of the other weights are joined too.
The whole model is loaded into memory: fine for the proof size, not for the 700B design.
"""
import argparse
import json
from pathlib import Path

import torch


def merge(run, step=None):
    run = Path(run)
    step = int(step if step is not None else (run / 'latest').read_text())
    d = run / f'step_{step}'
    meta = json.load(open(d / 'meta.json'))
    files = sorted(d.glob('rank*.pt'), key=lambda p: int(p.stem[4:]))
    states = [torch.load(f, map_location='cpu', weights_only=False)['model'] for f in files]
    sharded = bool(meta['train'].get('shard_dense', False)) and len(states) > 1
    full = {}
    for k, v in states[0].items():
        if '.experts.' in k or (sharded and not k.endswith('_cb_offsets') and v.dim() >= 1):
            full[k] = torch.cat([s[k] for s in states], 0)
        else:
            full[k] = v
    return meta, full, step


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True); ap.add_argument('--step'); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    meta, full, step = merge(a.run, a.step)
    out = a.out or str(Path(a.run) / f'model_full_step{step}.pt')
    torch.save({'model_config': meta['model'], 'state': full, 'step': step, 'data_dir': meta['train'].get('data_dir')}, out)
    print(f'wrote {out} (step {step}, {sum(v.numel() for v in full.values()) / 1e9:.3f}B values)')


if __name__ == '__main__':
    main()
