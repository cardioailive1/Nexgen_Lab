"""Turn approved preference pairs from the Behavior Lab (Preference tab -> "Download approved pairs (Axiom)") into tokens for dpo_moe.py.

  python prepare_dpo.py --input axiom-preferences-axiom.jsonl --pretrain-data data/moe_proof --out data/axiom_dpo --max-len 2048

Each line: {"system": "...", "messages": [... ending with a user turn], "chosen": "...", "rejected": "..."}.
Output: <out>/train.pt, val.pt: lists of {chosen_ids, chosen_labels, rejected_ids, rejected_labels} (loss mask: only the answer and <|end|>), meta.json.
Pairs that do not fit --max-len are dropped, not cut.
"""
import argparse
import json
from pathlib import Path

import torch

from axiom_chat import ChatEncoder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--pretrain-data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-len', type=int, default=2048)
    ap.add_argument('--val-every', type=int, default=10)
    a = ap.parse_args()
    enc = ChatEncoder.from_dir(a.pretrain_data)
    train, val, dropped, bad = [], [], 0, 0
    for i, line in enumerate(open(a.input, encoding='utf-8')):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            c = enc.encode_response(d['messages'], d['chosen'], d.get('system'), a.max_len)
            r = enc.encode_response(d['messages'], d['rejected'], d.get('system'), a.max_len)
        except (ValueError, KeyError):
            bad += 1
            continue
        if c is None or r is None:
            dropped += 1
            continue
        (val if a.val_every and i % a.val_every == a.val_every - 1 else train).append({'chosen_ids': c[0], 'chosen_labels': c[1], 'rejected_ids': r[0], 'rejected_labels': r[1]})
    if not train:
        raise SystemExit('no usable pairs.')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(train, out / 'train.pt')
    torch.save(val, out / 'val.pt')
    json.dump({'vocab_size': enc.vocab, 'pretrain_data': str(a.pretrain_data), 'pairs': {'train': len(train), 'val': len(val)}, 'dropped_too_long': dropped, 'skipped_malformed': bad},
              open(out / 'meta.json', 'w'), indent=1)
    print(f'{len(train)} train + {len(val)} val pairs; dropped {dropped} too long, {bad} malformed')


if __name__ == '__main__':
    main()
