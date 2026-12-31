"""Turn a Behavior Lab training file (train.jsonl, target Axiom) into fine-tuning tokens with the Axiom chat format.

  python prepare_sft.py --input axiom_train.jsonl --pretrain-data data/moe_proof --out data/axiom_sft --max-len 2048

--pretrain-data is the folder prepare_tokens.py wrote for pretraining (its meta.json holds the tokenizer and the reserved chat tokens).
Each row is {"messages": [...], "system": "..."(optional)}. Rows whose first message has role "system" are accepted too.
Output: <out>/train.pt and val.pt (lists of {ids, labels}) and meta.json. labels are -100 everywhere except the assistant's words and <|end|>.
Rows that do not fit --max-len are dropped and counted (never cut in half: a cut answer would teach the model to stop mid-sentence).
"""
import argparse
import json
from pathlib import Path

import torch

from axiom_chat import ChatEncoder


def rows_of(path):
    for i, line in enumerate(open(path, encoding='utf-8')):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            raise SystemExit(f'{path} line {i + 1} is not JSON.')
        msgs = list(d.get('messages') or [])
        system = d.get('system')
        if msgs and msgs[0].get('role') == 'system':
            system, msgs = msgs[0]['content'], msgs[1:]
        yield i, system, msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True)
    ap.add_argument('--pretrain-data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-len', type=int, default=2048)
    ap.add_argument('--val-every', type=int, default=20, help='every Nth row goes to validation')
    a = ap.parse_args()
    enc = ChatEncoder.from_dir(a.pretrain_data)
    train, val, dropped, bad = [], [], 0, 0
    for i, system, msgs in rows_of(a.input):
        try:
            r = enc.encode(msgs, system, a.max_len)
        except ValueError:
            bad += 1
            continue
        if r is None:
            dropped += 1
            continue
        (val if a.val_every and i % a.val_every == a.val_every - 1 else train).append({'ids': r[0], 'labels': r[1]})
    if not train:
        raise SystemExit('no usable rows (every row was too long or did not end with an assistant turn).')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(train, out / 'train.pt')
    torch.save(val, out / 'val.pt')
    trained = sum(sum(1 for t in e['labels'] if t != -100) for e in train)
    meta = {'vocab_size': enc.vocab, 'pretrain_data': str(a.pretrain_data), 'max_len': a.max_len, 'rows': {'train': len(train), 'val': len(val)},
            'dropped_too_long': dropped, 'skipped_malformed': bad, 'trained_tokens': trained, 'chat_tokens': enc.ct}
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
    print(f'{len(train)} train + {len(val)} val rows; {trained:,} tokens carry loss; dropped {dropped} too long, {bad} malformed')


if __name__ == '__main__':
    main()
