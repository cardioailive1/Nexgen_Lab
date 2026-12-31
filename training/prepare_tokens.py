"""Turn text into token shards for from-scratch pretraining (train_moe_scratch.py).

  python prepare_tokens.py --input docs.jsonl --out data/moe_proof --tokenizer byte
  python prepare_tokens.py --input docs.jsonl --out data/moe_proof --tokenizer /path/or/hf-name

Input: .jsonl (one JSON object per line with a "text" field, or "messages" like the Behavior Lab export) or plain .txt.
Output: <out>/train.bin, <out>/val.bin (flat token arrays) and <out>/meta.json (vocab size, dtype, token counts).

Tokenizers:
  byte      no download: 256 byte values + <bos>/<eos>/<pad>. Good for a smoke test, poor for real quality.
  <name>    any Hugging Face tokenizer you have the rights to use (needs `pip install transformers`). Verify the
            licence of the tokenizer before training a model you intend to sell.
Only data you have the right to train on belongs here. The Behavior Lab approved examples are a source; nothing is scraped.
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

BYTE_VOCAB = 259          # 0-255 bytes, 256 <bos>, 257 <eos>, 258 <pad>


def doc_from_line(line):
    """The text of one .jsonl line ("text", or "messages" like the Behavior Lab export), or None."""
    line = line.strip()
    if not line:
        return None
    row = json.loads(line)
    if isinstance(row.get('text'), str):
        return row['text']
    if isinstance(row.get('messages'), list):
        return '\n'.join(str(m.get('content', '')) for m in row['messages'] if isinstance(m.get('content', ''), str))
    return None


def read_docs(path):
    p = Path(path)
    if p.suffix == '.jsonl':
        for line in p.read_text(encoding='utf-8').splitlines():
            d = doc_from_line(line)
            if d is not None:
                yield d
    else:
        for chunk in p.read_text(encoding='utf-8').split('\n\n'):
            if chunk.strip():
                yield chunk.strip()


def make_encoder(name):
    if name == 'byte':
        return BYTE_VOCAB, lambda t: [256] + list(t.encode('utf-8')) + [257]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    return len(tok), lambda t: tok.encode(t, add_special_tokens=False) + [eos]


def tokenizer_meta(name, base_vocab, reserve_chat_tokens):
    """The part of meta.json that later stages (supervised fine-tuning, preference tuning, serving) need to rebuild the same encoder.
    With reserve_chat_tokens the model's vocabulary is the tokenizer's plus the four Axiom chat tokens (axiom_chat.py)."""
    m = {'tokenizer': name, 'base_vocab': int(base_vocab), 'vocab_size': int(base_vocab)}
    if name == 'byte':
        m.update(bos=256, eos=257, pad=258)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        m.update(bos=tok.bos_token_id, eos=tok.eos_token_id, pad=tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    if reserve_chat_tokens:
        from axiom_chat import chat_token_map
        m['chat_tokens'] = chat_token_map(base_vocab)
        m['vocab_size'] = int(base_vocab) + len(m['chat_tokens'])
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tokenizer', default='byte')
    ap.add_argument('--val-fraction', type=float, default=0.02)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--reserve-chat-tokens', action='store_true', help='add the four Axiom chat tokens to the vocabulary. Do this for every Axiom pretraining corpus (see AXIOM_STAGES.md)')
    a = ap.parse_args()

    vocab, enc = make_encoder(a.tokenizer)
    docs = [d for f in a.input for d in read_docs(f)]
    if not docs:
        raise SystemExit('No text found in the input.')
    random.Random(a.seed).shuffle(docs)
    n_val = max(1, int(len(docs) * a.val_fraction)) if len(docs) > 1 else 0
    splits = {'val': docs[:n_val], 'train': docs[n_val:] or docs}
    dtype = np.uint16 if vocab < 65536 else np.uint32
    os.makedirs(a.out, exist_ok=True)
    tm = tokenizer_meta(a.tokenizer, vocab, a.reserve_chat_tokens)
    vocab = tm['vocab_size']
    dtype = np.uint16 if vocab < 65536 else np.uint32
    meta = {**tm, 'dtype': np.dtype(dtype).name, 'tokens': {}}
    for name, items in splits.items():
        ids = np.fromiter((t for d in items for t in enc(d)), dtype=dtype)
        ids.tofile(os.path.join(a.out, f'{name}.bin'))
        meta['tokens'][name] = int(ids.size)
        print(f'{name}: {len(items)} documents, {ids.size:,} tokens')
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=2)
    print(f'vocab {vocab}, wrote {a.out}/')


if __name__ == '__main__':
    main()
