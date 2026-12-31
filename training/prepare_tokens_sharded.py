"""Tokenise a LARGE text corpus into many shard files, in parallel, resumable. Same tokenizers as prepare_tokens.py.

  python prepare_tokens_sharded.py --input 'corpus/*.jsonl' 'more/*.jsonl.gz' notes.txt --out data/big --tokenizer byte --workers 8

Input: .jsonl / .jsonl.gz (one JSON per line with "text" or "messages") or .txt (paragraphs separated by blank lines; one task per file).
The work is cut into tasks of --docs-per-task documents. Every finished task leaves a marker, so if the job stops (spot instance, crash, Ctrl-C),
run the same command again and only the unfinished tasks are redone. Nothing is held in memory beyond one task.
Every --val-every-th document (by position, so the split is the same on every run) goes to validation.
Output: <out>/train/*.bin, <out>/val/*.bin (flat token arrays, one document after another) and <out>/meta.json with the shard list and token counts.
train_moe_scratch.py reads such a folder directly (it samples shards in proportion to their size, a different window each step, no copy in memory).
Scale: tokenising is the easy part; ~10 trillion tokens means hundreds of terabytes of cleaned, licensed text and weeks of CPU time, which this script
does not provide. Only text you have the right to train on belongs here.
"""
import argparse
import glob
import gzip
import json
import os
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from prepare_tokens import make_encoder, doc_from_line, tokenizer_meta

_ENC = None


def _init(tokenizer):
    global _ENC
    _ENC = make_encoder(tokenizer)[1]


def _open(path):
    return gzip.open(path, 'rt', encoding='utf-8') if str(path).endswith('.gz') else open(path, encoding='utf-8')


def _docs_of_task(path, start, n):
    if str(path).endswith('.txt'):
        for chunk in Path(path).read_text(encoding='utf-8').split('\n\n'):
            if chunk.strip():
                yield start, chunk.strip(); start += 1
        return
    with _open(path) as f:
        for i, line in enumerate(islice(f, start, start + n), start):
            d = doc_from_line(line)
            if d is not None:
                yield i, d


def _run_task(job):
    out, fi, path, bi, start, n, val_every, dtype = job
    name = f'{fi:05d}-{bi:05d}'
    marker = Path(out) / 'done' / f'{name}.json'
    if marker.exists():
        return json.loads(marker.read_text())
    buf = {'train': [], 'val': []}
    docs = {'train': 0, 'val': 0}
    for i, text in _docs_of_task(path, start, n):
        split = 'val' if val_every and (i % val_every == val_every - 1) else 'train'
        buf[split].append(np.asarray(_ENC(text), dtype=dtype)); docs[split] += 1
    info = {'name': name, 'tokens': {}, 'docs': docs}
    for split, arrs in buf.items():
        if not arrs:
            continue
        arr = np.concatenate(arrs)
        tmp = Path(out) / split / f'{name}.bin.tmp'
        arr.tofile(tmp)
        os.replace(tmp, Path(out) / split / f'{name}.bin')
        info['tokens'][split] = int(arr.size)
    tmpm = marker.with_suffix('.tmp')
    tmpm.write_text(json.dumps(info))
    os.replace(tmpm, marker)                          # the marker is written last: a task counts as done only if everything is on disk
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, nargs='+'); ap.add_argument('--out', required=True); ap.add_argument('--tokenizer', default='byte'); ap.add_argument('--reserve-chat-tokens', action='store_true', help='add the four Axiom chat tokens to the vocabulary (see AXIOM_STAGES.md)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument('--docs-per-task', type=int, default=20000)
    ap.add_argument('--val-every', type=int, default=50)
    a = ap.parse_args()
    files = sorted({f for pat in a.input for f in (glob.glob(pat) or [pat]) if os.path.isfile(f)})
    if not files:
        raise SystemExit('No input files found.')
    vocab, _ = make_encoder(a.tokenizer)
    tm = tokenizer_meta(a.tokenizer, vocab, a.reserve_chat_tokens)
    vocab = tm['vocab_size']
    dtype = np.uint16 if vocab < 65536 else np.uint32
    for d in ('train', 'val', 'done'):
        (Path(a.out) / d).mkdir(parents=True, exist_ok=True)
    jobs = []
    for fi, f in enumerate(files):
        if f.endswith('.txt'):
            jobs.append((a.out, fi, f, 0, 0, 0, a.val_every, dtype)); continue
        with _open(f) as fh:
            n = sum(1 for _ in fh)
        for bi, start in enumerate(range(0, n, a.docs_per_task)):
            jobs.append((a.out, fi, f, bi, start, a.docs_per_task, a.val_every, dtype))
    already = sum(1 for j in jobs if (Path(a.out) / 'done' / f'{j[1]:05d}-{j[3]:05d}.json').exists())
    print(f'{len(files)} files, {len(jobs)} tasks ({already} already done), {a.workers} workers')
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
        infos = list(pool.imap(_run_task, jobs))
    shards = {s: [f'{s}/{i["name"]}.bin' for i in infos if i['tokens'].get(s)] for s in ('train', 'val')}
    tokens = {s: sum(i['tokens'].get(s, 0) for i in infos) for s in ('train', 'val')}
    meta = {**tm, 'dtype': np.dtype(dtype).name, 'tokens': tokens, 'shards': shards}
    json.dump(meta, open(Path(a.out) / 'meta.json', 'w'), indent=1)
    print(f'train {tokens["train"]:,} tokens in {len(shards["train"])} shards; val {tokens["val"]:,} tokens in {len(shards["val"])} shards; vocab {vocab}')


if __name__ == '__main__':
    main()
