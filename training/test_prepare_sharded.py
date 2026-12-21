"""Sharded tokeniser: same tokens as the single-file tool, resumable, and the trainer reads the shard folder. Run: python3 test_prepare_sharded.py"""
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

PY = sys.executable


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        docs = [f'document number {i}: ' + 'the quick brown fox jumps over the lazy dog. ' * (3 + i % 5) for i in range(240)]
        (tmp / 'a.jsonl').write_text('\n'.join(json.dumps({'text': d}) for d in docs[:100]))
        with gzip.open(tmp / 'b.jsonl.gz', 'wt') as f:
            f.write('\n'.join(json.dumps({'messages': [{'role': 'user', 'content': d}]}) for d in docs[100:230]))
        (tmp / 'c.txt').write_text('\n\n'.join(docs[230:]))
        out = tmp / 'big'
        cmd = [PY, 'prepare_tokens_sharded.py', '--input', str(tmp / '*.jsonl'), str(tmp / '*.jsonl.gz'), str(tmp / 'c.txt'), '--out', str(out), '--tokenizer', 'byte', '--workers', '2', '--docs-per-task', '40', '--val-every', '10']
        code, o = run(cmd)
        assert code == 0, o
        meta = json.load(open(out / 'meta.json'))
        expect = sum(len(d.strip().encode() if i >= 230 else d.encode()) + 2 for i, d in enumerate(docs))               # byte tokenizer: bytes + <bos> + <eos>
        assert meta['tokens']['train'] + meta['tokens']['val'] == expect, (meta['tokens'], expect)
        assert len(meta['shards']['train']) >= 6 and meta['tokens']['val'] > 0
        print('ok sharded tokenizer: %d train shards, every one of the %d documents tokenised exactly once (%s tokens)' % (len(meta['shards']['train']), len(docs), f'{expect:,}'))
        # resume: delete one finished task completely, run again, only that task is redone
        victim = sorted((out / 'done').glob('*.json'))[1]
        victim.unlink(); (out / 'train' / (victim.stem + '.bin')).unlink()
        before = {p.name: p.stat().st_mtime_ns for p in (out / 'train').glob('*.bin')}
        code, o = run(cmd)
        assert code == 0 and '1 tasks' not in o, o
        after = {p.name: p.stat().st_mtime_ns for p in (out / 'train').glob('*.bin')}
        redone = [n for n in after if n not in before or after[n] != before[n]]
        assert redone == [victim.stem + '.bin'], redone
        assert json.load(open(out / 'meta.json'))['tokens'] == meta['tokens']
        print('ok resume: a rerun redid only the one unfinished task and the totals are unchanged')
        cfg = {'status': 'runnable', 'data_dir': str(out), 'output_dir': str(tmp / 'o'),
               'model': {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 64},
               'seq_len': 64, 'micro_batch_size': 8, 'grad_accum': 1, 'max_steps': 60, 'lr': 0.004, 'warmup_steps': 3, 'log_every': 20, 'eval_every': 30, 'eval_batches': 2, 'save_every': 0, 'bf16': False}
        (tmp / 'c.yaml').write_text(yaml.safe_dump(cfg))
        code, o = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml')])
        assert code == 0, o[-2000:]
        rows = [json.loads(l) for l in (tmp / 'o' / 'train_log.jsonl').read_text().splitlines()]
        assert rows[-1]['ce'] < rows[0]['ce'] * 0.7 and 'val_ce' in o, rows
        print('ok trainer reads the shard folder (with validation): ce %.2f -> %.2f' % (rows[0]['ce'], rows[-1]['ce']))
    print('sharded pipeline tests passed')


if __name__ == '__main__':
    main()
