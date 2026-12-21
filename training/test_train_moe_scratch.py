"""CPU end-to-end test of prepare_tokens.py + train_moe_scratch.py: one process, then two processes (expert parallel), then resume.
Run: python3 test_train_moe_scratch.py"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).parent
PY = sys.executable


def run(args, **kw):
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True, timeout=240, **kw)
    return r.returncode, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        text = ('the cat sat on the mat. ' * 40 + '\n') * 30
        src = tmp / 'docs.jsonl'
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n', encoding='utf-8')
        data = tmp / 'data'
        code, out = run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(data), '--tokenizer', 'byte'])
        assert code == 0, out
        meta = json.load(open(data / 'meta.json'))
        assert meta['vocab_size'] == 259 and meta['tokens']['train'] > 1000, meta
        print('ok prepare_tokens:', meta['tokens'])

        cfg = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'out1'),
               'model': {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32},
               'seq_len': 32, 'micro_batch_size': 4, 'grad_accum': 1, 'max_steps': 60, 'lr': 0.003, 'warmup_steps': 5, 'log_every': 20,
               'eval_every': 30, 'eval_batches': 2, 'save_every': 30, 'bf16': False, 'seed': 3}
        cpath = tmp / 'c.yaml'
        cpath.write_text(yaml.safe_dump(cfg))

        code, out = run([PY, 'train_moe_scratch.py', '--config', str(cpath)])
        assert code == 0, out
        rows = [json.loads(l) for l in (tmp / 'out1' / 'train_log.jsonl').read_text().splitlines()]
        assert rows[-1]['ce'] < rows[0]['ce'] * 0.7, rows
        assert (tmp / 'out1' / 'latest').read_text() == '60' and (tmp / 'out1' / 'step_60' / 'rank0.pt').exists()
        assert 'val_ce' in out
        print('ok 1 process: ce %.3f -> %.3f, checkpoint written, validation printed' % (rows[0]['ce'], rows[-1]['ce']))

        cfg2 = dict(cfg, output_dir=str(tmp / 'out2'), max_steps=40)
        (tmp / 'c2.yaml').write_text(yaml.safe_dump(cfg2))
        env = dict(os.environ, OMP_NUM_THREADS='1')
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29571', 'train_moe_scratch.py', '--config', str(tmp / 'c2.yaml')], env=env)
        assert code == 0, out[-3000:]
        rows2 = [json.loads(l) for l in (tmp / 'out2' / 'train_log.jsonl').read_text().splitlines()]
        assert rows2[-1]['ce'] < rows2[0]['ce'] * 0.8, rows2
        assert (tmp / 'out2' / 'step_40' / 'rank0.pt').exists() and (tmp / 'out2' / 'step_40' / 'rank1.pt').exists()
        print('ok 2 processes (expert parallel): ce %.3f -> %.3f, one checkpoint file per rank' % (rows2[0]['ce'], rows2[-1]['ce']))

        cfg3 = dict(cfg2, max_steps=50)
        (tmp / 'c3.yaml').write_text(yaml.safe_dump(cfg3))
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29572', 'train_moe_scratch.py', '--config', str(tmp / 'c3.yaml'), '--resume'], env=env)
        assert code == 0 and 'resumed from step 40' in out, out[-2000:]
        print('ok resume from step 40 to 50')

        code, out = run([PY, 'train_moe_scratch.py', '--config', 'config_moe_target.yaml'])
        assert code != 0 and 'spec_only' in out
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(cpath), '--max-steps', '1', '--dry-run'])
        assert code == 0 and 'parameters' in out
        bad = dict(cfg, model=dict(cfg['model'], n_experts=7))
        (tmp / 'bad.yaml').write_text(yaml.safe_dump(bad))
        print('ok spec-only config refuses to start; dry run works')
    print('train_moe_scratch tests passed')


if __name__ == '__main__':
    main()
