"""CPU end-to-end test of train_moe_pipeline.py: 2 stages (2 processes) and 2 stages x 2 expert-parallel ranks (4 processes), checkpoint, SIGTERM, resume, refusals.
Run: python3 test_train_pipeline.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).parent
PY = sys.executable
MODEL = {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 4, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32}


def launch(cfg, n, port, extra=()):
    env = dict(os.environ, OMP_NUM_THREADS='1')
    return subprocess.Popen([PY, '-m', 'torch.distributed.run', '--nproc_per_node', str(n), '--master_port', str(port), 'train_moe_pipeline.py', '--config', str(cfg), *extra],
                            cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src = tmp / 'docs.jsonl'
        text = ('the cat sat on the mat. ' * 40 + '\n') * 30
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n')
        assert subprocess.run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(tmp / 'data'), '--tokenizer', 'byte'], cwd=HERE, capture_output=True).returncode == 0

        def cfg_of(name, **kw):
            c = {'status': 'runnable', 'data_dir': str(tmp / 'data'), 'output_dir': str(tmp / name), 'model': dict(MODEL), 'seq_len': 32, 'micro_batch_size': 2, 'grad_accum': 4, 'pp_size': 2,
                 'max_steps': 40, 'lr': 0.003, 'warmup_steps': 4, 'log_every': 10, 'save_every': 20, 'eval_every': 20, 'eval_batches': 2, 'bf16': False, 'seed': 3}
            c.update(kw)
            p = tmp / f'{name}.yaml'; p.write_text(yaml.safe_dump(c)); return p

        for name, n, port in (('p2', 2, 29611), ('p22', 4, 29612)):
            pr = launch(cfg_of(name), n, port)
            out = pr.communicate(timeout=400)[0]
            assert pr.returncode == 0, out[-2500:]
            rows = [json.loads(l) for l in (tmp / name / 'train_log.jsonl').read_text().splitlines()]
            assert rows[-1]['ce'] < rows[0]['ce'] * 0.7, rows
            assert 'val_ce' in out and 'pipeline bubble' in out, out[-800:]
            m = json.load(open(tmp / name / 'step_40' / 'meta.json'))
            assert (tmp / name / 'step_40' / 'COMPLETE').exists() and m['pp_size'] == 2 and m['world_size'] == n and m['stage_layers'] == [[0, 2], [2, 4]] and m['completed'], m
            print(f'ok {n} processes ({2} stages x {n // 2} expert-parallel): ce {rows[0]["ce"]} -> {rows[-1]["ce"]}, per-rank checkpoints with pipeline layout')

        # resume continues; a different layout is refused
        pr = launch(cfg_of('p2', max_steps=60), 2, 29613, ['--resume'])
        out = pr.communicate(timeout=400)[0]
        assert pr.returncode == 0 and 'resumed from step 40' in out and (tmp / 'p2' / 'step_60' / 'COMPLETE').exists(), out[-1500:]
        pr = launch(cfg_of('p2', max_steps=80, pp_layers=[1, 3]), 2, 29614, ['--resume'])
        out = pr.communicate(timeout=300)[0]
        assert pr.returncode != 0 and 'checkpoint was written with pp_size' in out, out[-800:]
        print('ok resume from the pipeline checkpoint; a different layer split is refused')

        # SIGTERM on a pipeline run saves on every rank and exits 143
        c = cfg_of('ps', max_steps=400, save_every=0, log_every=5, eval_every=0)
        pr = launch(c, 2, 29615)
        log = tmp / 'ps' / 'train_log.jsonl'
        for _ in range(900):
            if log.exists() and log.read_text().count('\n') >= 2:
                break
            time.sleep(0.1)
        subprocess.run(['pkill', '-TERM', '-f', f'train_moe_pipeline.py --config {c}'])
        out = pr.communicate(timeout=200)[0]
        saved = int((tmp / 'ps' / 'latest').read_text())
        assert 0 < saved < 400 and (tmp / 'ps' / f'step_{saved}' / 'COMPLETE').exists() and 'checkpoint saved' in out, out[-800:]
        print('ok SIGTERM: every stage saved at step', saved)

        # refusals
        for kw, msg in ((dict(pp_size=3), 'must divide the number of processes'), (dict(cp_size=2), 'not supported with pipeline'), (dict(model=dict(MODEL, multimodal=True)), 'text-only')):
            pr = launch(cfg_of('bad', **kw), 2, 29616)
            out = pr.communicate(timeout=120)[0]
            assert pr.returncode != 0 and msg in out, (kw, out[-500:])
        print('ok unsupported combinations are refused with a clear message')
    print('ALL PASS')


if __name__ == '__main__':
    main()
