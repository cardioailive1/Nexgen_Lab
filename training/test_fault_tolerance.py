"""CPU tests for what a long cluster run needs: atomic checkpoints, resume from the newest COMPLETE one, retention, stopping cleanly on SIGTERM,
skipping non-finite steps, context parallelism in the training loop, and the shard sampler (mixture weights, few open files, resume reseeding).
Run: python3 test_fault_tolerance.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
PY = sys.executable
MODEL = {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32}


def run(args, env=None, timeout=300):
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout + r.stderr


def mkdata(tmp):
    src = tmp / 'docs.jsonl'
    text = ('the cat sat on the mat. ' * 40 + '\n') * 30
    src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n')
    d = tmp / 'data'
    assert run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(d), '--tokenizer', 'byte'])[0] == 0
    return d


def cfg_of(tmp, data, name, **kw):
    c = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / name), 'model': dict(MODEL), 'seq_len': 32, 'micro_batch_size': 4, 'grad_accum': 1,
         'max_steps': 40, 'lr': 0.003, 'warmup_steps': 5, 'log_every': 10, 'save_every': 10, 'bf16': False, 'seed': 3}
    c.update(kw)
    p = tmp / f'{name}.yaml'
    p.write_text(yaml.safe_dump(c))
    return p


def test_shards(tmp):
    from train_moe_scratch import Shards
    d = tmp / 'sh'
    (d / 'train').mkdir(parents=True)
    names = []
    for i, tag in enumerate(['code', 'web', 'web', 'web']):
        a = np.full(5000, i + 1, dtype=np.uint16)
        f = f'train/{tag}_{i}.bin'
        a.tofile(d / f); names.append(f)
    json.dump({'vocab_size': 10, 'dtype': 'uint16', 'shards': {'train': names, 'val': names}, 'tokens': {'train': 20000}}, open(d / 'meta.json', 'w'))
    s = Shards(d, 'train', 16, 1, mix={'code': 0.0})
    seen = set()
    for _ in range(40):
        x, _, _ = s.batch(8, 'cpu')
        seen |= set(x.flatten().tolist())
    assert 1 not in seen and seen == {2, 3, 4}, seen                     # shard 0 is 'code', weight 0 -> never sampled
    s2 = Shards(d, 'train', 16, 1, max_open=2)
    for _ in range(30):
        s2.batch(8, 'cpu')
    assert len(s2._open) <= 2
    a1, a2 = Shards(d, 'train', 16, 100).batch(4, 'cpu')[0], Shards(d, 'train', 16, 100 + 1000003 * 20).batch(4, 'cpu')[0]
    assert not np.array_equal(a1.numpy(), a2.numpy())                      # a resumed run (different step) draws different windows
    print('ok sampler: mixture weights respected, at most max_open files open, resume reseeds')


def main():
    sys.path.insert(0, str(HERE))
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        test_shards(tmp)
        data = mkdata(tmp)

        # atomic checkpoints, COMPLETE marker, retention
        c = cfg_of(tmp, data, 'a', keep_checkpoints=2)
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(c)])
        assert code == 0, out
        steps = sorted(int(p.name[5:]) for p in (tmp / 'a').glob('step_*'))
        assert steps == [30, 40], steps                                    # saves at 10,20,30 and the final 40; only the newest 2 kept
        assert (tmp / 'a' / 'step_40' / 'COMPLETE').exists() and not list((tmp / 'a').rglob('*.tmp'))
        m = json.load(open(tmp / 'a' / 'step_40' / 'meta.json')); assert m['world_size'] == 1
        print('ok checkpoints: atomic, COMPLETE marker, keep_checkpoints=2 ->', steps)

        # resume skips an incomplete newest checkpoint
        from train_moe_scratch import find_resume
        (tmp / 'a' / 'step_40' / 'COMPLETE').unlink()
        (tmp / 'a' / 'latest').write_text('30')
        d, st = find_resume(tmp / 'a', 1)
        assert st == 30, st
        (tmp / 'a' / 'step_30' / 'rank0.pt').unlink()
        assert find_resume(tmp / 'a', 1) == (None, 0)
        try:
            (tmp / 'a' / 'step_30' / 'rank0.pt').write_bytes(b'x'); (tmp / 'a' / 'step_30' / 'COMPLETE').write_text('30')
            find_resume(tmp / 'a', 2); raise AssertionError('should refuse a different number of processes')
        except SystemExit as e:
            assert 'same number of processes' in str(e)
        print('ok resume: skips incomplete/partial checkpoints, refuses a different process count')

        # SIGTERM: finish the step, save, exit 143; --resume continues to the end
        c = cfg_of(tmp, data, 'b', max_steps=400, save_every=0, log_every=5)
        pr = subprocess.Popen([PY, 'train_moe_scratch.py', '--config', str(c)], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log = tmp / 'b' / 'train_log.jsonl'
        for _ in range(600):
            if log.exists() and log.read_text().count('\n') >= 2:
                break
            time.sleep(0.1)
        pr.send_signal(signal.SIGTERM)
        out = pr.communicate(timeout=120)[0]
        assert pr.returncode == 143 and 'checkpoint saved' in out, (pr.returncode, out[-800:])
        saved = int((tmp / 'b' / 'latest').read_text())
        assert 0 < saved < 400 and (tmp / 'b' / f'step_{saved}' / 'COMPLETE').exists()
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(cfg_of(tmp, data, 'b', max_steps=saved + 20, save_every=0, log_every=5)), '--resume'])
        assert code == 0 and f'resumed from step {saved}' in out, out[-800:]
        assert int((tmp / 'b' / 'latest').read_text()) == saved + 20
        print(f'ok SIGTERM: saved at step {saved}, exit 143, resumed and finished at {saved + 20}')

        # non-finite gradients are skipped, and a run of them stops the job
        bad = dict(MODEL)
        c = cfg_of(tmp, data, 'c', model=bad, lr=1e30, warmup_steps=1, max_steps=30, max_bad_steps=3, save_every=0, log_every=1)
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(c)])
        assert code != 0 and 'non-finite gradient' in out and 'Stopping instead of saving a broken model' in out, out[-600:]
        assert not (tmp / 'c' / 'latest').exists()
        print('ok non-finite guard: skipped, then stopped without writing a broken checkpoint')

        # context parallelism through the training loop: 2 processes share each sequence
        env = dict(os.environ, OMP_NUM_THREADS='1')
        c = cfg_of(tmp, data, 'd', cp_size=2, max_steps=40, save_every=0, log_every=10, seq_len=32)
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29577', 'train_moe_scratch.py', '--config', str(c)], env=env)
        assert code == 0 and 'context parallel: 2 GPUs share each sequence; data-parallel groups: 1' in out, out[-2500:]
        rows = [json.loads(l) for l in (tmp / 'd' / 'train_log.jsonl').read_text().splitlines()]
        assert rows[-1]['ce'] < rows[0]['ce'] * 0.85 and 'tokens per step: 128;' in out, (rows, out[-600:])      # 4 x 32 tokens of ONE group, not 2 x that
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(cfg_of(tmp, data, 'e', cp_size=3))])
        assert code != 0 and 'cp_size (3) must divide' in out, out
        print('ok context parallel in the loop: 2 ranks, one sequence, loss %.3f -> %.3f, 128 tokens per step' % (rows[0]['ce'], rows[-1]['ce']))

        # run_with_restart.sh: kill the trainer mid-run (SIGTERM, like a preemption); the wrapper restarts it with --resume and the run still finishes
        c = cfg_of(tmp, data, 'f', max_steps=150, save_every=0, log_every=5)
        env2 = dict(os.environ, GPUS_PER_NODE='1', MAX_RESTARTS='3', MASTER_PORT='29591', OMP_NUM_THREADS='1')
        pr = subprocess.Popen(['bash', 'run_with_restart.sh', str(c)], cwd=HERE, env=env2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log = tmp / 'f' / 'train_log.jsonl'
        for _ in range(900):
            if log.exists() and log.read_text().count('\n') >= 2:
                break
            time.sleep(0.1)
        subprocess.run(['pkill', '-TERM', '-f', f'train_moe_scratch.py --config {c}'])
        out = pr.communicate(timeout=300)[0]
        assert pr.returncode == 0 and 'finished:' in out and 'restart 1 of 3' in out, (pr.returncode, out[-1200:])
        ev = [json.loads(l) for l in log.read_text().splitlines() if '"event"' in l]
        assert ev and ev[0]['event'] == 'resumed' and 0 < ev[0]['step'] < 150 and (tmp / 'f' / 'step_150' / 'COMPLETE').exists(), ev
        print('ok run_with_restart.sh: killed at step', ev[0]['step'], 'restarted with --resume and finished at 150')
    print('ALL PASS')


if __name__ == '__main__':
    main()
