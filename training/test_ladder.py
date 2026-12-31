"""Tests for ladder.py: the gates catch bad runs, rungs must be climbed in order, and a CPU run cannot pass a GPU rung. Run: python3 test_ladder.py"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).parent
PY = sys.executable


def run(args, env=None):
    r = subprocess.run([PY, 'ladder.py'] + args, cwd=HERE, capture_output=True, text=True, env=env)
    return r.returncode, r.stdout + r.stderr


def fake_run(d, ces, world=1, resume_at=None, skipped=0, mem=None, busiest=1.5, complete=True):
    d.mkdir(parents=True)
    with open(d / 'train_log.jsonl', 'w') as f:
        for i, ce in enumerate(ces):
            if resume_at is not None and i == resume_at:
                f.write(json.dumps({'event': 'resumed', 'step': i * 10}) + '\n')
            row = {'step': (i + 1) * 10, 'ce': ce, 'grad_norm': 0.5, 'busiest_expert_x': busiest, 'tokens_per_s': 1000, 'skipped_steps': skipped}
            if mem:
                row['max_mem_gb'] = mem
            f.write(json.dumps(row) + '\n')
    st = len(ces) * 10
    s = d / f'step_{st}'
    s.mkdir()
    (d / 'latest').write_text(str(st))
    json.dump({'step': st, 'world_size': world}, open(s / 'meta.json', 'w'))
    for r in range(world):
        (s / f'rank{r}.pt').write_bytes(b'x')
    if complete:
        (s / 'COMPLETE').write_text(str(st))


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        res = str(tmp / 'res')
        good = [4.0, 3.5, 3.0, 2.5, 2.0, 1.8, 1.6, 1.5]

        # climbing in order: proof_1gpu needs rung "cpu" first
        fake_run(tmp / 'g1', good, mem=30.0)
        code, out = run(['check', 'proof_1gpu', '--out', str(tmp / 'g1'), '--results', res])
        assert code != 0 and 'has not passed yet' in out, out
        Path(res).mkdir()
        json.dump({'passed': True}, open(Path(res) / 'cpu.json', 'w'))
        code, out = run(['check', 'proof_1gpu', '--out', str(tmp / 'g1'), '--results', res])
        assert code == 0 and (Path(res) / 'proof_1gpu.json').exists(), out
        print('ok order enforced; a healthy GPU run passes and is recorded')

        # each gate catches its own failure
        cases = {
            'flat': (dict(ces=[4.0] * 8, mem=30.0), 'loss did not fall'),
            'nan': (dict(ces=[4.0, 3.0, float('nan'), 2.0, 2.0, 2.0], mem=30.0), 'not finite'),
            'unbalanced': (dict(ces=good, mem=30.0, busiest=9.0), 'unbalanced'),
            'skipped': (dict(ces=good, mem=30.0, skipped=2), 'skipped'),
            'oom': (dict(ces=good, mem=79.0), 'over 92%'),
            'cpu': (dict(ces=good), 'cannot pass a GPU rung'),
            'partial': (dict(ces=good, mem=30.0, complete=False), 'no COMPLETE marker'),
            'wrong_world': (dict(ces=good, mem=30.0, world=2), 'written by 2 processes'),
        }
        for name, (kw, msg) in cases.items():
            fake_run(tmp / name, **kw)
            code, out = run(['check', 'proof_1gpu', '--out', str(tmp / name), '--results', str(tmp / ('r_' + name)), '--skip-prerequisite'])
            assert code != 0 and msg in out, (name, out[-500:])
        print('ok gates: flat loss, NaN, unbalanced experts, skipped steps, memory, CPU-only run, incomplete and wrong-size checkpoints all fail')
        fake_run(tmp / 'cpuok', good)
        code, out = run(['check', 'proof_1gpu', '--out', str(tmp / 'cpuok'), '--results', str(tmp / 'r_cpuok'), '--skip-prerequisite', '--allow-cpu'])
        assert code == 0 and '"cpu_only": true' in out
        assert not (tmp / 'r_cpuok').exists()                                  # a dry run records nothing
        print('ok --allow-cpu is a dry run: passes the checks but records nothing')

        # resume gate
        json.dump({'passed': True}, open(Path(res) / 'nccl_8gpu.json', 'w'))
        fake_run(tmp / 'rs_ok', good, world=8, resume_at=4, mem=30.0)
        code, out = run(['check', 'proof_8gpu', '--out', str(tmp / 'rs_ok'), '--results', res])
        assert code == 0 and '"at_step"' in out, out[-600:]
        fake_run(tmp / 'rs_none', good, world=8, mem=30.0)
        code, out = run(['check', 'proof_8gpu', '--out', str(tmp / 'rs_none'), '--results', str(tmp / 'rr'), '--skip-prerequisite'])
        assert code != 0 and 'no resume event' in out
        jump = [4.0, 3.5, 3.0, 2.5, 6.0, 5.5, 5.0, 4.8]
        fake_run(tmp / 'rs_jump', jump, world=8, resume_at=4, mem=30.0)
        code, out = run(['check', 'proof_8gpu', '--out', str(tmp / 'rs_jump'), '--results', str(tmp / 'rr'), '--skip-prerequisite', '--allow-cpu'])
        assert code != 0 and 'jumped after the resume' in out or 'loss did not fall' in out, out[-400:]
        print('ok resume gate: needs a resume event and a smooth loss after it')

        # communication rung
        good_c = {'world_size': 8, 'device': 'cuda', 'gpu': 'H100', 'all_reduce_correct': True, 'all_to_all_correct': True, 'dispatch_consistent': True, 'gradients_finite': True}
        for name, d, ok in (('c_ok', good_c, True), ('c_cpu', dict(good_c, device='cpu'), False), ('c_size', dict(good_c, world_size=4), False), ('c_bad', dict(good_c, dispatch_consistent=False), False)):
            json.dump(d, open(tmp / f'{name}.json', 'w'))
            code, out = run(['check', 'nccl_8gpu', '--result', str(tmp / f'{name}.json'), '--results', res if ok else str(tmp / 'rc'), '--skip-prerequisite'])
            assert (code == 0) == ok, (name, out[-400:])
        print('ok communication rung: wrong size, CPU, or a failed check do not pass')

        # a real tiny run end to end (CPU, 1 process), through the same checker
        src = tmp / 'docs.jsonl'
        text = ('the cat sat on the mat. ' * 40 + '\n') * 30
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n')
        assert subprocess.run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(tmp / 'data'), '--tokenizer', 'byte'], cwd=HERE, capture_output=True).returncode == 0
        cfg = {'status': 'runnable', 'data_dir': str(tmp / 'data'), 'output_dir': str(tmp / 'real'), 'seq_len': 32, 'micro_batch_size': 4, 'grad_accum': 1, 'max_steps': 60, 'lr': 0.003,
               'warmup_steps': 5, 'log_every': 5, 'save_every': 30, 'bf16': False, 'seed': 3,
               'model': {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32}}
        (tmp / 'real.yaml').write_text(yaml.safe_dump(cfg))
        r = subprocess.run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'real.yaml')], cwd=HERE, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        code, out = run(['check', 'proof_1gpu', '--out', str(tmp / 'real'), '--skip-prerequisite', '--allow-cpu'])
        assert code == 0, out
        code, out = run(['check', 'proof_1gpu', '--out', str(tmp / 'real'), '--skip-prerequisite'])
        assert code != 0 and 'cannot pass a GPU rung' in out
        print('ok a real tiny run satisfies the training gates on CPU, and is refused as a GPU rung')
    print('ALL PASS')


if __name__ == '__main__':
    main()
