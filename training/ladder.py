"""The scale ladder: the order in which an Axiom model may be taken from a 1B proof to the 1.8T design, with a pass/fail gate at every rung.
Nothing here trains anything. It prints the commands for each rung and CHECKS what a run left behind (training log, checkpoint, communication
test). A rung can only pass if the rung before it passed, and a run on CPU can never pass a GPU rung.

  python ladder.py list                       the rungs, the hardware each needs, and what is checked
  python ladder.py status                     which rungs have passed, and the next command to run
  python ladder.py cpu                        rung 0: run every CPU test (any laptop or the pod)
  python ladder.py check nccl_8gpu --result results/nccl_8gpu.json
  python ladder.py check proof_1gpu --out checkpoints/moe-proof-text
  python ladder.py check core_32gpu --out checkpoints/ax-103b --gpus 32 --peak-tflops 989 --gpu-mem-gb 141

Passed rungs are recorded in ladder_results/<rung>.json (change with --results). See SCALE_LADDER.md.
STATUS: the checker is tested on CPU with synthetic and tiny real runs. No rung beyond rung 0 has been passed by any Axiom model.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent

# name, hardware, config, steps for the run, what it proves, gates (parameters of the generic checks)
RUNGS = [
    {'name': 'cpu', 'gpus': 0, 'title': 'Every CPU test passes', 'config': None},
    {'name': 'proof_1gpu', 'gpus': 1, 'title': 'The 1B proof trains on one GPU', 'config': 'config_moe_proof_text.yaml', 'steps': 200,
     'cmd': 'python train_moe_scratch.py --config config_moe_proof_text.yaml --max-steps 200', 'out': 'checkpoints/moe-proof-text',
     'gates': {'learn_ratio': 0.8, 'balance': 4.0, 'memory': True, 'checkpoint': True}},
    {'name': 'nccl_8gpu', 'gpus': 8, 'title': 'Expert exchange works across 8 GPUs', 'config': None,
     'cmd': 'torchrun --nproc_per_node 8 nccl_check.py --out ladder_results/nccl_8gpu.json', 'result': 'ladder_results/nccl_8gpu.json', 'world': 8},
    {'name': 'proof_8gpu', 'gpus': 8, 'title': 'The proof trains on 8 GPUs, stops cleanly and resumes', 'config': 'config_moe_proof_text.yaml', 'steps': 200,
     'cmd': 'bash launch_moe.sh config_moe_proof_text.yaml --max-steps 200   # send SIGTERM around step 100, then run again with --resume',
     'out': 'checkpoints/moe-proof-text-8gpu', 'gates': {'learn_ratio': 0.8, 'balance': 4.0, 'memory': True, 'checkpoint': True, 'resume': True}},
    {'name': 'nccl_32gpu', 'gpus': 32, 'title': 'Expert exchange works across 4 nodes', 'config': None,
     'cmd': 'bash launch_nccl_check.sh ladder_results/nccl_32gpu.json   # on every node', 'result': 'ladder_results/nccl_32gpu.json', 'world': 32},
    {'name': 'core_32gpu', 'gpus': 32, 'title': 'Axiom Core (103B) runs 200 steps on 32 GPUs, with a restart', 'config': 'config_moe_100b.yaml', 'steps': 200,
     'cmd': 'bash launch_moe.sh config_moe_100b.yaml --allow-spec-only --max-steps 200   # on every node; restart once with --resume', 'out': 'checkpoints/ax-103b',
     'gates': {'learn_ratio': 0.95, 'balance': 4.0, 'memory': True, 'checkpoint': True, 'resume': True, 'mfu_warn': 0.2}},
    {'name': 'nccl_512gpu', 'gpus': 512, 'title': 'Expert exchange works across 512 GPUs', 'config': None,
     'cmd': 'bash launch_nccl_check.sh ladder_results/nccl_512gpu.json   # on every node', 'result': 'ladder_results/nccl_512gpu.json', 'world': 512},
    {'name': 'design_512gpu', 'gpus': 512, 'title': 'The 1.8T design runs 100 steps on 512 GPUs, with a restart', 'config': 'config_moe_1p8t.yaml', 'steps': 100,
     'cmd': 'bash launch_moe.sh config_moe_1p8t.yaml --allow-spec-only --max-steps 100   # on every node; restart once with --resume', 'out': 'checkpoints/ax-1p8t',
     'gates': {'learn_ratio': 0.98, 'balance': 4.0, 'memory': True, 'checkpoint': True, 'resume': True, 'mfu_warn': 0.2}},
]
BY = {r['name']: r for r in RUNGS}
CPU_TESTS = ['test_moe_model', 'test_moe_scale', 'test_train_moe_scratch', 'test_fault_tolerance', 'test_stages_pipeline', 'test_long_context_attention',
             'test_moe_multimodal', 'test_moe_pretrained', 'test_prepare_sharded', 'test_pipeline_moe', 'test_train_pipeline', 'test_expert_kernels', 'test_fp8_linear', 'test_fp8_full', 'test_fp8_rest', 'test_kv_cache', 'test_fp8_kernels', 'test_fp8_towers', 'test_fp8_master', 'test_image_gen', 'test_clean_corpus', 'test_ladder']


def read_log(out):
    f = Path(out) / 'train_log.jsonl'
    if not f.exists():
        raise SystemExit(f'{f} not found.')
    rows, events = [], []
    for l in f.read_text().splitlines():
        if not l.strip():
            continue
        d = json.loads(l)
        (events if 'event' in d else rows).append(d)
    return rows, events


def active_params(config):
    import yaml
    from moe_model import MoEConfig, count_params
    c = yaml.safe_load(open(HERE / config))
    m = dict(c['model'])
    if str(m.get('vocab_size', 'auto')) in ('auto', '0'):
        m['vocab_size'] = 32000
    return count_params(MoEConfig.from_dict(m))['active']


def check_training(r, a):
    g, out = r['gates'], a.out or r.get('out')
    rows, events = read_log(out)
    res, fails, info = {}, [], {}
    if len(rows) < 3:
        fails.append('fewer than 3 logged steps')
        return fails, info
    ce = [x['ce'] for x in rows]
    if not all(math.isfinite(v) for v in ce) or not all(math.isfinite(x.get('grad_norm', 0)) for x in rows):
        fails.append('a loss or gradient norm is not finite')
    k = max(1, len(ce) // 4)
    first, last = sum(ce[:k]) / k, sum(ce[-k:]) / k
    info['ce_first_quarter'], info['ce_last_quarter'] = round(first, 4), round(last, 4)
    if not last <= first * g['learn_ratio']:
        fails.append(f'loss did not fall enough: {first:.3f} -> {last:.3f} (needs the last quarter below {g["learn_ratio"]:.2f} x the first)')
    worst = max(x.get('busiest_expert_x', 0) for x in rows[len(rows) // 2:])
    info['busiest_expert_x_second_half'] = worst
    if worst > g['balance']:
        fails.append(f'experts are unbalanced: the busiest got {worst}x its fair share (limit {g["balance"]})')
    if rows[-1].get('skipped_steps', 0) > 0:
        fails.append(f'{rows[-1]["skipped_steps"]} steps were skipped for non-finite gradients')
    tps = rows[-1].get('tokens_per_s', 0)
    info['tokens_per_s'] = tps
    if not tps > 0:
        fails.append('no measured tokens per second')
    if g.get('memory'):
        mem = [x['max_mem_gb'] for x in rows if 'max_mem_gb' in x]
        if not mem:
            if not a.allow_cpu:
                fails.append('no max_mem_gb in the log: this run was not on a GPU, so it cannot pass a GPU rung')
        else:
            info['max_mem_gb'] = max(mem)
            if max(mem) > 0.92 * a.gpu_mem_gb:
                fails.append(f'peak memory {max(mem)} GB is over 92% of the {a.gpu_mem_gb} GB GPU')
    if g.get('checkpoint'):
        lf = Path(out) / 'latest'
        if not lf.exists():
            fails.append('no checkpoint was written')
        else:
            d = Path(out) / f'step_{lf.read_text().strip()}'
            meta = json.load(open(d / 'meta.json')) if (d / 'meta.json').exists() else {}
            if not (d / 'COMPLETE').exists():
                fails.append(f'{d.name} has no COMPLETE marker')
            world = a.gpus or r['gpus']
            if meta.get('world_size') != world:
                fails.append(f'the checkpoint was written by {meta.get("world_size")} processes, the rung is for {world}')
            have = len(list(d.glob('rank*.pt')))
            if have != world:
                fails.append(f'{have} rank files in {d.name}, expected {world}')
            info['checkpoint'] = d.name
    if g.get('resume'):
        ev = [e for e in events if e['event'] == 'resumed']
        if not ev:
            fails.append('no resume event in the log: stop the run with SIGTERM once and run it again with --resume')
        else:
            at = ev[0]['step']
            before = [x['ce'] for x in rows if x['step'] <= at][-3:]
            after = [x['ce'] for x in rows if x['step'] > at][:3]
            if not before or not after:
                fails.append('too few logged steps around the resume')
            else:
                b, af = sum(before) / len(before), sum(after) / len(after)
                info['resume'] = {'at_step': at, 'ce_before': round(b, 4), 'ce_after': round(af, 4)}
                if af > b * 1.25:
                    fails.append(f'loss jumped after the resume: {b:.3f} -> {af:.3f}')
    if g.get('mfu_warn') and r.get('config') and a.peak_tflops:
        try:
            gp = a.gpus or r['gpus']
            mfu = 6 * active_params(r['config']) * tps / (gp * a.peak_tflops * 1e12)
            info['measured_mfu'] = round(mfu, 3)
            info['note'] = 'the planner assumes 35%; ' + ('below 20%: expect the time and cost estimates to be too low' if mfu < g['mfu_warn'] else 'ok')
        except Exception as e:
            info['mfu_error'] = str(e)
    return fails, info


def check_comm(r, a):
    f = Path(a.result or r['result'])
    if not f.exists():
        raise SystemExit(f'{f} not found. Run the command from `ladder.py list` first.')
    d = json.load(open(f))
    fails = []
    if d.get('world_size') != r['world']:
        fails.append(f'the check ran on {d.get("world_size")} processes, the rung is for {r["world"]}')
    if d.get('device') != 'cuda' and not a.allow_cpu:
        fails.append('the check did not run on GPUs')
    for k in ('all_reduce_correct', 'all_to_all_correct', 'dispatch_consistent', 'gradients_finite'):
        if not d.get(k):
            fails.append(f'{k} failed')
    return fails, {k: d.get(k) for k in ('world_size', 'gpu', 'all_reduce_busbw_gbps', 'all_to_all_busbw_gbps')}


def run_cpu():
    bad = []
    for t in CPU_TESTS:
        if not (HERE / f'{t}.py').exists():
            print(f'  {t}: file missing'); bad.append(t); continue
        t0 = time.time()
        r = subprocess.run([sys.executable, f'{t}.py'], cwd=HERE, capture_output=True, text=True)
        print(f'  {t}: {"PASS" if r.returncode == 0 else "FAIL"} ({time.time() - t0:.0f}s)')
        if r.returncode:
            bad.append(t); print((r.stdout + r.stderr)[-600:])
    return ([f'failed: {", ".join(bad)}'] if bad else []), {'tests': len(CPU_TESTS)}


def passed(results, name):
    f = Path(results) / f'{name}.json'
    return f.exists() and json.load(open(f)).get('passed') is True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['list', 'status', 'cpu', 'check'])
    ap.add_argument('rung', nargs='?')
    ap.add_argument('--out'); ap.add_argument('--result'); ap.add_argument('--gpus', type=int)
    ap.add_argument('--results', default='ladder_results')
    ap.add_argument('--peak-tflops', type=float, default=0, help='per-GPU peak bf16 TFLOPS (H100/H200 about 989) to report measured MFU')
    ap.add_argument('--gpu-mem-gb', type=float, default=80)
    ap.add_argument('--allow-cpu', action='store_true', help='testing only: let a CPU run satisfy the GPU checks (it is recorded as cpu_only)')
    ap.add_argument('--skip-prerequisite', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'list':
        for i, r in enumerate(RUNGS):
            print(f'{i}. {r["name"]:<14} {r["gpus"]:>4} GPUs  {r["title"]}')
            if r.get('cmd'):
                print(f'     run:   {r["cmd"]}')
            if r.get('gates'):
                print(f'     gates: {", ".join(r["gates"])}')
        return
    if a.cmd == 'status':
        nxt = None
        for i, r in enumerate(RUNGS):
            ok = passed(a.results, r['name'])
            print(f'{i}. {r["name"]:<14} {"PASSED" if ok else "-"}')
            if not ok and nxt is None:
                nxt = r
        if nxt:
            print(f'\nnext: {nxt["name"]} ({nxt["gpus"]} GPUs): {nxt["title"]}\n  {nxt.get("cmd") or "python ladder.py cpu"}')
        else:
            print('\nevery rung has passed.')
        return
    name = 'cpu' if a.cmd == 'cpu' else a.rung
    if name not in BY:
        raise SystemExit(f'unknown rung. Choose one of: {", ".join(BY)}')
    r = BY[name]
    idx = RUNGS.index(r)
    if idx > 0 and not a.skip_prerequisite and not passed(a.results, RUNGS[idx - 1]['name']):
        raise SystemExit(f'rung "{RUNGS[idx - 1]["name"]}" has not passed yet. Climb in order (or pass --skip-prerequisite for a dry run).')
    if name == 'cpu':
        fails, info = run_cpu()
    elif r.get('result'):
        fails, info = check_comm(r, a)
    else:
        fails, info = check_training(r, a)
    rec = {'rung': name, 'passed': not fails, 'failures': fails, 'info': info, 'checked_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'cpu_only': bool(a.allow_cpu)}
    if not fails and not a.skip_prerequisite:
        Path(a.results).mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(Path(a.results) / f'{name}.json', 'w'), indent=2)
    print(json.dumps(rec, indent=2))
    if fails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
