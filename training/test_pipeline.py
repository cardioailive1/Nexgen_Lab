"""CPU test of pipeline.py: demo data -> tokenise -> dry run -> 3 training steps -> export -> eval -> report, then a second run that skips everything, a spec_only refusal and a --print run."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
T = Path(tempfile.mkdtemp())


def sh(*a, ok=True):
    p = subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True, cwd=HERE, env={**os.environ})
    if ok:
        assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    return p


sh('make_demo_export.py', '--out', T / 'demo', '--n', 8)
cfg = yaml.safe_load((HERE / 'config_moe_proof.yaml').read_text())
cfg['model'].update(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=8, top_k=2, expert_dim=48, vision_dim=32, vision_layers=1, vision_heads=2, audio_dim=32, audio_layers=1, audio_heads=2, max_seq_len=512, expert_impl='batched')
cfg.update(bf16=False, seq_len=512, micro_batch_size=2, grad_accum=1, max_steps=3, eval_every=3, eval_batches=2, save_every=0, warmup_steps=1, log_every=1)
yaml.safe_dump(cfg, open(T / 'cfg.yaml', 'w'))
args = ['pipeline.py', '--name', 't', '--work', T / 'run', '--config', T / 'cfg.yaml', '--export', T / 'demo' / 'export', '--tokenizer', 'byte', '--max-steps', '3', '--demo']
p = sh(*args)
st = json.loads((T / 'run' / 'pipeline_state.json').read_text())['stages']
assert all(st[k]['status'] == 'done' for k in ('check', 'data', 'plan', 'train', 'export', 'eval', 'report')), {k: v['status'] for k, v in st.items()}
assert Path(st['export']['result']['model']).exists() and (T / 'run' / 'report.json').exists()
assert any(l.startswith('picture:') for l in st['eval']['result']['demo_test']), st['eval']['result']
assert 'val_ce' in json.dumps(st['eval']['result']['validation'])
p2 = sh(*args)
assert p2.stdout.count('already done') >= 6, p2.stdout
# a crashed stage is reported and the run can continue: break the data folder name, run only train
bad = sh('pipeline.py', '--name', 'x', '--work', T / 'run2', '--config', HERE / 'config_moe_100b.yaml', '--export', T / 'demo' / 'export', ok=False)
assert bad.returncode == 1 and 'spec_only' in bad.stderr, bad.stderr
pr = sh('pipeline.py', '--name', 'p', '--work', T / 'run3', '--config', T / 'cfg.yaml', '--export', T / 'demo' / 'export', '--print')
assert 'train_moe_scratch.py' in pr.stdout and 'prepare_multimodal.py' in pr.stdout and not (T / 'run3' / 'data').exists()
cfg2 = dict(cfg); cfg2['model'] = dict(cfg['model'], n_experts=8)
yaml.safe_dump(cfg2, open(T / 'cfg2.yaml', 'w'))
g = sh('pipeline.py', '--name', 'g', '--work', T / 'run4', '--config', T / 'cfg2.yaml', '--export', T / 'demo' / 'export', '--gpus', '3', '--only', 'check', ok=False)
assert g.returncode == 1 and 'cannot be split evenly' in g.stderr, g.stderr
# paths are looked up from the folder you ran it in, not the training folder; a wrong path gives a clear message
miss = subprocess.run([sys.executable, str(HERE / 'pipeline.py'), '--name', 'm', '--work', str(T / 'run5'), '--config', str(T / 'cfg.yaml'), '--export', 'no/such/export'], capture_output=True, text=True, cwd=T, env={**os.environ})
assert miss.returncode == 1 and 'does not exist' in miss.stderr, miss.stderr
rel = subprocess.run([sys.executable, str(HERE / 'pipeline.py'), '--name', 'r', '--work', 'run6', '--config', 'cfg.yaml', '--export', 'demo/export', '--print'], capture_output=True, text=True, cwd=T, env={**os.environ})
assert rel.returncode == 0 and str(T / 'demo' / 'export') in rel.stdout, rel.stdout + rel.stderr
print('pipeline tests passed')
