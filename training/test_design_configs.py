"""The design-target configs are sized by the same formula the Lab's Scale planner uses, and they refuse to start. Run: python3 test_design_configs.py"""
import subprocess
import sys
from pathlib import Path

import yaml

from moe_model import MoEConfig, count_params

HERE = Path(__file__).parent


def main():
    c = yaml.safe_load(open(HERE / 'config_moe_1p8t.yaml'))
    assert c['status'] == 'spec_only'
    m = c['model']
    assert (m['n_experts'], m['top_k'], m['n_layers']) == (512, 8, 96)
    p = count_params(MoEConfig.from_dict(m))
    assert (p['total'], p['active'], p['dense']) == (1797790848256, 47457457408, 19674387712), p      # same numbers as lab/test/scale-calc.test.js
    assert 1.79e12 < p['total'] < 1.81e12 and 46e9 < p['active'] < 48e9
    assert m['n_experts'] % 512 == 0                      # one expert group per GPU at 512 GPUs
    r = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', 'config_moe_1p8t.yaml'], cwd=HERE, capture_output=True, text=True)
    assert r.returncode != 0 and 'spec_only' in r.stdout + r.stderr, r.stdout + r.stderr
    print('ok 1.8T design: %.3fT total, %.1fB active, refuses to start (spec_only)' % (p['total'] / 1e12, p['active'] / 1e9))


if __name__ == '__main__':
    main()
