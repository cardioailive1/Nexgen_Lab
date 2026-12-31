"""Run this ONCE on an H100-class GPU pod before trusting real FP8 (expert_fp8_real). It was written without access to such a GPU: the CPU tests prove
the maths, this proves the GPU kernels and measures what they buy.

  python fp8_check.py [--d-model 4096] [--expert-dim 1472] [--rows 8192] [--out fp8_check.json]

It reports: whether FP8 matmuls run on this GPU, the error of fp8 against bf16 for forward, dx and dw, the time of the expert block (three matmuls per
expert, 8 experts) in bf16 and in FP8 with the speed-up, and whether a small model's loss still falls over 60 steps with FP8. PASS needs: kernels run,
errors under 10%, training loss falls to under 0.6x of its start and ends within 35% of the bf16 run's drop. The speed-up is REPORTED, not judged:
with dynamic scaling and per-call weight quantisation FP8 can be slower than bf16 for small matrices; if so, say so rather than hide it.
"""
import argparse
import json
import sys
import time

import torch

from fp8_linear import check_fp8, fp8_available, fp8_matmul
from moe_model import MoEConfig, MoETransformer


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def train(fp8_real, dev, steps=60):
    torch.manual_seed(3)
    cfg = MoEConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=2, expert_dim=64, max_seq_len=64, expert_fp8_real=fp8_real)
    m = MoETransformer(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    data = torch.randint(0, 256, (16, 33), generator=torch.Generator().manual_seed(9)).to(dev)
    losses = []
    for _ in range(steps):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            _, loss, _ = m(data[:, :-1], data[:, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss))
    return losses


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--d-model', type=int, default=4096)
    ap.add_argument('--expert-dim', type=int, default=1472)
    ap.add_argument('--rows', type=int, default=8192)
    ap.add_argument('--out', default='fp8_check.json')
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('no CUDA GPU here: run this on the H100 pod')
    dev = torch.device('cuda')
    res = {'gpu': torch.cuda.get_device_name(dev), 'capability': list(torch.cuda.get_device_capability(dev)), 'torch': torch.__version__, 'checks': {}}
    if not fp8_available(dev):
        res['checks']['kernels_available'] = False
        json.dump(res, open(a.out, 'w'), indent=1)
        raise SystemExit('this GPU (%s, capability %s) cannot run FP8 matmuls; need 8.9 or higher' % (res['gpu'], res['capability']))
    check_fp8(a.d_model, a.expert_dim, dev)
    res['checks']['kernels_available'] = True
    torch.manual_seed(0)
    x = torch.randn(a.rows, a.d_model, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = (torch.randn(a.d_model, a.expert_dim, device=dev) * 0.02).to(torch.bfloat16).requires_grad_()
    y = fp8_matmul(x, w); ref = x @ w
    gy = torch.randn_like(y)
    y.backward(gy); gx, gw = x.grad.clone(), w.grad.clone(); x.grad = w.grad = None
    ref.backward(gy)
    rel = lambda p, q: float((p.float() - q.float()).norm() / q.float().norm())
    res['relative_error'] = {'forward': rel(y, ref), 'dx': rel(gx, x.grad), 'dw': rel(gw, w.grad)}
    res['checks']['errors_under_10pct'] = max(res['relative_error'].values()) < 0.10
    ws = [(torch.randn(a.d_model, a.expert_dim, device=dev) * 0.02).to(torch.bfloat16) for _ in range(8)]
    xs = torch.randn(a.rows // 8, a.d_model, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        t_bf = timeit(lambda: [xs @ w_ for w_ in ws])
        t_f8 = timeit(lambda: [fp8_matmul(xs, w_) for w_ in ws])
    res['speed'] = {'bf16_ms': t_bf * 1e3, 'fp8_ms': t_f8 * 1e3, 'speedup': t_bf / t_f8, 'note': 'forward matmuls only, dynamic scaling, weights re-quantised every call'}
    base, f8 = train(False, dev), train(True, dev)
    res['training'] = {'bf16': [base[0], base[-1]], 'fp8': [f8[0], f8[-1]]}
    res['checks']['trains'] = f8[-1] < f8[0] * 0.6 and (f8[0] - f8[-1]) > 0.65 * (base[0] - base[-1])
    res['passed'] = all(res['checks'].values())
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
