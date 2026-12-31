"""CPU tests for the real-FP8 matmul (fp8_linear.py, torch._scaled_mm). Run: python3 test_fp8_linear.py
Proves the maths: values, scaling, padding, backward, expert integration, refusals. Does NOT prove the CUDA kernels, speed or large-scale convergence:
that is what fp8_check.py is for, on an H100."""
import subprocess
import sys
import torch

import fp8_linear as f8
from moe_model import Experts, MoEConfig, MoETransformer

TINY = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, n_experts=4, top_k=2, expert_dim=32, max_seq_len=32)
rel = lambda a, b: float((a - b).norm() / b.norm())


def test_matmul_forward_backward():
    torch.manual_seed(0)
    for M in (16, 37, 1, 100):                                         # rows that are not a multiple of 16 are padded
        x = torch.randn(M, 64, requires_grad=True); w = torch.randn(64, 48, requires_grad=True)
        y = f8.fp8_matmul(x, w)
        x2, w2 = x.detach().clone().requires_grad_(), w.detach().clone().requires_grad_()
        r = x2 @ w2
        assert y.shape == r.shape and rel(y, r) < 0.08, (M, rel(y, r))
        g = torch.randn_like(y)
        y.backward(g); r.backward(g)
        assert rel(x.grad, x2.grad) < 0.1 and rel(w.grad, w2.grad) < 0.1, (M, rel(x.grad, x2.grad), rel(w.grad, w2.grad))
    print('ok FP8 matmul: forward, dx and dw within 10% of float32 (rows padded to 16)')


def test_scaling_handles_any_magnitude():
    torch.manual_seed(1)
    x, w = torch.randn(32, 32), torch.randn(32, 32)
    base = f8.fp8_matmul(x, w)
    assert rel(f8.fp8_matmul(x * 1000, w), base * 1000) < 0.02         # dynamic scaling: a 1000x larger input gives the same relative result
    assert rel(f8.fp8_matmul(x * 1e-3, w), base * 1e-3) < 0.02
    assert torch.isfinite(f8.fp8_matmul(x * 1e4, w * 1e4)).all()       # no overflow to inf/nan: the largest value is mapped to the FP8 maximum
    z = f8.fp8_matmul(torch.zeros(16, 16), torch.randn(16, 16))
    assert torch.equal(z, torch.zeros(16, 16))                         # all-zero input does not divide by zero
    print('ok FP8 scaling: results scale with the input, no overflow, zeros are fine')


def test_experts_use_it():
    torch.manual_seed(2)
    ex = Experts(4, 32, 48, fp8_real=True)
    for p in ex.parameters():
        torch.nn.init.normal_(p, 0.0, 0.1)
    ref = Experts(4, 32, 48)
    ref.load_state_dict(ex.state_dict())
    counts = [5, 0, 17, 3]
    xs = torch.randn(25, 32)
    y, r = ex(xs, counts), ref(xs, counts)
    assert y.shape == r.shape and 0 < rel(y, r) < 0.15, rel(y, r)    # close to the normal path, and not identical (it really ran in FP8)
    assert ex(torch.zeros(0, 32), [0, 0, 0, 0]).shape == (0, 32)
    print('ok experts with real FP8: within %.1f%% of the normal path, an empty expert and zero rows work' % (100 * rel(y, r)))


def test_model_trains_with_real_fp8():
    def run(real):
        torch.manual_seed(3)
        m = MoETransformer(MoEConfig(**dict(TINY, expert_fp8_real=real)))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        data = torch.randint(0, 64, (8, 17), generator=torch.Generator().manual_seed(9))
        out = []
        for _ in range(60):
            _, loss, _ = m(data[:, :-1], data[:, 1:])
            opt.zero_grad(); loss.backward(); opt.step()
            out.append(float(loss))
        return out
    b, q = run(False), run(True)
    assert q[-1] < q[0] * 0.6 and abs(q[-1] - b[-1]) < 0.35 * b[0], (b[::20], q[::20])
    print('ok a tiny model trains with real FP8 matmuls on CPU (loss %.2f -> %.2f; without %.2f -> %.2f)' % (q[0], q[-1], b[0], b[-1]))


def test_refusals():
    for kw, msg in ((dict(d_model=24, expert_dim=32), 'multiples of 16'), (dict(d_model=32, expert_dim=40), 'multiples of 16')):
        try:
            f8.check_fp8(kw['d_model'], kw['expert_dim'], 'cpu')
            raise AssertionError('should refuse')
        except RuntimeError as e:
            assert msg in str(e)
    try:
        f8.check_fp8(32, 32, 'meta')
        raise AssertionError('should refuse a device without FP8 matmuls')
    except RuntimeError as e:
        assert 'compute capability 8.9' in str(e)
    try:
        MoEConfig(**dict(TINY, expert_fp8=True, expert_fp8_real=True))
        raise AssertionError('both switches must be refused')
    except AssertionError as e:
        assert 'not both' in str(e)
    bad = Experts(2, 24, 32, fp8_real=True)                              # sizes not a multiple of 16: no silent fallback to bf16
    for p in bad.parameters():
        torch.nn.init.normal_(p, 0.0, 0.1)
    try:
        bad(torch.randn(4, 24), [2, 2])
        raise AssertionError('should refuse')
    except RuntimeError as e:
        assert 'multiples of 16' in str(e)
    r = subprocess.run([sys.executable, 'fp8_check.py'], capture_output=True, text=True)
    assert r.returncode != 0 and 'no CUDA GPU' in (r.stdout + r.stderr)
    print('ok refusals: wrong sizes, a GPU without FP8, both FP8 switches, and fp8_check.py without a GPU all stop with a clear message (no silent fallback)')


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_matmul_forward_backward()
    test_scaling_handles_any_magnitude()
    test_experts_use_it()
    test_model_trains_with_real_fp8()
    test_refusals()
    print('ALL PASS')
