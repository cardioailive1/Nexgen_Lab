"""CPU tests for the expert implementations (loop, batched, grouped) and the emulated FP8 numerics. Run: python3 test_expert_kernels.py
What this proves: the three implementations give the same numbers, the FP8 emulation behaves like E4M3 rounding with a straight-through gradient, and a tiny
model still trains with it. What it does NOT prove: speed (nothing here is timed on a GPU) or real FP8 kernels (none are built)."""
import copy
import torch
from moe_model import Experts, MoEConfig, MoETransformer, fp8_roundtrip

TINY = dict(vocab_size=64, d_model=16, n_layers=2, n_heads=2, n_kv_heads=1, n_experts=4, top_k=2, expert_dim=16, max_seq_len=32)


def _experts(dtype=torch.float32, fp8=False, seed=0):
    torch.manual_seed(seed)
    ex = Experts(4, 16, 24, fp8=fp8)
    for p in ex.parameters():
        torch.nn.init.normal_(p, 0.0, 0.2)
    return ex


def test_grouped_matches_loop():
    ex = _experts()
    counts = [5, 0, 9, 2]                                               # an empty expert in the middle
    xs0 = torch.randn(sum(counts), 16)
    for dt, tol in ((torch.bfloat16, 3e-2), (torch.float16, 3e-2)):
        grads = {}
        for impl in ('loop', 'batched', 'grouped'):
            e = copy.deepcopy(ex)
            xs = xs0.to(dt).clone().requires_grad_(True)
            y = e(xs, counts, impl)
            (y.float() ** 2).sum().backward()
            grads[impl] = (y.float().detach(), xs.grad.float(), e.w2.grad.clone())
        for impl in ('batched', 'grouped'):
            for a, b in zip(grads['loop'], grads[impl]):
                assert torch.allclose(a, b, atol=tol, rtol=tol), (dt, impl, float((a - b).abs().max()))
    print('ok grouped matmul (torch._grouped_mm) matches the loop and the batched version in bf16 and fp16, forward and backward, with an empty expert')


def test_grouped_falls_back():
    ex = _experts()
    counts = [3, 4, 0, 6]
    xs = torch.randn(13, 16, requires_grad=True)                       # fp32: _grouped_mm backward is not available on every build, so the loop is used
    ya = ex(xs, counts, 'grouped')
    yb = ex(xs, counts, 'loop')
    assert torch.equal(ya, yb)
    ya.sum().backward()
    odd = Experts(4, 12, 20)                                           # sizes that are not multiples of 8
    torch.nn.init.normal_(odd.w1); torch.nn.init.normal_(odd.w2); torch.nn.init.normal_(odd.w3)
    x2 = torch.randn(7, 12).bfloat16()
    assert not odd._grouped_ok(x2)
    assert torch.equal(odd(x2, [2, 2, 2, 1], 'grouped'), odd(x2, [2, 2, 2, 1], 'loop'))
    assert ex(torch.zeros(0, 16), [0, 0, 0, 0], 'grouped').shape == (0, 16)
    print('ok grouped falls back to the loop for fp32 and for sizes that are not multiples of 8; zero rows work')


def test_model_with_grouped_config():
    cfg_a, cfg_b = MoEConfig(**TINY), MoEConfig(**dict(TINY, expert_impl='grouped'))
    torch.manual_seed(1); a = MoETransformer(cfg_a)
    b = MoETransformer(cfg_b); b.load_state_dict(a.state_dict())
    ids = torch.randint(0, 64, (2, 12))
    la, lb = a(ids[:, :-1], ids[:, 1:])[1], b(ids[:, :-1], ids[:, 1:])[1]
    assert abs(float(la) - float(lb)) < 1e-6
    print('ok expert_impl: grouped is accepted by the config and gives the same loss as the default in a whole model (fp32 falls back)')


def test_fp8_roundtrip():
    torch.manual_seed(0)
    t = torch.randn(64, 64) * 3
    q = fp8_roundtrip(t)
    rel = ((q - t).abs() / t.abs().clamp(min=1e-3)).max()
    big = t.abs() > 0.25
    assert float(((q - t).abs() / t.abs())[big].max()) <= 0.0625 + 1e-6      # E4M3: 3 mantissa bits, so at most 6.25% relative error for normal values
    assert not torch.equal(q, t) and torch.isfinite(q).all()
    assert float(q.abs().max()) <= float(t.abs().max()) * (1 + 1e-6)         # the largest value maps to 448 and back
    # at most 2^8-ish distinct values per scale
    assert q.unique().numel() <= 256
    x = t.clone().requires_grad_(True)
    fp8_roundtrip(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))                           # straight-through
    per = fp8_roundtrip(torch.stack([t, t * 1000]), dims=(1, 2))             # one scale per matrix: the small matrix keeps its precision next to a huge one
    assert float(((per[0] - t).abs() / t.abs())[big].max()) <= 0.0625 + 1e-6
    print('ok FP8 emulation: E4M3 rounding error at most 6.25% on normal values, at most 256 distinct values, straight-through gradient, per-matrix scaling')


def test_fp8_still_trains():
    def run(fp8):
        torch.manual_seed(3)
        m = MoETransformer(MoEConfig(**dict(TINY, expert_fp8=fp8)))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(9)
        data = torch.randint(0, 64, (8, 17), generator=g)
        losses = []
        for _ in range(60):
            _, loss, _ = m(data[:, :-1], data[:, 1:])
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        return losses
    base, q = run(False), run(True)
    assert q[-1] < q[0] * 0.6, q[::10]                                       # learns
    assert abs(q[-1] - base[-1]) < 0.35 * base[0], (base[-1], q[-1])        # and lands in the same neighbourhood as full precision
    print('ok FP8 emulation: a tiny model still trains (loss %.2f -> %.2f; without FP8 %.2f -> %.2f)' % (q[0], q[-1], base[0], base[-1]))


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_grouped_matches_loop()
    test_grouped_falls_back()
    test_model_with_grouped_config()
    test_fp8_roundtrip()
    test_fp8_still_trains()
    print('ALL PASS')
