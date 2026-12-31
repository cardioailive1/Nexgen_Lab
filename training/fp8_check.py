"""Run this ONCE on an H100-class GPU pod before trusting real FP8 (expert_fp8_real). It was written without access to such a GPU: the CPU tests prove
the maths, this proves the GPU kernels and measures what they buy.

  python fp8_check.py [--d-model 4096] [--expert-dim 1472] [--rows 8192] [--out fp8_check.json]

It reports: whether FP8 matmuls run on this GPU, the error of fp8 against bf16 for forward, dx and dw and for an attention projection, the time of the expert
block (three matmuls per expert, 8 experts) in bf16 and in FP8 with the speed-up, whether a small model's loss still falls over 60 steps with FP8 experts +
attention, with delayed scaling, with the FP8 optimizer state, and with all of them, the optimizer-state memory ratio, and (under torchrun with 2+ GPUs:
`torchrun --nproc_per_node 2 fp8_check.py`) the FP8 all-to-all error and time. PASS needs: kernels run,
errors under 10%, training loss falls to under 0.6x of its start and ends within 35% of the bf16 run's drop. The speed-up is REPORTED, not judged:
with dynamic scaling and per-call weight quantisation FP8 can be slower than bf16 for small matrices; if so, say so rather than hide it.
"""
import argparse
import json
import os
import sys
import time

import torch

from fp8_linear import Fp8Linear, check_fp8, fp8_available, fp8_matmul
from fp8_optim import Fp8AdamW
from moe_model import MoEConfig, MoETransformer, _exchange, _exchange_fp8


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def train(fp8_real, dev, steps=60, **kw):
    """60 steps of a small model. fp8_real=True turns on experts + attention FP8 (dynamic scaling unless kw says otherwise); kw: fp8_scaling, optimizer ('adamw'|'fp8')."""
    torch.manual_seed(3)
    optname = kw.pop('optimizer', 'adamw')
    cfg = MoEConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=16, top_k=2, expert_dim=64, max_seq_len=64,
                    expert_fp8_real=fp8_real, attn_fp8_real=fp8_real, **kw)
    m = MoETransformer(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3) if optname == 'adamw' else Fp8AdamW(m.parameters(), lr=3e-3, seed=1)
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
    res['training'] = {'bf16': [base[0], base[-1]], 'fp8_experts_and_attention': [f8[0], f8[-1]]}
    ok = lambda r: r[-1] < r[0] * 0.6 and (r[0] - r[-1]) > 0.65 * (base[0] - base[-1])
    res['checks']['trains'] = ok(f8)
    # delayed scaling, FP8 optimizer state, and everything together
    dl, opt8, allf = train(True, dev, fp8_scaling='delayed'), train(False, dev, optimizer='fp8'), train(True, dev, fp8_scaling='delayed', optimizer='fp8')
    res['training'].update({'fp8_delayed_scaling': [dl[0], dl[-1]], 'fp8_optimizer_state': [opt8[0], opt8[-1]], 'all_fp8_features': [allf[0], allf[-1]]})
    res['checks']['delayed_scaling_trains'] = ok(dl)
    res['checks']['fp8_optimizer_trains'] = ok(opt8)
    res['checks']['all_together_trains'] = ok(allf)
    # attention projection layer against nn.Linear
    lin = torch.nn.Linear(a.d_model, a.d_model, bias=False).to(dev).bfloat16()
    f = Fp8Linear(a.d_model, a.d_model).to(dev).bfloat16(); f.weight.data.copy_(lin.weight.data)
    xa = torch.randn(a.rows, a.d_model, device=dev, dtype=torch.bfloat16)
    res['relative_error']['attention_projection'] = rel(f(xa), lin(xa))
    res['checks']['attention_error_under_10pct'] = res['relative_error']['attention_projection'] < 0.10
    # head, router and FP8 weight storage on the real device
    hd = torch.nn.Linear(a.d_model, 32000, bias=False).to(dev).bfloat16(); hf = Fp8Linear(a.d_model, 32000).to(dev).bfloat16(); hf.weight.data.copy_(hd.weight.data)
    res['relative_error']['output_head'] = rel(hf(xa[:2048]), hd(xa[:2048]))
    rt = torch.nn.Linear(a.d_model, 256, bias=False).to(dev).bfloat16(); rf = Fp8Linear(a.d_model, 256).to(dev).bfloat16(); rf.weight.data.copy_(rt.weight.data)
    t1 = torch.topk(rt(xa[:2048]).float(), 8, dim=-1).indices.sort(-1).values; t2 = torch.topk(rf(xa[:2048]).float(), 8, dim=-1).indices.sort(-1).values
    res['router_changed_expert_sets'] = float((t1 != t2).any(-1).float().mean())
    res['checks']['head_error_under_10pct'] = res['relative_error']['output_head'] < 0.10
    from fp8_store import StoredLinear
    sl = StoredLinear(lin.float())
    res['relative_error']['fp8_stored_weight'] = rel(sl(xa.float()), lin.float()(xa.float()))
    res['checks']['stored_weight_error_under_5pct'] = res['relative_error']['fp8_stored_weight'] < 0.05
    for kw in (dict(head_fp8_real=True), dict(router_fp8_real=True), dict(head_fp8_real=True, router_fp8_real=True)):
        r_ = train(True, dev, **kw)
        res['training']['all_plus_' + '_'.join(k.replace('_fp8_real', '') for k in kw)] = [r_[0], r_[-1]]
        res['checks']['trains_with_' + '_'.join(k.replace('_fp8_real', '') for k in kw)] = ok(r_)
    # FP8 optimizer state: memory on the real device
    pm = torch.nn.Parameter(torch.randn(4096, 4096, device=dev)); o8 = Fp8AdamW([pm], lr=1e-3); pm.grad = torch.randn_like(pm); o8.step()
    held, full = o8.state_bytes()
    res['optimizer_state_bytes'] = {'fp8': held, 'float32': full, 'ratio': full / held}
    # fused Triton kernels (first compile on the device), against the torch versions; timing of the fused vs unfused SwiGLU + quantise
    import fp8_kernels as K
    K.USE = True
    try:
        xk = torch.randn(4096, 1024, device=dev, dtype=torch.bfloat16)
        inv = (448.0 / xk.float().abs().max()).reshape(())
        qk, ak = K.quant_amax(xk, inv, torch.float8_e4m3fn, fused=True); qt, at = K.quant_amax(xk, inv, torch.float8_e4m3fn, fused=False)
        res['checks']['kernel_quant_matches_torch'] = bool(torch.equal(qk.view(torch.uint8), qt.view(torch.uint8))) and bool(torch.allclose(ak, at))
        pk, pt = K.pack_rows(xk, torch.float8_e4m3fn, fused=True), K.pack_rows(xk, torch.float8_e4m3fn, fused=False)
        res['checks']['kernel_pack_matches_torch'] = bool(torch.equal(pk, pt))
        ga, gb = torch.randn(8192, 2048, device=dev, dtype=torch.bfloat16), torch.randn(8192, 2048, device=dev, dtype=torch.bfloat16)
        sk, _ = K.swiglu_quant(ga, gb, inv, fused=True); st_, _ = K.swiglu_quant(ga, gb, inv, fused=False)
        res['checks']['kernel_swiglu_close_to_torch'] = bool(((sk.float() - st_.float()).abs() <= 0.13 * st_.float().abs() + 1e-3).float().mean() > 0.999)
        res['kernel_ms'] = {'swiglu_quant_fused': timeit(lambda: K.swiglu_quant(ga, gb, inv, fused=True)) * 1e3,
                            'swiglu_quant_torch': timeit(lambda: K.swiglu_quant(ga, gb, inv, fused=False)) * 1e3,
                            'pack_rows_fused': timeit(lambda: K.pack_rows(xk, torch.float8_e4m3fn, fused=True)) * 1e3,
                            'pack_rows_torch': timeit(lambda: K.pack_rows(xk, torch.float8_e4m3fn, fused=False)) * 1e3}
    except Exception as e:                                             # a compile failure is a result, not a crash
        res['checks']['kernels_compile_and_run'] = False
        res['kernel_error'] = repr(e)[:400]
    # KV cache (bf16 and FP8) on the device: cached greedy decoding must equal full recompute (bf16: allow a few flipped tokens), and the FP8 cache must be smaller
    from moe_model import MoEConfig as _MC, MoETransformer as _MT
    kc = _MC(vocab_size=512, d_model=a.d_model, n_layers=2, n_heads=a.d_model // 64, n_kv_heads=max(1, a.d_model // 128), n_experts=4, top_k=2, expert_dim=a.d_model, max_seq_len=256)
    torch.manual_seed(0); km = _MT(kc).to(dev).eval(); kid = torch.randint(0, 512, (2, 32), device=dev)
    with torch.autocast('cuda', torch.bfloat16):
        ref_ids = km.generate(kid, 24); c1 = km.generate_cached(kid, 24); b_full = km.last_kv_bytes; c2 = km.generate_cached(kid, 24, kv_fp8=True); b_fp8 = km.last_kv_bytes
    res['kv_cache'] = {'bf16_matches_full': float((ref_ids == c1).float().mean()), 'fp8_matches_full': float((ref_ids == c2).float().mean()), 'bytes_ratio': b_fp8 / b_full}
    res['checks']['kv_cache_matches'] = res['kv_cache']['bf16_matches_full'] > 0.9 and res['kv_cache']['fp8_matches_full'] > 0.7 and b_fp8 < 0.7 * b_full
    # FP8 master weights: a tiny model must learn a fixed batch with the weights themselves in FP8
    from fp8_master import convert_to_master as _cm, Fp8MasterAdamW as _MA
    mm = _MT(_MC(vocab_size=512, d_model=a.d_model, n_layers=2, n_heads=a.d_model // 64, n_kv_heads=max(1, a.d_model // 128), n_experts=16, top_k=2, expert_dim=a.d_model,
                 max_seq_len=64, attn_fp8_real=True, expert_fp8_real=True)).to(dev); _cm(mm)
    mo = _MA([p for p in mm.parameters() if p.requires_grad], lr=3e-3, seed=1); mids = torch.randint(0, 512, (8, 64), device=dev); ml = []
    for _ in range(40):
        with torch.autocast('cuda', torch.bfloat16):
            _, l_, _ = mm(mids[:, :-1], mids[:, 1:])
        mo.zero_grad(set_to_none=True); l_.backward(); mo.step(); ml.append(float(l_))
    res['training']['fp8_master_weights'] = [ml[0], ml[-1]]
    res['checks']['trains_with_fp8_master_weights'] = ml[-1] < ml[0] * 0.8
    res['master_weights_bytes'] = {'fp8_weights': sum(m_.numel() * m_.element_size() for n_, m_ in mm.named_buffers() if n_.endswith(('_q', '_s')))}
    # FP8 all-to-all: only if started with torchrun on 2+ GPUs
    if int(os.environ.get('WORLD_SIZE', 1)) >= 2:
        import torch.distributed as dist
        dist.init_process_group('nccl'); r = dist.get_rank(); torch.cuda.set_device(r % torch.cuda.device_count()); dv = torch.device('cuda', r % torch.cuda.device_count())
        W = dist.get_world_size(); rows = 4096; sp = [rows // W] * W
        xx = torch.randn(rows, a.d_model, device=dv, dtype=torch.bfloat16)
        exact, q = _exchange(xx, sp, sp, dist.group.WORLD), _exchange_fp8(xx, sp, sp, dist.group.WORLD, torch.float8_e4m3fn)
        t_bf = timeit(lambda: _exchange(xx, sp, sp, dist.group.WORLD)); t_q = timeit(lambda: _exchange_fp8(xx, sp, sp, dist.group.WORLD, torch.float8_e4m3fn))
        if r == 0:
            res['all_to_all'] = {'relative_error': rel(q, exact), 'bf16_ms': t_bf * 1e3, 'fp8_ms': t_q * 1e3, 'speedup': t_bf / t_q, 'world': W,
                                 'note': 'the speed-up depends on the interconnect; on NVLink inside one node it can be below 1'}
            res['checks']['all_to_all_error_under_7pct'] = res['all_to_all']['relative_error'] < 0.07
    else:
        res['all_to_all'] = 'not measured: run under torchrun --nproc_per_node 2 (or more) to include it'
    res['passed'] = all(res['checks'].values())
    if int(os.environ.get('RANK', 0)) == 0:
        json.dump(res, open(a.out, 'w'), indent=1)
        print(json.dumps(res, indent=1))
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
