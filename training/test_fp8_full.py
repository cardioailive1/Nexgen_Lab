"""CPU tests for: FP8 attention projections, delayed scaling, the FP8 all-to-all and the FP8 optimizer state. Run: python3 test_fp8_full.py
These prove the maths, the bookkeeping (checkpoints, refusals) and the byte counts. They do NOT prove CUDA kernels, speed, network savings or
convergence on a large model: `python fp8_check.py` on an H100 pod is the check for that."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

import fp8_linear as f8
import fp8_optim as fo
from moe_model import MoEConfig, MoETransformer, _exchange, _exchange_fp8, _pack_fp8

H = Path(__file__).parent
TINY = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, n_experts=4, top_k=2, expert_dim=32, max_seq_len=32)
rel = lambda a, b: float((a.detach() - b.detach()).norm() / b.detach().norm())


def test_delayed_scaling():
    torch.manual_seed(0)
    sc = f8.DelayedScale(1, 4)
    x = torch.randn(32, 32)
    q0, s0 = f8.quantize(x, f8.E4M3, sc)                              # first call: no history, behaves like dynamic
    qd, sd = f8.quantize(x, f8.E4M3)
    assert torch.equal(s0, sd)
    for _ in range(3):
        f8.quantize(x, f8.E4M3, sc)
    jump = x * 100                                                    # sudden growth: the scale still comes from the old maximum, so the overshoot is clipped
    qj, sj = f8.quantize(jump, f8.E4M3, sc)
    assert float(qj.float().abs().max()) == f8.MAX[f8.E4M3] and float(sj) < float(f8.quantize(jump, f8.E4M3)[1]) * 0.02
    err_clip = rel(qj.float() * sj, jump)
    assert err_clip > 0.3                                             # the cost of delayed scaling, stated honestly
    for _ in range(5):                                                # after `history` calls the new magnitude is the reference and the error is back to normal
        qj, sj = f8.quantize(jump, f8.E4M3, sc)
    assert rel(qj.float() * sj, jump) < 0.07
    sc.eval()
    before = sc.hist.clone()
    f8.quantize(x * 5, f8.E4M3, sc)
    assert torch.equal(before, sc.hist)                               # eval does not update the history
    lin = f8.Fp8Linear(32, 48, 'delayed', 4)
    assert 'scaler.hist' in lin.state_dict()                          # saved in checkpoints
    print('ok delayed scaling: matches dynamic on the first call, clips a sudden 100x jump once (error %.0f%%), recovers within the history length, frozen in eval, saved in state_dict' % (100 * err_clip))


def test_fp8_linear_layer():
    torch.manual_seed(1)
    for scaling in ('dynamic', 'delayed'):
        ref = torch.nn.Linear(64, 48, bias=False)
        lin = f8.Fp8Linear(64, 48, scaling, 8)
        lin.load_state_dict(ref.state_dict(), strict=False)           # the same weights load (strict=False only for the delayed history buffer)
        x = torch.randn(2, 11, 64, requires_grad=True); x2 = x.detach().clone().requires_grad_()
        for _ in range(3):                                            # delayed needs a few calls to be representative
            y = lin(x)
        r = ref(x2)
        assert y.shape == r.shape and rel(y, r) < 0.08, (scaling, rel(y, r))
        g = torch.randn_like(y)
        x.grad = None; lin.weight.grad = None
        lin(x).backward(g); r.backward(g)
        assert rel(x.grad, x2.grad) < 0.1 and rel(lin.weight.grad, ref.weight.grad) < 0.1, scaling
    try:
        f8.Fp8Linear(24, 32)
        raise AssertionError
    except ValueError as e:
        assert 'multiples of 16' in str(e)
    print('ok Fp8Linear (dynamic and delayed): output, dx and dw within 10% of nn.Linear, same weights load, odd sizes refused')


def _train(cfgkw, steps=60):
    torch.manual_seed(3)
    m = MoETransformer(MoEConfig(**dict(TINY, **cfgkw)))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    data = torch.randint(0, 64, (8, 17), generator=torch.Generator().manual_seed(9))
    out = []
    for _ in range(steps):
        _, loss, _ = m(data[:, :-1], data[:, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
        out.append(float(loss))
    return out


def test_attention_fp8_trains():
    base = _train({})
    for name, kw in (('gqa dynamic', dict(attn_fp8_real=True)), ('gqa delayed', dict(attn_fp8_real=True, fp8_scaling='delayed', fp8_history=8)),
                     ('experts+attention delayed', dict(attn_fp8_real=True, expert_fp8_real=True, fp8_scaling='delayed')),
                     ('mla', dict(attn_fp8_real=True, attn_type='mla', kv_lora_rank=16, mla_rope_dim=16, head_dim=16))):
        q = _train(kw)
        b = base if 'mla' not in name else _train(dict(attn_type='mla', kv_lora_rank=16, mla_rope_dim=16, head_dim=16))
        assert q[-1] < q[0] * 0.6 and abs(q[-1] - b[-1]) < 0.35 * b[0], (name, b[::20], q[::20])
        print('   %-26s loss %.2f -> %.2f   (without FP8: %.2f -> %.2f)' % (name, q[0], q[-1], b[0], b[-1]))
    m = MoETransformer(MoEConfig(**dict(TINY, attn_fp8_real=True)))
    assert isinstance(m.blocks[0].attn.q, f8.Fp8Linear) and isinstance(m.blocks[0].attn.o, f8.Fp8Linear)
    assert not isinstance(m.blocks[0].moe.router, f8.Fp8Linear) and not isinstance(m.lm_head, f8.Fp8Linear)       # router and output head stay in normal precision
    for bad in (dict(attn_fp8_real=True, d_model=24, n_heads=2, head_dim=12), dict(fp8_scaling='x')):
        try:
            MoETransformer(MoEConfig(**dict(TINY, **bad)))
            raise AssertionError(bad)
        except (ValueError, AssertionError) as e:
            assert 'multiples of 16' in str(e) or 'fp8_scaling' in str(e), e
    print('ok FP8 attention projections (GQA and MLA, dynamic and delayed, together with FP8 experts): a tiny model trains like the normal one; router and head stay normal')


def _a2a_worker(rank, world, rp):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29561')
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(7 + rank)
    d = 32
    send = [6, 0] if rank == 0 else [9, 4]
    recv = [6, 9] if rank == 0 else [0, 4]
    x = (torch.randn(sum(send), d) * 3).requires_grad_()
    exact = _exchange(x.detach(), recv, send, dist.group.WORLD)
    q = _exchange_fp8(x.detach(), recv, send, dist.group.WORLD, torch.float8_e4m3fn)
    bytes_fp8 = _pack_fp8(x.detach(), torch.float8_e4m3fn)
    cfg = MoEConfig(**TINY)
    full = MoETransformer(cfg)
    res = {'a2a_err': rel(q, exact) if exact.numel() else 0.0, 'bytes_per_row': int(bytes_fp8.shape[1]), 'dtype': str(bytes_fp8.dtype)}
    # a whole expert-parallel model with FP8 all-to-all against the same weights with the normal one
    out = {}
    for fp8 in (False, True):
        torch.manual_seed(5)
        c = MoEConfig(**dict(TINY, fp8_a2a=fp8))
        m = MoETransformer(c, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD)
        torch.manual_seed(5)
        ref = MoETransformer(c); m.load_full_state({k: v.clone() for k, v in ref.state_dict().items()})
        ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(11 + rank))
        _, loss, _ = m(ids[:, :-1], ids[:, 1:])
        loss.backward()
        out[fp8] = (float(loss), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    res['loss'] = (out[False][0], out[True][0])
    res['grad_err'] = rel(out[True][1], out[False][1])
    res['finite'] = bool(torch.isfinite(out[True][1]).all())
    torch.save(res, f'{rp}.{rank}')
    dist.barrier(); dist.destroy_process_group()


def test_fp8_all_to_all():
    world = 2
    with tempfile.TemporaryDirectory() as tmp:
        rp = os.path.join(tmp, 'r')
        mp.spawn(_a2a_worker, args=(world, rp), nprocs=world, join=True)
        for r in range(world):
            res = torch.load(f'{rp}.{r}')
            assert res['a2a_err'] < 0.07 and res['bytes_per_row'] == 32 + 4 and res['dtype'] == 'torch.uint8', res
            assert abs(res['loss'][0] - res['loss'][1]) < 0.03 * res['loss'][0] and res['finite'] and 0 < res['grad_err'] < 0.2, res      # > 0: the FP8 path really ran (the gradients differ a little)
            print('ok FP8 all-to-all rank %d: payload error %.1f%%, %d bytes per row of 32 values (float32: 128, bf16: 64), model loss %.4f vs %.4f, gradient difference %.1f%%'
                  % (r, 100 * res['a2a_err'], res['bytes_per_row'], res['loss'][0], res['loss'][1], 100 * res['grad_err']))


def test_fp8_optimizer():
    torch.manual_seed(0)
    # stochastic rounding is unbiased
    x = torch.randn(20000) * 2
    s = x.abs().max() / 448
    mean = torch.stack([fo.stochastic_round_e4m3(x / s).view(torch.float8_e4m3fn).float() for _ in range(300)]).mean(0) * s
    assert float((mean - x).abs().mean()) < 0.02 * float(x.abs().mean()), 'rounding is biased'
    # a value that changes by 0.1% a step is not frozen (ordinary rounding would freeze it)
    v = torch.full((256,), 1.0)
    q, sc = fo.quantize_blocks(v)
    for _ in range(2000):
        cur = fo.dequantize_blocks(q, sc, 256, (256,))
        q, sc = fo.quantize_blocks(0.999 * cur + 0.001 * 4.0)
    assert 2.5 < float(fo.dequantize_blocks(q, sc, 256, (256,)).mean()) < 4.2, 'v froze'
    # training against torch AdamW
    def run(kind, steps=80):
        torch.manual_seed(3)
        m = MoETransformer(MoEConfig(**TINY))
        g = [{'params': [p for p in m.parameters() if p.dim() >= 2], 'weight_decay': 0.01}, {'params': [p for p in m.parameters() if p.dim() < 2], 'weight_decay': 0.0}]
        opt = torch.optim.AdamW(g, lr=3e-3, betas=(0.9, 0.95)) if kind == 'adamw' else fo.Fp8AdamW(g, lr=3e-3, betas=(0.9, 0.95), seed=1)
        data = torch.randint(0, 64, (8, 17), generator=torch.Generator().manual_seed(9))
        out = []
        for _ in range(steps):
            _, loss, _ = m(data[:, :-1], data[:, 1:])
            opt.zero_grad(); loss.backward(); opt.step()
            out.append(float(loss))
        return out, opt
    a, _ = run('adamw'); b, opt = run('fp8')
    assert b[-1] < b[0] * 0.5 and abs(b[-1] - a[-1]) < 0.3 * a[0], (a[::20], b[::20])
    held, full = opt.state_bytes()
    assert full / held > 3.7, (held, full)
    # checkpoint round trip: resuming gives the same next step as not stopping (bf16 weights keep float32 scales)
    torch.manual_seed(4)
    w = torch.nn.Parameter(torch.randn(300, 7).bfloat16())
    o1 = fo.Fp8AdamW([w], lr=1e-2, seed=2)
    for _ in range(3):
        w.grad = torch.randn_like(w); o1.step()
    sd = {'state': {0: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in o1.state[w].items()}}, 'param_groups': [dict(o1.param_groups[0], params=[0])]}
    w2 = torch.nn.Parameter(w.detach().clone())
    o2 = fo.Fp8AdamW([w2], lr=1e-2, seed=2); o2.load_state_dict(sd)
    st = o2.state[w2]
    assert st['m_s'].dtype == torch.float32 and st['m_q'].dtype == torch.uint8 and st['step'] == 3
    torch.manual_seed(8); w.grad = torch.randn_like(w); w2.grad = w.grad.clone()
    torch.manual_seed(50); o1.step(); torch.manual_seed(50); o2.step()
    assert torch.equal(w.data, w2.data)
    print('ok FP8 optimizer: unbiased rounding, slow-changing v is not frozen, tiny model %.2f -> %.2f vs AdamW %.2f -> %.2f, state %.2fx smaller than float32, checkpoint round trip exact'
          % (b[0], b[-1], a[0], a[-1], full / held))


def test_training_script_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / 'd.jsonl'
        text = ('the cat sat on the mat. ' * 40 + '\n') * 30
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n')
        subprocess.run([sys.executable, 'prepare_tokens.py', '--input', str(src), '--out', str(tmp / 'data'), '--tokenizer', 'byte'], cwd=H, capture_output=True, check=True)
        model = {'vocab_size': 'auto', 'd_model': 64, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 4, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32,
                 'attn_fp8_real': True, 'expert_fp8_real': True, 'fp8_scaling': 'delayed', 'fp8_history': 8, 'fp8_a2a': True}
        c = {'status': 'runnable', 'data_dir': str(tmp / 'data'), 'output_dir': str(tmp / 'o'), 'model': model, 'seq_len': 32, 'micro_batch_size': 2, 'grad_accum': 1,
             'max_steps': 24, 'lr': 0.003, 'warmup_steps': 4, 'log_every': 4, 'save_every': 12, 'eval_every': 0, 'bf16': False, 'seed': 3, 'optimizer': 'adamw_fp8', 'keep_checkpoints': 2}
        (tmp / 'c.yaml').write_text(yaml.safe_dump(c))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        r = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml')], cwd=H, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        assert 'expert_fp8_real=True' in r.stdout
        rows = [json.loads(l) for l in open(tmp / 'o/train_log.jsonl') if '"loss"' in l or '"ce"' in l]
        key = 'loss' if 'loss' in rows[0] else 'ce'
        assert rows[-1][key] < rows[0][key] * 0.85, rows
        c['max_steps'] = 36
        (tmp / 'c.yaml').write_text(yaml.safe_dump(c))
        r2 = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml'), '--resume'], cwd=H, capture_output=True, text=True, env=env)
        assert r2.returncode == 0 and 'resumed from step 24' in r2.stdout, r2.stdout[-1500:] + r2.stderr[-2000:]
        ck = torch.load(sorted((tmp / 'o').glob('step_*'))[-1] / 'rank0.pt', weights_only=False)
        assert any('scaler.hist' in k for k in ck['model']) and any(v.get('m_q') is not None for v in ck['opt']['state'].values())
        # refusals
        bad = dict(c, max_steps=4, model=dict(model, d_model=48, n_heads=4, n_kv_heads=2), output_dir=str(tmp / 'o2'))        # head_dim 12: k is 24 wide
        (tmp / 'b.yaml').write_text(yaml.safe_dump(bad))
        r3 = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'b.yaml')], cwd=H, capture_output=True, text=True, env=env)
        assert r3.returncode != 0 and 'multiples of 16' in r3.stderr, r3.stderr[-800:]
        worse = dict(c, optimizer='sgd', output_dir=str(tmp / 'o3'))
        (tmp / 'w.yaml').write_text(yaml.safe_dump(worse))
        r4 = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'w.yaml')], cwd=H, capture_output=True, text=True, env=env)
        assert r4.returncode != 0 and "optimizer must be" in (r4.stdout + r4.stderr)
    print('ok train_moe_scratch.py with FP8 attention, FP8 experts, delayed scaling, FP8 all-to-all (single process: no exchange happens) and the FP8 optimizer: trains, saves scale histories and optimizer state, resumes; odd sizes and unknown optimizer refused')


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_delayed_scaling()
    test_fp8_linear_layer()
    test_attention_fp8_trains()
    test_fp8_all_to_all()
    test_fp8_optimizer()
    test_training_script_end_to_end()
    print('ALL PASS')
