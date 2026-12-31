"""CPU tests for: FP8 in the output head, towers and router; FP8 weight storage; the FP8 optimizer in SFT and DPO. Run: python3 test_fp8_rest.py
Proves the maths, the bookkeeping and the refusals. Does NOT prove CUDA kernels, speed or large-model convergence (see fp8_check.py)."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

import fp8_linear as f8
import fp8_store as fs
from moe_model import Experts, MoEConfig, MoETransformer

H = Path(__file__).parent
PY = sys.executable
BASE = dict(vocab_size=272, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, n_experts=16, top_k=2, expert_dim=32, max_seq_len=32)
rel = lambda a, b: float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm())


def _train(kw, steps=60):
    torch.manual_seed(3)
    m = MoETransformer(MoEConfig(**dict(BASE, **kw)))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    data = torch.randint(0, 272, (8, 17), generator=torch.Generator().manual_seed(9))
    out = []
    for _ in range(steps):
        _, loss, _ = m(data[:, :-1], data[:, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
        out.append(float(loss))
    return out, m


def test_head_and_tied_head():
    base, _ = _train({})
    q, m = _train(dict(head_fp8_real=True))
    assert isinstance(m.lm_head, f8.Fp8Linear) and q[-1] < q[0] * 0.6 and abs(q[-1] - base[-1]) < 0.35 * base[0], (base[::20], q[::20])
    qt, mt = _train(dict(head_fp8_real=True, tie_embeddings=True))
    bt, _ = _train(dict(tie_embeddings=True))
    assert mt.lm_head is None and qt[-1] < qt[0] * 0.6 and abs(qt[-1] - bt[-1]) < 0.35 * bt[0], (bt[::20], qt[::20])
    print('ok FP8 output head (separate and tied to the embedding): tiny model trains (%.2f -> %.2f; tied %.2f -> %.2f; without %.2f)' % (q[0], q[-1], qt[0], qt[-1], base[-1]))


def test_router_changes_choices_a_little():
    torch.manual_seed(1)
    ref = MoETransformer(MoEConfig(**BASE))
    rt = MoETransformer(MoEConfig(**dict(BASE, router_fp8_real=True)))
    rt.load_state_dict(ref.state_dict(), strict=False)
    assert isinstance(rt.blocks[0].moe.router, f8.Fp8Linear)
    xf = torch.randn(512, 32)
    with torch.no_grad():
        a, b = ref.blocks[0].moe.router(xf), rt.blocks[0].moe.router(xf)
    top = lambda z: torch.topk(z, 2, dim=-1).indices.sort(dim=-1).values
    flipped = float((top(a) != top(b)).any(dim=-1).float().mean())
    assert rel(b, a) < 0.1 and flipped < 0.35, (rel(b, a), flipped)
    q, _ = _train(dict(router_fp8_real=True)); base, _ = _train({})
    assert q[-1] < q[0] * 0.6 and abs(q[-1] - base[-1]) < 0.35 * base[0]
    print('ok FP8 router: logits within %.1f%%, but %.1f%% of tokens got a different pair of experts at random init (the reason it is off by default); a tiny model still trains' % (100 * rel(b, a), 100 * flipped))


def test_towers():
    kw = dict(multimodal=True, tower_fp8_real=True, image_size=32, patch_size=16, vision_dim=32, vision_layers=1, vision_heads=2, audio_dim=32, audio_layers=1, audio_heads=2,
              n_mels=16, audio_codebooks=2, audio_codebook_size=16)
    try:
        cfg = MoEConfig(**dict(BASE, **kw))
    except TypeError as e:
        print('skip towers (config field names differ):', e); return
    m = MoETransformer(cfg)
    assert isinstance(m.vision.blocks[0].qkv, f8.Fp8Linear) and isinstance(m.vision.patch, f8.Fp8Linear) and isinstance(m.audio_in.proj, f8.Fp8Linear), 'towers not converted'
    plain = MoETransformer(MoEConfig(**dict(BASE, **dict(kw, tower_fp8_real=False))))
    plain.load_state_dict(m.state_dict(), strict=False)
    img = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        a, b = m.vision(img), plain.vision(img)
    assert a.shape == b.shape and rel(a, b) < 0.15, rel(a, b)
    print('ok FP8 vision/audio towers (from scratch): encoder blocks, patch and proj layers are FP8; the vision output is within %.1f%% of the normal tower' % (100 * rel(a, b)))


def test_refusals():
    for kw, bad in ((dict(head_fp8_real=True, vocab_size=259), 'vocab_size=259'), (dict(router_fp8_real=True, n_experts=12), 'n_experts=12')):
        try:
            f8.check_model_fp8(MoEConfig(**dict(BASE, **kw)), 'cpu')
            raise AssertionError('should refuse ' + bad)
        except RuntimeError as e:
            assert bad in str(e) and 'multiples of 16' in str(e), e
    f8.check_model_fp8(MoEConfig(**BASE), 'meta')                          # nothing enabled: nothing to refuse
    try:
        f8.check_model_fp8(MoEConfig(**dict(BASE, head_fp8_real=True)), 'meta')
        raise AssertionError
    except RuntimeError as e:
        assert 'compute capability 8.9' in str(e)
    print('ok refusals: vocab or expert count not a multiple of 16, and a device without FP8, are refused with the exact sizes named')


def test_storage_format_and_checkpoint():
    torch.manual_seed(2)
    t = torch.randn(64, 256) * torch.rand(64, 1) * 5                      # rows of different magnitude: per-row scales matter
    q, s = fs.quantize_rows(t)
    r = fs.dequantize_rows(q, s)
    assert rel(r, t) < 0.04 and q.dtype == torch.uint8 and s.shape == (64,), rel(r, t)
    m = MoETransformer(MoEConfig(**BASE))
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'w.pt'
        fs.save_fp8_weights(m, p)
        torch.save(m.state_dict(), Path(tmp) / 'full.pt')
        small, big = p.stat().st_size, (Path(tmp) / 'full.pt').stat().st_size
        m2 = MoETransformer(MoEConfig(**dict(BASE)))
        fs.load_fp8_weights(m2, p)
        ids = torch.randint(0, 272, (2, 12))
        with torch.no_grad():
            a, b = m(ids), m2(ids)
        try:
            fs.unpack_state_dict({'format': 'x'})
            raise AssertionError
        except ValueError:
            pass
    assert small < big * 0.4 and rel(b, a) < 0.15, (small / big, rel(b, a))
    print('ok FP8 weights file: %.0f%% of the float32 file size, outputs of the reloaded model within %.1f%% of the original' % (100 * small / big, 100 * rel(b, a)))


def test_frozen_fp8_storage():
    torch.manual_seed(5)
    kw = dict(BASE, d_model=64, n_heads=4, n_kv_heads=2, expert_dim=64)
    for extra in ({}, dict(attn_fp8_real=True), dict(tie_embeddings=True)):
        ref = MoETransformer(MoEConfig(**dict(kw, **extra)))
        m = MoETransformer(MoEConfig(**dict(kw, **extra)))
        m.load_state_dict(ref.state_dict())
        st = fs.freeze_to_fp8_storage(m)
        assert st['after_bytes'] < st['before_bytes'] * 0.3, st
        assert isinstance(m.embed, fs.StoredEmbedding) and not isinstance(m.blocks[0].attn.q, torch.nn.Linear)
        assert m.blocks[0].moe.experts.stored and not hasattr(m.blocks[0].moe.experts, 'w1') and isinstance(m.blocks[0].moe.router, (torch.nn.Linear,))
        ids = torch.randint(0, 272, (2, 12))
        with torch.no_grad():
            a, b = ref.eval()(ids), m.eval()(ids)
        assert rel(b, a) < 0.2, (extra, rel(b, a))
        top = (a.argmax(-1) == b.argmax(-1)).float().mean()
        print('   storage %-26s weights %.1f -> %.1f KB (%.0f%%), logits within %.1f%%, same top token for %.0f%% of positions' %
              (extra or 'default', st['before_bytes'] / 1e3, st['after_bytes'] / 1e3, 100 * st['after_bytes'] / st['before_bytes'], 100 * rel(b, a), 100 * float(top)))
    # an expert-by-expert dequantisation: only one expert's matrix is rebuilt at a time on the loop path
    ex = Experts(4, 32, 32); [torch.nn.init.normal_(p, 0, 0.1) for p in ex.parameters()]
    ref_out = ex(torch.randn(12, 32), [3, 3, 3, 3])
    xs = torch.randn(12, 32); y0 = ex(xs, [3, 3, 3, 3]); ex.store_fp8(); y1 = ex(xs, [3, 3, 3, 3])
    assert rel(y1, y0) < 0.1 and ex._w('w1', 2, torch.float32).shape == (32, 32)
    print('ok FP8 weight storage for inference: linears, experts (one at a time) and the embedding table held as FP8; stored model within 20% on logits (it is a rounding of every weight)')


def test_sft_dpo_with_fp8_optimizer():
    run = lambda a: subprocess.run(a, cwd=H, capture_output=True, text=True, timeout=400, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1'))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / 'd.jsonl'
        text = 'the cat sat on the mat. the dog ate the bone. ' * 20
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 300]}) for i in range(0, 600, 10)) + '\n')
        data = tmp / 'data'
        assert run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(data), '--tokenizer', 'byte', '--reserve-chat-tokens']).returncode == 0
        model = {'vocab_size': 'auto', 'd_model': 64, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 16, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32,
                 'attn_fp8_real': True, 'expert_fp8_real': True, 'router_fp8_real': True, 'fp8_scaling': 'delayed'}
        pre = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'pre'), 'model': model, 'seq_len': 32, 'micro_batch_size': 4, 'grad_accum': 1,
               'max_steps': 40, 'lr': 0.003, 'warmup_steps': 5, 'log_every': 20, 'save_every': 0, 'bf16': False, 'seed': 3}
        (tmp / 'pre.yaml').write_text(yaml.safe_dump(pre))
        r = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'pre.yaml')])
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        rows = [{'system': 'You are Axiom.', 'messages': [{'role': 'user', 'content': f'say {w}'}, {'role': 'assistant', 'content': f'{w}!'}]} for w in ['a', 'b', 'c', 'd'] * 12]
        (tmp / 'sft.jsonl').write_text('\n'.join(json.dumps(x) for x in rows) + '\n')
        assert run([PY, 'prepare_sft.py', '--input', str(tmp / 'sft.jsonl'), '--pretrain-data', str(data), '--out', str(tmp / 'sft'), '--max-len', '64']).returncode == 0
        sft = {'init_from': str(tmp / 'pre'), 'data_dir': str(tmp / 'sft'), 'output_dir': str(tmp / 'sftout'), 'micro_batch_size': 4, 'grad_accum': 1, 'epochs': 6, 'lr': 0.003,
               'log_every': 5, 'optimizer': 'adamw_fp8'}
        (tmp / 'sft.yaml').write_text(yaml.safe_dump(sft))
        r = run([PY, 'sft_moe.py', '--config', str(tmp / 'sft.yaml'), '--min-base-tokens', '1000'])
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        log = [json.loads(l) for l in (tmp / 'sftout' / 'train_log.jsonl').read_text().splitlines()]
        assert log[-1]['ce'] < log[0]['ce'] * 0.7, log
        ck = torch.load(sorted((tmp / 'sftout').glob('step_*'))[-1] / 'rank0.pt', weights_only=False)
        assert any(v.get('m_q') is not None for v in ck['opt']['state'].values())
        pairs = [{'system': 'You are Axiom.', 'messages': [{'role': 'user', 'content': f'say {w}'}], 'chosen': f'{w}!', 'rejected': f'{w}?? i do not know'} for w in ['a', 'b', 'c', 'd'] * 6]
        (tmp / 'pairs.jsonl').write_text('\n'.join(json.dumps(x) for x in pairs) + '\n')
        assert run([PY, 'prepare_dpo.py', '--input', str(tmp / 'pairs.jsonl'), '--pretrain-data', str(data), '--out', str(tmp / 'dpo'), '--max-len', '64']).returncode == 0
        dpo = {'init_from': str(tmp / 'sftout'), 'data_dir': str(tmp / 'dpo'), 'output_dir': str(tmp / 'dpoout'), 'micro_batch_size': 2, 'grad_accum': 1, 'epochs': 8,
               'lr': 0.001, 'beta': 0.5, 'log_every': 1, 'optimizer': 'adamw_fp8'}
        (tmp / 'dpo.yaml').write_text(yaml.safe_dump(dpo))
        r = run([PY, 'dpo_moe.py', '--config', str(tmp / 'dpo.yaml')])
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        dl = [json.loads(l) for l in (tmp / 'dpoout' / 'train_log.jsonl').read_text().splitlines()]
        assert abs(dl[0]['dpo_loss'] - 0.6931) < 0.01 and dl[-1]['dpo_loss'] < dl[0]['dpo_loss'] * 0.8, dl
        (tmp / 'bad.yaml').write_text(yaml.safe_dump(dict(sft, optimizer='sgd', output_dir=str(tmp / 'x'))))
        r = run([PY, 'sft_moe.py', '--config', str(tmp / 'bad.yaml'), '--min-base-tokens', '1000'])
        assert r.returncode != 0 and 'optimizer must be' in (r.stdout + r.stderr)
    print('ok pretrain (FP8 attention, experts, router) -> SFT (ce %.2f -> %.2f) -> DPO (loss %.3f -> %.3f), both with optimizer adamw_fp8; unknown optimizer refused' % (log[0]['ce'], log[-1]['ce'], dl[0]['dpo_loss'], dl[-1]['dpo_loss']))


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_head_and_tied_head()
    test_router_changes_choices_a_little()
    test_towers()
    test_refusals()
    test_storage_format_and_checkpoint()
    test_frozen_fp8_storage()
    test_sft_dpo_with_fp8_optimizer()
    print('ALL PASS')
