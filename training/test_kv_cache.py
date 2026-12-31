"""KV cache: cached greedy generation equals recompute-everything generation; the FP8 cache stays close and is smaller. CPU only."""
import torch
from moe_model import MoEConfig, MoETransformer
from kv_cache import TokenStore


def mk(**kw):
    cfg = MoEConfig(vocab_size=64, d_model=32, n_layers=3, n_heads=4, n_kv_heads=2, n_experts=4, top_k=2, expert_dim=32, max_seq_len=48, **kw)
    torch.manual_seed(0)
    return MoETransformer(cfg)


def test_cached_equals_full():
    for kw in (dict(), dict(attn_window=4, global_every=2), dict(attn_type='mla', kv_lora_rank=16, mla_rope_dim=8)):
        m = mk(**kw); ids = torch.randint(0, 64, (2, 9))
        assert torch.equal(m.generate(ids, 12), m.generate_cached(ids, 12)), kw
    print('ok cached == full recompute (GQA, windowed, MLA)')


def test_fp8_cache():
    for kw in (dict(), dict(attn_type='mla', kv_lora_rank=16, mla_rope_dim=8)):
        m = mk(**kw); ids = torch.randint(0, 64, (2, 9))
        m.generate_cached(ids, 12); full = m.last_kv_bytes
        out = m.generate_cached(ids, 12, kv_fp8=True); small = m.last_kv_bytes
        ref = m.generate(ids, 12)
        assert small < full and (out == ref).float().mean() > 0.8, (kw, small, full)
        print('ok fp8 cache', kw, 'bytes %d vs %d (%.2fx)' % (small, full, small / full))
    s = TokenStore(1, 2, 8, 64, True, torch.float32, 'cpu'); x = torch.randn(1, 2, 5, 64); s.write(0, x)
    err = (s.read(5, torch.float32) - x).abs().max() / x.abs().max()
    assert err < 0.08, err
    s32 = TokenStore(1, 2, 8, 64, False, torch.bfloat16, 'cpu')
    assert s.nbytes(5) / s32.nbytes(5) < 0.55
    print('ok TokenStore round trip err %.3f' % err)


def test_limits():
    m = mk(); ids = torch.randint(0, 64, (1, 40))
    for bad in (lambda: m.generate_cached(ids, 20),):
        try: bad(); raise AssertionError('should refuse')
        except ValueError: pass
    s = TokenStore(1, 1, 4, 8, False, torch.float32, 'cpu')
    try: s.write(3, torch.zeros(1, 1, 2, 8)); raise AssertionError
    except ValueError: pass
    print('ok capacity refused, not cropped')


if __name__ == '__main__':
    test_cached_equals_full(); test_fp8_cache(); test_limits(); print('ALL PASS')
