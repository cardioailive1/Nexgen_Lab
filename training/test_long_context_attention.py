"""CPU tests for the long-context attention options in moe_model.py: blocked sliding-window kernel, compressed-KV (MLA), context parallelism.
Run: python3 test_long_context_attention.py   (the context-parallel check starts 2 local processes)."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from moe_model import MoEConfig, MoETransformer, count_params, blocked_local_attention, kv_cache_gb

TINY = dict(vocab_size=64, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2, n_experts=8, top_k=2, expert_dim=24, max_seq_len=64)


def full_mask_attention(q, k, v, W):
    T = q.shape[2]
    i = torch.arange(T)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=(i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < W))


def test_blocked_kernel_matches_mask():
    torch.manual_seed(0)
    for T, W in ((10, 4), (16, 4), (17, 4), (33, 8), (5, 8), (64, 16), (7, 1)):
        q, k, v = torch.randn(2, 3, T, 6), torch.randn(2, 3, T, 6), torch.randn(2, 3, T, 5)      # value width differs from key width, as in MLA
        a, b = blocked_local_attention(q, k, v, W), full_mask_attention(q, k, v, W)
        assert a.shape == b.shape and torch.allclose(a, b, atol=1e-5), (T, W, (a - b).abs().max())
    q, k, v = [torch.randn(1, 2, 20, 4, requires_grad=True) for _ in range(3)]
    blocked_local_attention(q, k, v, 6).pow(2).sum().backward()
    g1 = [t.grad.clone() for t in (q, k, v)]
    for t in (q, k, v):
        t.grad = None
    full_mask_attention(q, k, v, 6).pow(2).sum().backward()
    assert all(torch.allclose(a, t.grad, atol=1e-5) for a, t in zip(g1, (q, k, v)))
    print('ok blocked sliding-window kernel gives the same outputs and gradients as the full mask')


def test_blocked_in_model():
    torch.manual_seed(0)
    kw = dict(TINY, attn_window=4, global_every=2)
    a, b = MoETransformer(MoEConfig(**dict(kw, attn_impl='sdpa'))), MoETransformer(MoEConfig(**dict(kw, attn_impl='blocked')))
    b.load_state_dict(a.state_dict())
    a.eval(); b.eval()
    ids = torch.randint(0, 64, (2, 30))
    with torch.no_grad():
        assert torch.allclose(a(ids), b(ids), atol=1e-4)
    try:
        MoETransformer(MoEConfig(**dict(kw, attn_impl='flash')))(ids)       # no GPU / no flash_attn here: must run (falls back off-GPU), never crash
    except RuntimeError as e:
        assert 'flash_attn' in str(e)
    print('ok blocked kernel inside the model matches the masked version')


def test_mla():
    torch.manual_seed(0)
    for kw in (dict(TINY, attn_type='mla'), dict(TINY, attn_type='mla', tie_embeddings=True, kv_lora_rank=16, mla_rope_dim=4), dict(TINY, attn_type='mla', attn_window=4, global_every=2)):
        cfg = MoEConfig(**kw)
        m = MoETransformer(cfg)
        assert sum(p.numel() for p in m.parameters()) == count_params(cfg)['total'], kw
    cfg = MoEConfig(**dict(TINY, attn_type='mla'))
    assert cfg.kv_lora_rank == 4 * cfg.head_dim and cfg.mla_rope_dim == cfg.head_dim // 2
    m = MoETransformer(cfg).eval()
    a = torch.randint(0, 64, (1, 12)); b = a.clone(); b[0, 8] = (b[0, 8] + 1) % 64
    with torch.no_grad():
        assert torch.allclose(m(a)[:, :8], m(b)[:, :8], atol=1e-6) and not torch.allclose(m(a)[:, 8:], m(b)[:, 8:], atol=1e-6)    # causal
    # windowed MLA: the blocked kernel and the full mask agree
    w1 = MoETransformer(MoEConfig(**dict(TINY, attn_type='mla', attn_window=4, global_every=99, attn_impl='sdpa')))
    w2 = MoETransformer(MoEConfig(**dict(TINY, attn_type='mla', attn_window=4, global_every=99, attn_impl='blocked')))
    w2.load_state_dict(w1.state_dict()); w1.eval(); w2.eval()
    ids = torch.randint(0, 64, (2, 25))
    with torch.no_grad():
        assert torch.allclose(w1(ids), w2(ids), atol=1e-4)
    # it learns
    t = MoETransformer(MoEConfig(**dict(TINY, attn_type='mla', n_layers=2)))
    opt = torch.optim.AdamW(t.parameters(), lr=3e-3)
    seq = torch.arange(16).repeat(4, 2)[:, :32] % 64
    first = None
    for _ in range(60):
        _, loss, _ = t(seq[:, :-1], seq[:, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
        first = first or float(loss.detach())
    assert float(loss) < 0.5 * first, (first, float(loss))
    # cache: smaller than grouped-query attention at the sizes it is meant for
    big = dict(d_model=4096, n_layers=96, n_heads=32, n_kv_heads=8, n_experts=512, top_k=8, expert_dim=1152)
    gqa, mla = kv_cache_gb(MoEConfig(**big), 1_000_000), kv_cache_gb(MoEConfig(**big, attn_type='mla'), 1_000_000)      # 512-wide latent + 64 rope per token
    assert abs(mla - 96 * (512 + 64) * 2 * 1e6 / 1e9) < 1e-6 and 3.5 < gqa / mla < 3.6, (gqa, mla)
    print('ok MLA: parameter count matches, causal, windowed kernels agree, learns; cache is %.1fx smaller than GQA at the Apex sizes' % (gqa / mla))


def _cp_worker(rank, world, tmp, out):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29561')
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.set_num_threads(1)
    res = {}
    for name, kw in (('gqa full', dict(TINY)), ('gqa hybrid', dict(TINY, attn_window=5, global_every=2)),
                     ('mla hybrid', dict(TINY, attn_type='mla', attn_window=5, global_every=2))):
        torch.manual_seed(0)
        cfg = MoEConfig(**kw)
        ref, cpm = MoETransformer(cfg), MoETransformer(cfg)
        cpm.load_state_dict(ref.state_dict())
        ids = torch.randint(0, 64, (2, 24))
        T = ids.shape[1] // world
        ref_logits = ref(ids)
        ref_logits.pow(2).sum().backward()
        cpm.set_context_parallel(dist.group.WORLD)
        mine = cpm(ids[:, rank * T:(rank + 1) * T])
        mine.pow(2).sum().backward()
        fwd = float((mine.detach() - ref_logits.detach()[:, rank * T:(rank + 1) * T]).abs().max())
        gerr = 0.0
        for (n, p), (_, q) in zip(cpm.named_parameters(), ref.named_parameters()):
            g = p.grad.clone() if p.grad is not None else torch.zeros_like(p)
            dist.all_reduce(g)                                                  # weights are replicated: sum the pieces' gradients
            gerr = max(gerr, float((g - (q.grad if q.grad is not None else 0)).abs().max()))
        res[name] = (fwd, gerr)
    torch.save(res, f'{out}.{rank}')
    dist.destroy_process_group()


def test_context_parallel():
    with tempfile.TemporaryDirectory() as tmp:
        rp = os.path.join(tmp, 'r')
        mp.spawn(_cp_worker, args=(2, tmp, rp), nprocs=2, join=True)
        for r in range(2):
            for name, (fwd, gerr) in torch.load(f'{rp}.{r}').items():
                assert fwd < 1e-4 and gerr < 1e-3, (r, name, fwd, gerr)
                print('ok context parallel rank %d, %s: output difference %.1e, summed-gradient difference %.1e (vs one process, whole sequence)' % (r, name, fwd, gerr))


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_blocked_kernel_matches_mask()
    test_blocked_in_model()
    test_mla()
    test_context_parallel()
    print('long-context attention tests passed')
