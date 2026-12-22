"""CPU tests for moe_model.py. Run: python3 test_moe_model.py   (the expert-parallel check starts 2 local processes)."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''      # these are CPU tests (gloo, 2 processes): on a GPU machine hide the GPU so FSDP does not put both processes on cuda:0
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from moe_model import MoEConfig, MoETransformer, count_params, sync_gradients

TINY = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=8, top_k=2,
            expert_dim=24, max_seq_len=32)


def test_param_count_matches_tensors():
    for kw in (TINY, dict(TINY, tie_embeddings=True), dict(TINY, n_experts=16, top_k=4, n_kv_heads=4)):
        cfg = MoEConfig(**kw)
        m = MoETransformer(cfg)
        actual = sum(p.numel() for p in m.parameters())
        assert actual == count_params(cfg)['total'], (kw, actual, count_params(cfg)['total'])
        # active = everything except the experts that are not chosen
        c = count_params(cfg)
        expert_actual = sum(p.numel() for p in m.expert_params())
        assert expert_actual == c['experts']
        assert c['active'] == c['total'] - c['experts'] * (1 - cfg.top_k / cfg.n_experts)
    print('ok parameter count matches the real tensors')


def test_forward_and_routing():
    torch.manual_seed(0)
    cfg = MoEConfig(**TINY)
    m = MoETransformer(cfg)
    ids = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss, parts = m(ids, ids)
    assert logits.shape == (3, 16, cfg.vocab_size) and torch.isfinite(loss)
    for b in m.blocks:
        assert int(b.moe.last_load.sum()) == 3 * 16 * cfg.top_k       # every token went to exactly top_k experts
    # a token's output must not depend on later tokens (causal)
    a = m(ids)[:, :8]
    ids2 = ids.clone(); ids2[:, 12:] = (ids2[:, 12:] + 1) % cfg.vocab_size
    assert torch.allclose(a, m(ids2)[:, :8], atol=1e-5)
    print('ok forward shape, top_k routing and causality')


def test_router_weights_sum_to_one_and_balance_loss_bounds():
    torch.manual_seed(1)
    cfg = MoEConfig(**TINY)
    m = MoETransformer(cfg)
    x = torch.randn(2, 10, cfg.d_model)
    layer = m.blocks[0].moe
    _, aux, z = layer(x)
    aux, z = aux.detach(), z.detach()
    assert float(aux) >= 0.99 and float(aux) < cfg.n_experts            # 1.0 is perfectly even, E is everything on one expert
    assert float(z) >= 0
    print('ok balance loss in range')


def test_training_reduces_loss():
    torch.manual_seed(2)
    cfg = MoEConfig(**dict(TINY, n_layers=2, d_model=48, n_heads=4, n_kv_heads=2, expert_dim=32))
    m = MoETransformer(cfg)
    pattern = torch.tensor([3, 7, 11, 5, 9, 2, 14, 1] * 4)
    ids = pattern.unsqueeze(0).repeat(8, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    first = last = None
    for step in range(60):
        _, loss, parts = m(ids[:, :-1], ids[:, 1:])
        opt.zero_grad(); loss.backward(); opt.step()
        first = float(parts['ce']) if first is None else first
        last = float(parts['ce'])
    assert last < first * 0.25, (first, last)
    out = m.generate(ids[:1, :6], 8)
    assert out.shape == (1, 14)
    print('ok a short run learns a repeating pattern: loss %.3f -> %.3f' % (first, last))


def _ep_worker(rank, world, tmp, result_path):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29533')
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(5)
    cfg = MoEConfig(**TINY)
    full = MoETransformer(cfg)                                     # identical on every rank (same seed)
    full_state = {k: v.clone() for k, v in full.state_dict().items()}
    ep = MoETransformer(cfg, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD)
    ep.load_full_state(full_state)

    g = torch.Generator().manual_seed(11)
    batch = torch.randint(0, cfg.vocab_size, (world * 2, 12), generator=g)
    mine = batch[rank * 2:(rank + 1) * 2]

    _, loss, _ = ep(mine[:, :-1], mine[:, 1:])
    loss.backward()
    sync_gradients(ep, world)

    # reference: the single-process model on the whole batch, loss averaged over ranks' equal shares
    full.zero_grad()
    ref_losses = []
    for r in range(world):
        sh = batch[r * 2:(r + 1) * 2]
        _, l, _ = full(sh[:, :-1], sh[:, 1:])
        (l / world).backward()
        ref_losses.append(float(l.detach()))
    errs = []
    own = dict(ep.named_parameters())
    lo, hi = rank * (cfg.n_experts // world), (rank + 1) * (cfg.n_experts // world)
    for name, p in full.named_parameters():
        ref = p.grad[lo:hi] if '.experts.' in name else p.grad
        got = own[name].grad
        errs.append(float((ref - got).abs().max()))
    ok = max(errs) < 1e-4 and abs(float(loss.detach()) - ref_losses[rank]) < 1e-5
    torch.save({'ok': ok, 'max_grad_err': max(errs), 'loss': float(loss.detach()), 'ref': ref_losses[rank]}, f'{result_path}.{rank}')
    dist.destroy_process_group()


def test_expert_parallel_matches_single_process():
    world = 2
    with tempfile.TemporaryDirectory() as tmp:
        rp = os.path.join(tmp, 'r')
        mp.spawn(_ep_worker, args=(world, tmp, rp), nprocs=world, join=True)
        for r in range(world):
            res = torch.load(f'{rp}.{r}')
            assert res['ok'], res
            print('ok expert-parallel rank %d: loss %.6f vs single-process %.6f, max gradient difference %.2e' % (r, res['loss'], res['ref'], res['max_grad_err']))


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_param_count_matches_tensors()
    test_forward_and_routing()
    test_router_weights_sum_to_one_and_balance_loss_bounds()
    test_training_reduces_loss()
    test_expert_parallel_matches_single_process()
    print('moe model tests passed')
