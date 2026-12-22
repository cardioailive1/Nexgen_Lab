"""CPU tests for the memory and speed features: activation checkpointing, batched experts, FSDP-sharded dense weights,
and the global gradient clip. Each must give the SAME loss and gradients as the plain model. Run: python3 test_moe_scale.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''      # these are CPU tests (gloo, 2 processes): on a GPU machine hide the GPU so FSDP does not put both processes on cuda:0
import os
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mm_data import collate
from moe_model import MoEConfig, MoETransformer, sync_gradients, shard_dense_weights, clip_global_grad_norm
from test_moe_multimodal import MM, example


def make(**kw):
    return MoEConfig(**dict(MM, **kw))


def batch(cfg, seed=3):
    rng = np.random.default_rng(seed)
    return collate([example('eyes', 1, rng), example('ears', 2, rng), example('voice', 3, rng)], cfg)


def test_single_process():
    base = make()
    torch.manual_seed(0)
    ref = MoETransformer(base)
    state = {k: v.clone() for k, v in ref.state_dict().items()}
    ids, tg, media = batch(base)
    _, l0, _ = ref(ids, tg, media)
    l0.backward()
    for kw in (dict(activation_checkpointing=True), dict(expert_impl='batched'), dict(activation_checkpointing=True, expert_impl='batched')):
        m = MoETransformer(make(**kw))
        m.load_state_dict(state)
        m.train()
        _, l, _ = m(ids, tg, media)
        l.backward()
        err = max(float((p.grad - dict(ref.named_parameters())[n].grad).abs().max()) for n, p in m.named_parameters())
        assert abs(float(l) - float(l0)) < 1e-5 and err < 1e-4, (kw, float(l), float(l0), err)
        print('ok single process, %s: same loss and gradients (max difference %.1e)' % (kw, err))


def test_clip():
    cfg = make()
    m = MoETransformer(cfg)
    ids, tg, media = batch(cfg)
    m(ids, tg, media)[1].backward()
    n0 = float(torch.sqrt(sum(p.grad.float().pow(2).sum() for p in m.parameters())))
    n = float(clip_global_grad_norm(m, n0 / 2, 1))
    n1 = float(torch.sqrt(sum(p.grad.float().pow(2).sum() for p in m.parameters())))
    assert abs(n - n0) < 1e-4 * n0 and abs(n1 - n0 / 2) < 1e-3 * n0, (n, n0, n1)
    print('ok global gradient clip: norm %.3f clipped to %.3f' % (n, n1))


def _worker(rank, world, rp):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29561')
    dist.init_process_group('gloo', rank=rank, world_size=world)
    base = make()
    torch.manual_seed(5)
    full = MoETransformer(base)
    state = {k: v.clone() for k, v in full.state_dict().items()}
    batches = [batch(base, 10 + r) for r in range(world)]
    full.zero_grad()
    refl = []
    for r in range(world):
        i2, t2, m2 = batches[r]
        _, l, _ = full(i2, t2, m2)
        (l / world).backward()
        refl.append(float(l.detach()))
    lo, hi = rank * (base.n_experts // world), (rank + 1) * (base.n_experts // world)
    res = {}
    for name, kw, shard in (('batched + checkpointing', dict(expert_impl='batched', activation_checkpointing=True), False),
                            ('FSDP dense + batched + checkpointing', dict(expert_impl='batched', activation_checkpointing=True), True)):
        cfg = make(**kw)
        ep = MoETransformer(cfg, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD)
        ep.load_full_state(state)
        if shard:
            shard_dense_weights(ep)
        ep.train()
        ids, tg, media = batches[rank]
        _, loss, _ = ep(ids, tg, media)
        loss.backward()
        sync_gradients(ep, world, dense_sharded=shard)
        own = dict(ep.named_parameters())
        err, worst = 0.0, []
        for n, p in full.named_parameters():
            g = own[n].grad
            g = g.full_tensor() if hasattr(g, 'full_tensor') else g
            want = p.grad[lo:hi] if '.experts.' in n else p.grad
            d = float((want - g).abs().max())
            err = max(err, d)
            worst.append((d, n))
        shapes_ok = True
        if shard:
            tot = sum(p.to_local().numel() for n, p in own.items() if hasattr(p, 'to_local'))
            full_dense = sum(p.numel() for n, p in full.named_parameters() if '.experts.' not in n)
            shapes_ok = tot < full_dense * 0.6                       # each rank holds about half of the dense weights
        # clipping with sharded pieces equals clipping the full model
        gn = float(clip_global_grad_norm(ep, 1e9, world))
        if err > 1e-4 and rank == 0:
            print('WORST', name, sorted(worst, reverse=True)[:8], flush=True)
        res[name] = (err, float(loss.detach()), refl[rank], gn, shapes_ok)
    ref_norm = float(torch.sqrt(sum(p.grad.float().pow(2).sum() for p in full.parameters())))
    torch.save({'res': res, 'ref_norm': ref_norm}, f'{rp}.{rank}')
    dist.destroy_process_group()


def test_two_process():
    with tempfile.TemporaryDirectory() as tmp:
        rp = os.path.join(tmp, 'r')
        mp.spawn(_worker, args=(2, rp), nprocs=2, join=True)
        for r in range(2):
            x = torch.load(f'{rp}.{r}', weights_only=False)
            for name, (err, loss, ref, gn, ok) in x['res'].items():
                assert err < 1e-4 and abs(loss - ref) < 1e-5 and ok, (name, err, loss, ref, ok)
                assert abs(gn - x['ref_norm']) < 1e-4 * x['ref_norm'], (name, gn, x['ref_norm'])
                print('ok 2 processes, %s, rank %d: loss %.6f vs %.6f, max gradient difference %.1e, global grad norm %.4f vs %.4f' % (name, r, loss, ref, err, gn, x['ref_norm']))


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_single_process()
    test_clip()
    test_two_process()
    print('moe scale tests passed')
