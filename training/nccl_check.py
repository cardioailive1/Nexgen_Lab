"""Rung 2 of the scale ladder: does the communication that expert-parallel training depends on work on THIS cluster, and how fast is it?
Run it with the same launcher and the same number of processes as the training run:

  torchrun --nproc_per_node 8 nccl_check.py --out results/nccl_8gpu.json            (one node)
  bash launch_moe.sh ... is for training; for this check use:  NCCL_CHECK=1 bash launch_nccl_check.sh results/nccl.json

Checks (any failure makes `passed` false and the exit code non-zero):
  1. all_reduce gives the right sum.
  2. all_to_all_single moves each piece to the right rank (this is the expert dispatch).
  3. A tiny expert-parallel model, given the SAME input on every rank, must produce the SAME loss on every rank. If the dispatch or combine
     were wrong, ranks would disagree. Gradients must be finite.
  4. Speed: bus bandwidth of all_reduce and all_to_all on a large buffer (GB/s). The numbers are reported, not judged here: compare them with
     your hardware's spec before starting a long run.
Works with gloo on CPU (used by the tests); the numbers only mean something on GPUs with NCCL.
"""
import argparse
import json
import os
import time

import torch
import torch.distributed as dist

from moe_model import MoEConfig, MoETransformer, sync_gradients


def timed(fn, iters, device):
    fn()
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        fn()
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    return (time.time() - t) / iters


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mb', type=int, default=0, help='buffer size in MB for the speed test (default 512 on GPU, 4 on CPU)')
    ap.add_argument('--iters', type=int, default=10)
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    world, rank, local = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
    device = a.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda':
        torch.cuda.set_device(local)
        device = f'cuda:{local}'
    if world > 1:
        dist.init_process_group('nccl' if device.startswith('cuda') else 'gloo')
    res = {'world_size': world, 'backend': dist.get_backend() if world > 1 else 'none', 'device': 'cuda' if device.startswith('cuda') else 'cpu',
           'gpu': torch.cuda.get_device_name(local) if device.startswith('cuda') else None, 'torch': torch.__version__}
    ok = {}

    # 1. all_reduce
    x = torch.full((1024,), float(rank + 1), device=device)
    if world > 1:
        dist.all_reduce(x)
    ok['all_reduce_correct'] = bool(torch.all(x == world * (world + 1) / 2))

    # 2. all_to_all_single: chunk j of rank r holds r*1000+j; rank r must receive chunk r from every source s = s*1000+r
    k = 64
    src = torch.cat([torch.full((k,), float(rank * 1000 + j), device=device) for j in range(world)])
    dst = torch.empty_like(src)
    if world > 1:
        dist.all_to_all_single(dst, src)
    else:
        dst = src.clone()
    want = torch.cat([torch.full((k,), float(s * 1000 + rank), device=device) for s in range(world)])
    ok['all_to_all_correct'] = bool(torch.equal(dst, want))

    # 3. expert-parallel model: same input everywhere -> same loss everywhere
    mc = MoEConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=world * 2, top_k=2, expert_dim=16, max_seq_len=16)
    torch.manual_seed(0)
    model = MoETransformer(mc, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD if world > 1 else None).to(device)
    g = torch.Generator().manual_seed(100 + rank)
    for p in model.expert_params():
        p.data.normal_(0.0, mc.init_std, generator=g)                       # experts differ per rank, as in training
    ids = torch.randint(0, 64, (4, 16), generator=torch.Generator().manual_seed(7)).to(device)
    _, loss, _ = model(ids, ids.roll(-1, 1))
    loss.backward()
    sync_gradients(model, world)
    losses = [torch.zeros(1, device=device) for _ in range(world)]
    mine = loss.detach().reshape(1)
    if world > 1:
        dist.all_gather(losses, mine)
    else:
        losses = [mine]
    ls = [float(l) for l in losses]
    finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    ok['dispatch_consistent'] = bool(max(ls) - min(ls) < 1e-4 * max(1.0, abs(ls[0])))
    ok['gradients_finite'] = bool(finite and all(map(lambda v: v == v, ls)))
    res['loss_per_rank'] = [round(v, 6) for v in ls]

    # 4. speed
    mb = a.mb or (512 if device.startswith('cuda') else 4)
    n = mb * 1024 * 1024 // 4 // max(1, world) * max(1, world)
    buf = torch.ones(n, device=device)
    out = torch.empty_like(buf)
    if world > 1:
        t_ar = timed(lambda: dist.all_reduce(buf), a.iters, device)
        t_a2a = timed(lambda: dist.all_to_all_single(out, buf), a.iters, device)
        byt = n * 4
        res['all_reduce_busbw_gbps'] = round(2 * (world - 1) / world * byt / t_ar / 1e9, 2)
        res['all_to_all_busbw_gbps'] = round((world - 1) / world * byt / t_a2a / 1e9, 2)
        res['buffer_mb'] = mb
    res.update(ok)
    res['passed'] = all(ok.values())
    if rank == 0:
        os_dir = os.path.dirname(os.path.abspath(a.out))
        os.makedirs(os_dir, exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=2)
        print(json.dumps(res))
    if world > 1:
        dist.barrier(); dist.destroy_process_group()
    if not res['passed']:
        raise SystemExit(f'FAILED: {[k for k, v in ok.items() if not v]}')


if __name__ == '__main__':
    main()
