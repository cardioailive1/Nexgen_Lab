"""CPU test of pipeline parallelism (gloo): a model cut into 2 and 3 stages gives the SAME loss and the SAME gradients as the unsplit model.
Run: python3 test_pipeline_moe.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from moe_model import MoEConfig, MoETransformer
from pipeline_moe import Pipeline, split_layers, bubble_fraction

CFG = dict(vocab_size=64, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2, n_experts=4, top_k=2, expert_dim=16, max_seq_len=16, aux_loss_coef=0.01, z_loss_coef=0.001, attn_window=4, global_every=2)


def worker(rank, world, pp, port, tmp, ret):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=world)
    mc = MoEConfig(**CFG)
    torch.manual_seed(0)
    full = MoETransformer(mc)                                   # reference: the whole model, one process, same weights on every rank
    g = torch.Generator().manual_seed(5)
    mbs = [torch.randint(0, 64, (2, 9), generator=g) for _ in range(3)]
    ref_loss = 0.0
    for t in mbs:
        _, loss, _ = full(t[:, :-1], t[:, 1:])
        (loss / len(mbs)).backward()
        ref_loss += float(loss) / len(mbs)
    ref_ce = 0.0
    with torch.no_grad():
        for t in mbs:
            ref_ce += float(full(t[:, :-1], t[:, 1:])[2]['ce']) / len(mbs)
    pipe = Pipeline(mc, pp, world, rank)
    # copy the reference weights into this stage (names are shifted by the first layer index)
    lo, hi = pipe.ranges[pipe.stage]
    fsd = dict(full.named_parameters())
    n_copied = 0
    with torch.no_grad():
        for name, p in pipe.model.named_parameters():
            gname = name
            if name.startswith('blocks.'):
                parts = name.split('.')
                gname = '.'.join(['blocks', str(int(parts[1]) + lo)] + parts[2:])
            p.copy_(fsd[gname]); n_copied += 1
    assert n_copied == len(list(pipe.model.parameters()))
    batches = [(t[:, :-1] if pipe.first else None, t[:, 1:] if pipe.last else None) for t in mbs]
    ce = pipe.run_step(batches, (2, 8))
    # gradients must equal the reference's (with a stage-local aux/z term the same as in the whole model)
    worst = 0.0
    for name, p in pipe.model.named_parameters():
        gname = name
        if name.startswith('blocks.'):
            parts = name.split('.'); gname = '.'.join(['blocks', str(int(parts[1]) + lo)] + parts[2:])
        worst = max(worst, float((p.grad - fsd[gname].grad).abs().max()))
    ev = pipe.eval_batches(batches, (2, 8))
    if rank == world - 1:
        ret.put({'ce': ce, 'ref_ce': ref_ce, 'train_total_ref': ref_loss})
    ret.put({'rank': rank, 'worst_grad_diff': worst, 'eval': ev, 'ref_eval': ref_ce})
    dist.barrier(); dist.destroy_process_group()


def run(world, pp, port):
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, world, pp, port, None, q)) for r in range(world)]
    [p.start() for p in ps]
    out = [q.get(timeout=240) for _ in range(world + 1)]
    [p.join(60) for p in ps]
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    return out


def main():
    assert split_layers(10, 3) == [(0, 4), (4, 7), (7, 10)] and split_layers(8, 2, [3, 5]) == [(0, 3), (3, 8)]
    assert abs(bubble_fraction(4, 12) - 3 / 15) < 1e-9
    for world, pp, port in ((2, 2, 29601), (3, 3, 29602)):
        out = run(world, pp, port)
        last = [o for o in out if 'ref_ce' in o][0]
        diffs = [o for o in out if 'rank' in o]
        assert abs(last['ce'] - last['ref_ce']) < 1e-4, last
        assert max(o['worst_grad_diff'] for o in diffs) < 1e-5, diffs
        assert all(abs(o['eval'] - o['ref_eval']) < 1e-4 for o in diffs), diffs
        print(f'ok {pp} stages: CE {last["ce"]:.5f} vs unsplit {last["ref_ce"]:.5f}, max gradient difference {max(o["worst_grad_diff"] for o in diffs):.1e}, eval matches on every rank')
    print('ALL PASS')


if __name__ == '__main__':
    main()
