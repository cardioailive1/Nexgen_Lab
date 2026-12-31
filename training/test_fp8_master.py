"""FP8 trainable master weights: gradient sink, stochastic-rounded optimizer, checkpoints, a tiny model trains, two processes keep replicas identical,
the training script runs and resumes. CPU only."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import torch, torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from moe_model import sync_gradients
from fp8_linear import Fp8Linear
from fp8_master import convert_to_master, master_params, Fp8MasterAdamW, check_optimizer, sink_weight
from fp8_store import dequantize_rows
from moe_model import MoEConfig, MoETransformer


def cfg(**kw):
    return MoEConfig(**dict(dict(vocab_size=64, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, n_experts=4, top_k=2, expert_dim=32, max_seq_len=24,
                                  attn_fp8_real=True, expert_fp8_real=True), **kw))


def test_gradient_matches():
    torch.manual_seed(0)
    lin = Fp8Linear(32, 48); x = torch.randn(10, 32)
    ref = Fp8Linear(32, 48); ref.load_state_dict(lin.state_dict())
    convert_to_master(nn.Sequential(lin))
    lin.weight.grad = None
    wq = dequantize_rows(lin.weight_q, lin.weight_s)
    ref.weight.data = wq.clone()
    y1 = lin(x); y1.square().sum().backward()
    y2 = ref(x); y2.square().sum().backward()
    assert torch.allclose(y1, y2, atol=1e-5)
    assert torch.allclose(lin.weight.grad, ref.weight.grad, atol=1e-4), (lin.weight.grad - ref.weight.grad).abs().max()
    g1 = lin.weight.grad.clone(); lin(x).square().sum().backward()
    assert torch.allclose(lin.weight.grad, 2 * g1, atol=1e-4), 'grads must accumulate across micro-batches'
    assert lin.weight.numel() == 32 * 48 and lin.weight.untyped_storage().nbytes() <= 8
    print('ok gradient sink: same output and weight gradient as a normal layer, accumulates, placeholder holds no data')


def test_stochastic_update_is_unbiased():
    torch.manual_seed(1)
    lin = Fp8Linear(16, 16); m = nn.Sequential(lin); convert_to_master(m)
    w0 = dequantize_rows(lin.weight_q, lin.weight_s).clone()
    opt = Fp8MasterAdamW(master_params(m), lr=1e-4, seed=3)
    # a tiny constant gradient: each step moves every value by ~lr, far below the FP8 spacing; round-to-nearest would never move
    for _ in range(300):
        lin.weight.grad = torch.ones(16, 16)
        opt.step()
    moved = (dequantize_rows(lin.weight_q, lin.weight_s) - w0)
    mean = moved.mean().item()
    assert -0.045 < mean < -0.015, mean                      # ~ -300 * 1e-4 = -0.03 on average
    print('ok stochastic rounding: updates far below the FP8 step still move the weights on average (%.4f vs -0.03)' % mean)


def test_trains_tiny_model():
    torch.manual_seed(0); m = MoETransformer(cfg()); convert_to_master(m)
    try: check_optimizer(torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))]), m); raise AssertionError
    except ValueError: pass
    assert len(master_params(m)) > 0
    opt = Fp8MasterAdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3, seed=1)
    check_optimizer(opt, m)
    ids = torch.randint(0, 64, (4, 20)); tg = ids.clone()
    q0 = m.blocks[0].attn.q.weight_q.clone(); e0 = m.blocks[0].moe.experts.w1_q.clone()
    first = last = None
    for i in range(40):
        _, loss, _ = m(ids, tg)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        first = first if first is not None else loss.item(); last = loss.item()
    assert last < first - 0.3, (first, last)
    assert not torch.equal(q0, m.blocks[0].attn.q.weight_q) and not torch.equal(e0, m.blocks[0].moe.experts.w1_q)
    print('ok tiny model trains with FP8 master weights in the attention and the experts: loss %.3f -> %.3f' % (first, last))
    return m


def test_checkpoint(m):
    sd = m.state_dict()
    assert not any(k.endswith(('attn.q.weight', 'experts.w1')) for k in sd) and any(k.endswith('experts.w1_q') for k in sd)
    torch.manual_seed(9); m2 = MoETransformer(cfg()); convert_to_master(m2); m2.load_state_dict(sd)
    ids = torch.randint(0, 64, (2, 12)); m.eval(); m2.eval()
    assert torch.allclose(m(ids)[0], m2(ids)[0], atol=1e-5)
    # a normal (non-FP8-master) checkpoint loads into a master model by quantising
    torch.manual_seed(2); plain = MoETransformer(cfg()); sdp = plain.state_dict()
    m3 = MoETransformer(cfg()); convert_to_master(m3); m3.load_state_dict(sdp)
    assert torch.allclose(m3(ids)[0], plain.eval()(ids)[0], atol=0.5)
    print('ok checkpoints: FP8 bytes+scales saved (no placeholder), round trip equal, a normal checkpoint is quantised on load')


def test_refusals():
    m = nn.Sequential(nn.Linear(16, 16))
    try: convert_to_master(m); raise AssertionError
    except ValueError: pass
    m = MoETransformer(cfg()); convert_to_master(m)
    try: m.blocks[0].moe.experts(torch.zeros(4, 32), [1, 1, 1, 1], impl='batched'); raise AssertionError
    except ValueError: pass
    print('ok refuses: nothing to convert, a non-loop expert impl')


def _worker(rank, world, rp):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29577')
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(1)
    m = MoETransformer(cfg(), ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD)
    g = torch.Generator().manual_seed(100 + rank)
    for p in m.expert_params():
        p.data.normal_(0.0, 0.02, generator=g)
    convert_to_master(m)
    opt = Fp8MasterAdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3, seed=5 + 31 * rank)
    opt.set_rank_local(m.expert_params())
    first = last = None
    for i in range(12):
        ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(rank))   # a fixed batch per rank: it can be memorised
        _, loss, _ = m(ids[:, :-1], ids[:, 1:])
        opt.zero_grad(set_to_none=True); loss.backward(); sync_gradients(m, world); opt.step()
        first = first if first is not None else float(loss.detach()); last = float(loss.detach())
    dense = torch.cat([mod.weight_q.flatten().float() for mod in m.modules() if hasattr(mod, 'weight_q')])
    torch.save({'dense': dense, 'first': first, 'last': last}, f'{rp}.{rank}')
    dist.barrier(); dist.destroy_process_group()


def test_two_processes():
    with tempfile.TemporaryDirectory() as tmp:
        rp = os.path.join(tmp, 'r')
        mp.spawn(_worker, args=(2, rp), nprocs=2, join=True)
        a, b = torch.load(rp + '.0'), torch.load(rp + '.1')
        assert torch.equal(a['dense'], b['dense']), 'the replicated FP8 weights drifted apart between ranks'
        assert a['last'] < a['first'], (a['first'], a['last'])
    print('ok two processes (expert parallel): replicated dense FP8 weights are bit-identical on both ranks after training (shared rounding noise), loss falls')


def test_training_script():
    H = Path(__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); src = tmp / 'd.jsonl'
        text = ('the cat sat on the mat. ' * 40 + '\n') * 30
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n')
        subprocess.run([sys.executable, 'prepare_tokens.py', '--input', str(src), '--out', str(tmp / 'data'), '--tokenizer', 'byte'], cwd=H, capture_output=True, check=True)
        model = {'vocab_size': 'auto', 'd_model': 64, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 4, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32,
                 'attn_fp8_real': True, 'expert_fp8_real': True, 'fp8_master_weights': True}
        c = {'status': 'runnable', 'data_dir': str(tmp / 'data'), 'output_dir': str(tmp / 'o'), 'model': model, 'seq_len': 32, 'micro_batch_size': 2, 'grad_accum': 1,
             'max_steps': 24, 'lr': 0.003, 'warmup_steps': 4, 'log_every': 4, 'save_every': 12, 'eval_every': 0, 'bf16': False, 'seed': 3, 'optimizer': 'adamw_fp8', 'keep_checkpoints': 2}
        (tmp / 'c.yaml').write_text(yaml.safe_dump(c))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        r = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml')], cwd=H, capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        rows = [json.loads(l) for l in open(tmp / 'o/train_log.jsonl') if '"loss"' in l or '"ce"' in l]
        key = 'loss' if 'loss' in rows[0] else 'ce'
        assert rows[-1][key] < rows[0][key] * 0.9, rows
        c['max_steps'] = 36; (tmp / 'c.yaml').write_text(yaml.safe_dump(c))
        r2 = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml'), '--resume'], cwd=H, capture_output=True, text=True, env=env)
        assert r2.returncode == 0 and 'resumed from step 24' in r2.stdout, r2.stdout[-1500:] + r2.stderr[-2000:]
        for bad, msg in ((dict(c, optimizer='adamw', output_dir=str(tmp / 'x1')), 'needs optimizer: adamw_fp8'),
                         (dict(c, model=dict(model, expert_impl='batched'), output_dir=str(tmp / 'x2')), 'loop only')):
            (tmp / 'b.yaml').write_text(yaml.safe_dump(bad))
            rb = subprocess.run([sys.executable, 'train_moe_scratch.py', '--config', str(tmp / 'b.yaml')], cwd=H, capture_output=True, text=True, env=env)
            assert rb.returncode != 0 and msg in (rb.stdout + rb.stderr), (rb.stdout + rb.stderr)[-600:]
    print('ok train_moe_scratch.py with fp8_master_weights: trains, resumes from a checkpoint; refuses a normal optimizer and a non-loop expert impl')


if __name__ == '__main__':
    test_gradient_matches(); test_stochastic_update_is_unbiased(); mm = test_trains_tiny_model(); test_checkpoint(mm); test_refusals(); test_two_processes(); test_training_script(); print('ALL PASS')
