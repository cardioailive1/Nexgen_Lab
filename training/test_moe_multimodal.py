"""CPU tests for the multimodal parts of moe_model.py: eyes, ears and voice. Run: python3 test_moe_multimodal.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''      # these are CPU tests (gloo, 2 processes): on a GPU machine hide the GPU so FSDP does not put both processes on cuda:0
import os
import tempfile

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mm_data import build_example, collate
from moe_model import MoEConfig, MoETransformer, count_params, sync_gradients

V = 72                                              # text ids 0..67, reserved media ids 68..71
MM = dict(vocab_size=V, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=8, top_k=2, expert_dim=32, max_seq_len=48,
          multimodal=True, image_size=16, patch_size=8, vision_dim=32, vision_layers=1, vision_heads=2,
          n_mels=8, audio_dim=32, audio_layers=1, audio_heads=2, audio_codebooks=2, audio_codebook_size=16)
CFG = MoEConfig(**MM)
ASK_IMG, ASK_AUD = 60, 61
N_FRAMES, FRAMES_IN = 5, 16


def image_of(c, rng):
    a = rng.integers(0, 40, (3, 16, 16)).astype(np.uint8)
    r, q = (c // 2) * 8, (c % 2) * 8
    a[:, r:r + 8, q:q + 8] += 180                   # class c = a bright quadrant
    return a


def mel_of(c, rng):
    m = rng.normal(0, 0.1, (8, FRAMES_IN)).astype(np.float32)
    m[2 * c:2 * c + 2] += 2.0                       # class c = energy in one band (a tone)
    return m


def speech_of(c):
    return np.array([[(c * 3 + i) % 16, (c + 2 * i) % 16] for i in range(N_FRAMES)])


def example(task, c, rng):
    if task == 'eyes':
        return build_example([{'kind': 'image', 'array': image_of(c, rng)}, {'kind': 'text', 'ids': [ASK_IMG], 'loss': False}, {'kind': 'text', 'ids': [10 + c], 'loss': True}], CFG)
    if task == 'ears':
        return build_example([{'kind': 'audio_in', 'mel': mel_of(c, rng)}, {'kind': 'text', 'ids': [ASK_AUD], 'loss': False}, {'kind': 'text', 'ids': [14 + c], 'loss': True}], CFG)
    return build_example([{'kind': 'text', 'ids': [20 + c], 'loss': False}, {'kind': 'audio_out', 'codes': speech_of(c), 'loss': True}], CFG)


def test_param_count():
    for kw in (MM, dict(MM, audio_codebooks=4, audio_codebook_size=32, image_size=32, vision_layers=2)):
        cfg = MoEConfig(**kw)
        m = MoETransformer(cfg)
        actual = sum(p.numel() for p in m.parameters())
        c = count_params(cfg)
        assert actual == c['total'], (actual, c['total'])
        assert c['vision'] > 0 and c['audio_in'] > 0 and c['audio_out'] > 0
    assert count_params(MoEConfig(**dict(MM, multimodal=False)))['total'] < count_params(CFG)['total']
    print('ok parameter count with eyes, ears and voice matches the real tensors')


def test_shapes_and_gradients():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = MoETransformer(CFG)
    ex = [example('eyes', 1, rng), example('ears', 2, rng), example('voice', 3, rng)]
    ids, tg, media = collate(ex, CFG)
    logits, loss, parts = m(ids, tg, media)
    assert logits.shape[:2] == ids.shape and torch.isfinite(loss) and float(parts['audio_ce']) > 0
    loss.backward()
    for name in ('vision', 'audio_in', 'audio_embed', 'audio_head'):
        gs = [p.grad for p in getattr(m, name).parameters()]
        assert all(g is not None for g in gs) and any(float(g.abs().sum()) > 0 for g in gs), name
    # wrong number of placeholders is caught with a clear message
    bad = ids.clone(); bad[bad == CFG.special['image']] = 5
    try:
        m(bad, tg, media); raise SystemExit('expected an error')
    except ValueError as e:
        assert 'placeholders' in str(e)
    # token counts: 16x16 image with 8x8 patches = 4 tokens; 16 mel frames = 4 audio tokens
    assert (ids == CFG.special['image']).sum() == 4 and (ids == CFG.special['audio_in']).sum() == 4
    print('ok shapes; gradients reach the eyes, ears and voice; a placeholder mismatch is reported')


def test_each_modality_is_used():
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    m = MoETransformer(CFG)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    first = None
    for step in range(260):
        ex = [example(t, int(rng.integers(0, 4)), rng) for t in ('eyes', 'ears', 'voice') for _ in range(4)]
        ids, tg, media = collate(ex, CFG)
        _, loss, parts = m(ids, tg, media)
        opt.zero_grad(); loss.backward(); opt.step()
        first = float(loss) if first is None else first
    m.eval()
    # eyes and ears: fresh noisy inputs, the class must come out of the text head
    for task, base, name in (('eyes', 10, 'eyes'), ('ears', 14, 'ears')):
        hit = 0
        for _ in range(8):
            for c in range(4):
                e = example(task, c, rng)
                ids, tg, media = collate([e], CFG)
                with torch.no_grad():
                    lg = m(ids[:, :-1], None, media)
                hit += int(lg[0, -1].argmax()) == base + c
        assert hit >= 30, (name, hit, 'of 32')
    # swapping the picture changes the answer (the model is reading the image, not guessing)
    e0, e3 = example('eyes', 0, rng), example('eyes', 3, rng)
    answers = []
    for e in (e0, e3):
        ids, tg, media = collate([e], CFG)
        with torch.no_grad():
            answers.append(int(m(ids[:, :-1], None, media)[0, -1].argmax()))
    assert answers == [10, 13], answers
    # voice: ask for each pattern, the model must write exactly that speech
    for c in range(4):
        prompt = torch.tensor([[20 + c, CFG.special['audio_out']]])
        out = m.speak(prompt, N_FRAMES)[0].numpy()
        assert (out == speech_of(c)).all(), (c, out.tolist(), speech_of(c).tolist())
    print('ok trained 260 steps: it names the picture and the tone it is shown, changes its answer with the picture, and says the requested speech frames exactly')


def _worker(rank, world, rp):
    os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT='29544')
    dist.init_process_group('gloo', rank=rank, world_size=world)
    torch.manual_seed(5)
    full = MoETransformer(CFG)
    state = {k: v.clone() for k, v in full.state_dict().items()}
    ep = MoETransformer(CFG, ep_size=world, ep_rank=rank, ep_group=dist.group.WORLD)
    ep.load_full_state(state)
    rng = np.random.default_rng(3)
    batches = []
    for r in range(world):
        ex = [example('eyes', 1, rng), example('ears', 2, rng), example('voice', 3, rng)]
        batches.append(collate(ex, CFG))
    ids, tg, media = batches[rank]
    _, loss, _ = ep(ids, tg, media)
    loss.backward()
    sync_gradients(ep, world)
    full.zero_grad()
    ref = []
    for r in range(world):
        i2, t2, m2 = batches[r]
        _, l, _ = full(i2, t2, m2)
        (l / world).backward()
        ref.append(float(l.detach()))
    lo, hi = rank * (CFG.n_experts // world), (rank + 1) * (CFG.n_experts // world)
    own = dict(ep.named_parameters())
    err = max(float(((p.grad[lo:hi] if '.experts.' in n else p.grad) - own[n].grad).abs().max()) for n, p in full.named_parameters())
    torch.save({'err': err, 'loss': float(loss.detach()), 'ref': ref[rank]}, f'{rp}.{rank}')
    dist.destroy_process_group()


def test_expert_parallel_with_media():
    with tempfile.TemporaryDirectory() as tmp:
        rp = os.path.join(tmp, 'r')
        mp.spawn(_worker, args=(2, rp), nprocs=2, join=True)
        for r in range(2):
            x = torch.load(f'{rp}.{r}')
            assert x['err'] < 1e-4 and abs(x['loss'] - x['ref']) < 1e-5, x
            print('ok expert-parallel with images, speech in and speech out, rank %d: loss %.6f vs %.6f, max gradient difference %.1e' % (r, x['loss'], x['ref'], x['err']))


if __name__ == '__main__':
    torch.set_num_threads(2)
    test_param_count()
    test_shapes_and_gradients()
    test_each_modality_is_used()
    test_expert_parallel_with_media()
    print('moe multimodal tests passed')
