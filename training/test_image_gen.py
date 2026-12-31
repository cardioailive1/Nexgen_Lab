"""Image generation for the Axiom series, on CPU: ids and counts, targets, loss and gradients, the codec, drawing, and the whole pipeline with the scripts
(pictures -> codec -> codes -> training data -> training -> export -> draw.py -> png) on a toy task. Run: python3 test_image_gen.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from image_codec import VQCodec, write_png
from mm_data import build_example, collate
from moe_model import MoEConfig, MoETransformer, count_params

PY = sys.executable
HERE = Path(__file__).parent
COLS = np.array([[220, 40, 40], [40, 200, 60], [50, 80, 230], [240, 220, 40]], dtype=np.uint8)
COLOR_NAMES = ['red', 'green', 'blue', 'yellow']
SIDES = ['left', 'right']


def picture(c, s, H=16):
    a = np.full((3, H, H), 30, np.uint8)
    a[:, :, (slice(0, H // 2) if s == 0 else slice(H // 2, H))] = COLS[c][:, None, None]
    return a


def small(**kw):
    base = dict(vocab_size=300, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=4, top_k=2, expert_dim=16, max_seq_len=64, multimodal=True, image_size=16,
                patch_size=8, vision_dim=16, vision_layers=1, vision_heads=2, n_mels=8, audio_dim=16, audio_layers=1, audio_heads=2, audio_codebooks=2, audio_codebook_size=8,
                image_gen=True, image_grid=3, image_codebook_size=12)
    base.update(kw)
    return MoEConfig(**base)


def test_ids_and_counts():
    c = small()
    sp = c.special
    assert sp['image_out'] == 294 and sp['image_end'] == 295 and sp['image'] == 296 and sp['audio_end'] == 299
    assert 'image_out' not in small(image_gen=False).special
    p, m = count_params(c), MoETransformer(c)
    assert p['total'] == sum(x.numel() for x in m.parameters()), (p['total'], sum(x.numel() for x in m.parameters()))
    assert p['image_out'] == 2 * 12 * 32 and count_params(small(image_gen=False))['image_out'] == 0
    try:
        MoETransformer(small(multimodal=False)); raise AssertionError
    except ValueError:
        pass
    print('ok ids reserved below the media ids, parameter count matches the real model, image_gen refuses a text-only model')


def test_build_example_targets():
    c = small()
    codes = np.arange(9) % 12
    ex = build_example([{'kind': 'text', 'ids': [5, 6, 7], 'loss': False}, {'kind': 'image_out', 'codes': codes, 'loss': True}], c)
    ids, tg, ic, it = ex['ids'], ex['targets'], ex['image_codes'], ex['image_targets']
    sp = c.special
    assert len(ids) == 3 + 1 + 9 + 1 and ids[3] == sp['image_out'] and ids[-1] == sp['image_end']
    assert ic[3] == -1 and list(ic[4:13]) == list(codes) and ic[13] == -1                  # the marker carries no code, each placeholder carries its code
    assert list(it[3:12]) == list(codes) and it[12] == -100                                  # position p predicts the code at p+1; the last code predicts the end marker via the text head
    assert tg[2] == sp['image_out'] and tg[3] == sp['image_out'] and tg[12] == sp['image_end'] and tg[0] == -100
    for bad in ({'kind': 'image_out', 'codes': codes[:5]}, {'kind': 'image_out', 'codes': codes + 20}):
        try:
            build_example([bad], c); raise AssertionError
        except ValueError:
            pass
    try:
        build_example([{'kind': 'text', 'ids': [294]}], c); raise AssertionError                # a text id may not collide with <image_out>
    except ValueError:
        pass
    try:
        build_example([{'kind': 'image_out', 'codes': codes}], small(image_gen=False)); raise AssertionError
    except ValueError:
        pass
    ids_b, tg_b, media = collate([ex, build_example([{'kind': 'text', 'ids': [1, 2], 'loss': True}], c)], c)
    assert media['image_codes'].shape == ids_b.shape and media['image_targets'][1].eq(-100).all()
    print('ok build_example/collate: markers, per-position codes and targets line up; bad sizes, codes and colliding text ids are refused')


def test_loss_and_grads():
    torch.manual_seed(0)
    c = small(); m = MoETransformer(c).train()
    ex = build_example([{'kind': 'text', 'ids': [5, 6, 7], 'loss': False}, {'kind': 'image_out', 'codes': np.arange(9) % 12, 'loss': True}], c)
    ids, tg, media = collate([ex, ex], c)
    _, loss, parts = m(ids, tg, media)
    assert 'image_ce' in parts and abs(float(parts['image_ce']) - np.log(12)) < 0.6          # about ln(K) at random init
    loss.backward()
    assert m.image_head.weight.grad is not None and m.image_embed.weight.grad is not None and float(m.image_embed.weight.grad.abs().sum()) > 0
    # a batch with no picture still touches the drawing weights when every rank must produce the same gradients (FSDP)
    m2 = MoETransformer(c).train(); m2._touch_all = True
    ids2, tg2, media2 = collate([build_example([{'kind': 'text', 'ids': [1, 2, 3], 'loss': True}], c)], c)
    m2(ids2, tg2, media2)[1].backward()
    assert m2.image_head.weight.grad is not None and m2.image_embed.weight.grad is not None
    print('ok loss: image_ce is about ln(K) at random init, gradients reach the image embedding and head, and the FSDP "touch unused" path covers them')


def test_draw_api():
    torch.manual_seed(0)
    c = small(); m = MoETransformer(c)
    ids = torch.tensor([[5, 6, 7, c.special['image_out']]])
    g = torch.Generator().manual_seed(1)
    a = m.draw(ids, generator=g)
    assert a.shape == (1, 9) and int(a.max()) < 12 and int(a.min()) >= 0
    assert torch.equal(m.draw(ids, temperature=0), m.draw(ids, temperature=0))
    assert m.draw(ids, cfg_scale=2.0, top_k=3, generator=torch.Generator().manual_seed(2)).shape == (1, 9)
    for bad in (lambda: m.draw(ids[:, :-1]), lambda: m.draw(torch.cat([torch.full((1, 60), 5), ids], 1))):
        try:
            bad(); raise AssertionError
        except ValueError:
            pass
    try:
        MoETransformer(small(image_gen=False)).draw(ids); raise AssertionError
    except ValueError:
        pass
    print('ok draw(): right shape and range, greedy is deterministic, guidance and top-k run, refuses a missing marker, a too-long prompt and a model that cannot draw')


def test_codec():
    torch.manual_seed(0)
    data = np.stack([picture(c, s) for c in range(4) for s in range(2)] * 8)
    m = VQCodec(16, 4, 32, width=32, code_dim=16)
    err = m.fit(data, 800, 16)
    assert err < 0.002, err
    codes = [m.encode(picture(c, s)) for c in range(4) for s in range(2)]
    assert codes[0].shape == (16,) and len({x.tobytes() for x in codes}) == 8, 'the 8 pictures must get 8 different code grids'
    rec = [np.abs(m.decode(x).astype(int) - picture(c, s)).mean() for x, (c, s) in zip(codes, [(c, s) for c in range(4) for s in range(2)])]
    assert max(rec) < 6, rec
    with tempfile.TemporaryDirectory() as d:
        m.save(Path(d) / 'c.pt')
        m2 = VQCodec.load(Path(d) / 'c.pt')
        assert (m2.encode(picture(1, 1)) == codes[3]).all()
        write_png(Path(d) / 'p.png', m.decode(codes[0]))
        from PIL import Image
        assert np.asarray(Image.open(Path(d) / 'p.png')).shape == (16, 16, 3)
    print('ok codec: 8 pictures -> 8 distinct code grids, rebuilt within %.1f/255 per pixel, saves/loads, the png writer is readable' % max(rec))
    return m


def dominant(img):
    """Which of the four colours covers the left half, and the right half, of a decoded picture (uint8 [3,H,W])."""
    h = img.shape[2] // 2
    out = []
    for sl in (slice(0, h), slice(h, None)):
        mean = img[:, :, sl].reshape(3, -1).astype(float).mean(1)
        out.append(int(np.argmin(((COLS.astype(float) - mean) ** 2).sum(1))))
    return out, [int(np.abs(img[:, :, sl].astype(float) - 30).mean() > 40) for sl in (slice(0, h), slice(h, None))]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    return p.returncode, p.stdout + p.stderr


def test_pipeline(codec):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = []
        for c in range(4):
            for s in range(2):
                write_png(tmp / f'p{c}{s}.png', picture(c, s))
                rows.append({'prompt': f'{COLOR_NAMES[c]} {SIDES[s]}', 'image': f'p{c}{s}.png'})
        rows *= 6
        (tmp / 'pairs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        codec.save(tmp / 'codec.pt')
        code, out = run([PY, 'encode_image_pairs.py', '--pairs', str(tmp / 'pairs.jsonl'), '--out', str(tmp / 'im'), '--codec', str(tmp / 'codec.pt')])
        assert code == 0, out
        print('ok encode_image_pairs:', [l for l in out.splitlines() if l.startswith('encoded')][0][:110])
        data = tmp / 'd'
        code, out = run([PY, 'prepare_multimodal.py', '--image-pairs', str(tmp / 'im' / 'images.jsonl'), '--out', str(data), '--tokenizer', 'byte', '--image-size', '16', '--patch-size', '8',
                         '--n-mels', '8', '--audio-frames', '16', '--audio-codebooks', '2', '--audio-codebook-size', '8', '--image-grid', '4', '--image-codebook-size', '32',
                         '--image-prompt-drop', '0.15', '--max-len', '100', '--val-fraction', '0.04'])
        assert code == 0, out
        meta = json.load(open(data / 'meta.json'))
        assert meta['image_gen'] and meta['vocab_size'] == meta['text_vocab'] + 6 and meta['counts']['drawings_promptless'] > 0, meta
        cfg = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'o'),
               'model': {'vocab_size': 'auto', 'd_model': 64, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 48, 'max_seq_len': 100, 'multimodal': True,
                         'image_size': 16, 'patch_size': 8, 'vision_dim': 32, 'vision_layers': 1, 'vision_heads': 2, 'n_mels': 8, 'audio_dim': 32, 'audio_layers': 1, 'audio_heads': 2,
                         'audio_codebooks': 2, 'audio_codebook_size': 8, 'image_gen': True, 'image_grid': 4, 'image_codebook_size': 32},
               'seq_len': 100, 'micro_batch_size': 8, 'grad_accum': 1, 'max_steps': 450, 'lr': 0.004, 'warmup_steps': 5, 'log_every': 150, 'eval_every': 0, 'save_every': 450, 'bf16': False, 'seed': 2}
        (tmp / 'c.yaml').write_text(yaml.safe_dump(cfg))
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml')])
        assert code == 0, out[-2500:]
        log = [json.loads(l) for l in open(tmp / 'o' / 'train_log.jsonl') if '"image_ce"' in l]
        assert log and log[-1]['image_ce'] < 0.5 * np.log(32), log
        print('ok training: image_ce %.3f at the end (ln 32 = %.2f)' % (log[-1]['image_ce'], np.log(32)))
        code, out = run([PY, 'export_full.py', '--run', str(tmp / 'o')])
        assert code == 0, out
        mf = out.split('wrote ')[1].split(' ')[0]
        from PIL import Image
        right = total = 0
        for c in range(4):
            for s in range(2):
                png = tmp / 'out.png'
                code, out = run([PY, 'draw.py', '--model', mf, '--prompt', f'{COLOR_NAMES[c]} {SIDES[s]}', '--codec', str(tmp / 'codec.pt'), '--out', str(png), '--top-k', '1', '--seed', '3'])
                assert code == 0, out
                img = np.asarray(Image.open(png).convert('RGB')).transpose(2, 0, 1)
                cols, filled = dominant(img)
                total += 1
                right += int(filled[s] == 1 and cols[s] == c and filled[1 - s] == 0)
        assert right >= 7, f'{right}/{total} pictures had the right colour on the right side'
        print('ok draw.py: %d/%d prompts drew the right colour on the right side (chance: about 1 in 16)' % (right, total))
        code, out = run([PY, 'draw.py', '--model', mf, '--prompt', 'red left', '--codec', str(tmp / 'codec.pt'), '--out', str(tmp / 'g.png'), '--cfg', '2.0', '--top-k', '3', '--count', '2'])
        assert code == 0 and (tmp / 'g_0.png').exists() and (tmp / 'g_1.png').exists(), out
        print('ok draw.py with guidance (--cfg 2) and several samples')


def main():
    test_ids_and_counts(); test_build_example_targets(); test_loss_and_grads(); test_draw_api()
    codec = test_codec()
    test_pipeline(codec)
    print('image generation tests passed')


if __name__ == '__main__':
    main()
