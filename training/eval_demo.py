"""Does the trained model really USE what it sees and hears? Tests it on FRESH synthetic pictures and tones (not in the training data) from make_demo_export.py.

  python export_full.py --run checkpoints/moe-proof-mm
  python eval_demo.py --model checkpoints/moe-proof-mm/model_full_step200.pt

For each picture or tone it asks the demo question and scores the four possible answers by the model's own probability. Chance is 25%.
Controls: the same question with a BLANK picture / silence. If accuracy with the real input is high and the blank control is near 25%, the answers come from
the input, not from guessing. Only meaningful for a model trained on the demo data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from make_demo_export import FREQ, NAMES, PITCH
from mm_data import build_example, collate
from moe_model import MoEConfig, MoETransformer
from prepare_multimodal import log_mel
from prepare_tokens import make_encoder


def picture(c, rng):
    img = rng.integers(0, 70, (64, 64, 3)).astype(np.uint8)
    y, x = (c // 2) * 32, (c % 2) * 32
    img[y:y + 32, x:x + 32] += 150
    return img.transpose(2, 0, 1).copy()


def tone(c, rng):
    t = np.arange(16000) / 16000.0
    return (0.4 * np.sin(2 * np.pi * FREQ[c] * (1 + 0.02 * rng.standard_normal()) * t) + 0.02 * rng.standard_normal(16000)).astype(np.float32)


@torch.no_grad()
def score(model, cfg, enc, eos, media_seg, question, answer, device):
    segs = [{'kind': 'text', 'ids': enc('user:')[:-1], 'loss': False}, media_seg, {'kind': 'text', 'ids': enc(question)[:-1], 'loss': False}, {'kind': 'text', 'ids': [eos], 'loss': False},
            {'kind': 'text', 'ids': enc('assistant:')[:-1], 'loss': False}, {'kind': 'text', 'ids': enc(answer)[:-1] + [eos], 'loss': True}]
    ids, tg, media = collate([build_example(segs, cfg)], cfg, device)
    logits = model(ids, None, media)
    lp = torch.log_softmax(logits.float(), -1)
    m = tg[0] != -100
    pos = torch.nonzero(m).squeeze(1)
    return float(lp[0, pos, tg[0, pos]].sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--n', type=int, default=40); ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    ck = torch.load(a.model, map_location='cpu', weights_only=False)
    cfg = MoEConfig.from_dict(ck['model_config'])
    model = MoETransformer(cfg, load_pretrained=False)
    model.load_state_dict(ck['state']); model.to(a.device).eval()
    dmeta = json.load(open(Path(ck['data_dir']) / 'meta.json'))
    tok, frames = dmeta['tokenizer'], int(dmeta['audio_frames'])         # clips must be cut to the same length as in training
    _, enc = make_encoder(tok)
    eos = enc('')[-1]
    rng = np.random.default_rng(987654)
    blank_img = np.full((3, 64, 64), 35, np.uint8)
    blank_mel = log_mel(np.zeros(16000, np.float32) + 1e-4 * rng.standard_normal(16000).astype(np.float32), cfg.n_mels, frames)
    res = {}
    for name, answers, make, q, seg in (('picture', NAMES, picture, 'which part is bright?', lambda x: {'kind': 'image', 'array': x}),
                                        ('tone', PITCH, tone, 'how high is the tone?', lambda x: {'kind': 'audio_in', 'mel': log_mel(x, cfg.n_mels, frames)})):
        ok = blank_ok = 0
        picks = {}
        for i in range(a.n):
            c = i % 4
            x = make(c, rng)
            s = [score(model, cfg, enc, eos, seg(x), q, ans, a.device) for ans in answers]
            ok += int(np.argmax(s) == c)
            blank = {'kind': 'image', 'array': blank_img} if name == 'picture' else {'kind': 'audio_in', 'mel': blank_mel}
            sb = [score(model, cfg, enc, eos, blank, q, ans, a.device) for ans in answers]
            picks[int(np.argmax(sb))] = picks.get(int(np.argmax(sb)), 0) + 1
            blank_ok += int(np.argmax(sb) == c)
        res[name] = (ok / a.n, blank_ok / a.n, picks)
        print(f'{name}: {ok}/{a.n} correct on fresh inputs ({100 * ok / a.n:.0f}%, chance 25%); blank control {100 * blank_ok / a.n:.0f}% correct, its answers {picks}')
    for name, v in res.items():
        verdict = 'uses it' if v[0] >= 0.9 else ('partly uses it, needs more training' if v[0] > 0.4 else 'NOT using it yet (near chance)')
        print(f'VERDICT {name}: {verdict}')


if __name__ == '__main__':
    main()
