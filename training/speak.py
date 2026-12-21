"""Ask the trained model to answer out loud: text in, a .wav out.

  python export_full.py --run checkpoints/moe-proof-mm
  python speak.py --model checkpoints/moe-proof-mm/model_full_step200.pt --prompt "Hello, who are you?" --codec mimi --out reply.wav

The model writes audio-codec codes frame by frame; the codec you name (it must be the one the training speech was encoded with) turns them into sound.
Slow on purpose: no cache, the whole sequence is recomputed per frame (fine for tests and short replies at the proof size).
A model trained on a few examples will not speak well. This is the plumbing, tested end to end with the stand-in tone codec.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audio_codec import get_codec, write_wav
from moe_model import MoEConfig, MoETransformer
from prepare_tokens import make_encoder


def load_model(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = MoEConfig.from_dict(ck['model_config'])
    m = MoETransformer(cfg)
    m.load_state_dict(ck['state'])
    return m.to(device).eval(), cfg, ck


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--prompt', required=True); ap.add_argument('--out', default='reply.wav')
    ap.add_argument('--codec', default='mimi'); ap.add_argument('--tokenizer', default=None, help="default: the one recorded with the training data")
    ap.add_argument('--max-frames', type=int, default=100); ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    model, cfg, ck = load_model(a.model, a.device)
    if not cfg.multimodal:
        raise SystemExit('This model has no voice (multimodal: false).')
    tok = a.tokenizer
    if tok is None:
        tok = json.load(open(Path(ck['data_dir']) / 'meta.json'))['tokenizer']
    _, enc = make_encoder(tok)
    codec = get_codec(a.codec, codebooks=cfg.audio_codebooks, codebook_size=cfg.audio_codebook_size, device=a.device)
    if (codec.codebooks, codec.codebook_size) != (cfg.audio_codebooks, cfg.audio_codebook_size):
        raise SystemExit(f'The model writes {cfg.audio_codebooks} x {cfg.audio_codebook_size} codes but the codec makes {codec.codebooks} x {codec.codebook_size}.')
    ids = enc('user:')[:-1] + enc(a.prompt)[:-1] + enc('assistant:')[:-1] + [cfg.special['audio_out']]
    with torch.no_grad():
        codes = model.speak(torch.tensor([ids], device=a.device), a.max_frames, stop_at_end=True)[0].cpu().numpy()
    if len(codes) == 0:
        raise SystemExit('The model chose to say nothing.')
    wav = codec.decode(codes)
    write_wav(a.out, wav, codec.sample_rate)
    print(f'wrote {a.out}: {len(codes)} frames, {len(wav) / codec.sample_rate:.1f} s')


if __name__ == '__main__':
    main()
