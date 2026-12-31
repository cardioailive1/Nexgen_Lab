"""Ask the trained model to draw: text in, a .png out.

  python export_full.py --run checkpoints/moe-proof-mm
  python draw.py --model checkpoints/moe-proof-mm/model_full_step200.pt --prompt "a red square on the left" --codec codec.pt --out picture.png [--cfg 2.0 --top-k 50]

The model writes image-codec codes one by one (image_grid x image_grid of them); the codec (the one the training pictures were encoded with) turns them into pixels.
Slow on purpose: no cache, the whole sequence is recomputed per code. Quality is limited by the model, the data and the codec: a model trained on a few pictures
will draw those kinds of pictures, not new scenes. --cfg above 1 steers toward the prompt; it only works if training included promptless pictures (--image-prompt-drop).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from image_codec import get_codec, write_png
from prepare_tokens import make_encoder
from speak import load_model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--prompt', required=True); ap.add_argument('--codec', required=True); ap.add_argument('--out', default='picture.png')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--cfg', type=float, default=1.0); ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--count', type=int, default=1)
    a = ap.parse_args()
    model, cfg, ck = load_model(a.model, a.device)
    if not cfg.image_gen:
        raise SystemExit('This model was not trained to draw (image_gen is off).')
    codec = get_codec(a.codec, a.device)
    if codec.grid != cfg.image_grid or codec.codebook_size != cfg.image_codebook_size:
        raise SystemExit(f'The codec makes a {codec.grid} x {codec.grid} grid of {codec.codebook_size} codes; the model draws {cfg.image_grid} x {cfg.image_grid} of {cfg.image_codebook_size}.')
    _, enc = make_encoder(json.load(open(Path(ck['data_dir']) / 'meta.json'))['tokenizer'])
    ids = enc('user:')[:-1] + enc(a.prompt)[:-1] + enc('assistant:')[:-1] + [cfg.special['image_out']]
    g = torch.Generator(device='cpu').manual_seed(a.seed)
    for k in range(a.count):
        codes = model.draw(torch.tensor([ids], device=a.device), cfg_scale=a.cfg, temperature=a.temperature, top_k=a.top_k, generator=g)[0].cpu().numpy()
        path = Path(a.out) if a.count == 1 else Path(a.out).with_name(f'{Path(a.out).stem}_{k}.png')
        write_png(path, codec.decode(codes)); print('wrote', path)


if __name__ == '__main__':
    main()
