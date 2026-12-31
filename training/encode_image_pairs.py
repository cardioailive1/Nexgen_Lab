"""Turn (prompt, picture) pairs into image-codec codes, ready for prepare_multimodal.py --image-pairs.

  python image_codec.py train --images pictures/ --out codec.pt --image-size 64 --downsample 8 --codebook-size 1024     # once, on pictures you may use
  python encode_image_pairs.py --pairs pairs.jsonl --out data/images --codec codec.pt
  python prepare_multimodal.py --image-pairs data/images/images.jsonl --image-grid 8 --image-codebook-size 1024 --image-size 64 ... (see its help)

pairs.jsonl: one JSON per line: {"prompt": "what the picture shows", "image": "cat.png"} (paths relative to the file). Needs Pillow.
Use only pictures and captions you have the right to train on.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from image_codec import get_codec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--codec', required=True); ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    from PIL import Image
    codec = get_codec(a.codec, a.device)
    out = Path(a.out); (out / 'codes').mkdir(parents=True, exist_ok=True)
    base, rows, bad = Path(a.pairs).parent, [], 0
    for i, line in enumerate(Path(a.pairs).read_text(encoding='utf-8').splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        try:
            im = np.asarray(Image.open(base / r['image']).convert('RGB').resize((codec.image_size, codec.image_size)), dtype=np.uint8).transpose(2, 0, 1)
        except Exception as e:
            bad += 1; print('skipped:', r.get('image'), e); continue
        np.save(out / 'codes' / f'{i:06d}.npy', codec.encode(im))
        rows.append({'prompt': r['prompt'], 'codes': f'codes/{i:06d}.npy'})
    (out / 'images.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    print(f'encoded {len(rows)} pictures ({bad} skipped) -> {out}/images.jsonl; grid {codec.grid} x {codec.grid}, {codec.codebook_size} codes. '
          f'Use --image-grid {codec.grid} --image-codebook-size {codec.codebook_size} --image-size {codec.image_size}')


if __name__ == '__main__':
    main()
