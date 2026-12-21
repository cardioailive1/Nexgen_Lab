"""Turn recorded spoken replies into codec codes, ready for prepare_multimodal.py --speech-pairs.

  python encode_speech_pairs.py --pairs pairs.jsonl --out data/speech --codec mimi [--codebooks 8]

pairs.jsonl: one JSON per line: {"prompt": "what the user says", "audio": "reply.wav"}  (16-bit PCM wav, any sample rate, paths relative to the file)
Writes <out>/speech.jsonl and <out>/codes/*.npy. Then:  python prepare_multimodal.py --speech-pairs data/speech/speech.jsonl --audio-codebooks 8 --audio-codebook-size 2048 ...
Use only recordings you have the right to train on (your own voice actors, licensed or synthetic data you may use for training).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from audio_codec import get_codec, read_wav_mono


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--codec', default='mimi'); ap.add_argument('--codebooks', type=int, default=8); ap.add_argument('--codebook-size', type=int, default=2048)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--max-seconds', type=float, default=30.0)
    a = ap.parse_args()
    codec = get_codec(a.codec, codebooks=a.codebooks, codebook_size=a.codebook_size, device=a.device)
    out = Path(a.out); (out / 'codes').mkdir(parents=True, exist_ok=True)
    base, rows, skipped = Path(a.pairs).parent, [], 0
    for i, line in enumerate(Path(a.pairs).read_text(encoding='utf-8').splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        wav, sr = read_wav_mono(base / r['audio'])
        if len(wav) / sr > a.max_seconds:
            skipped += 1; continue
        codes = codec.encode(wav, sr)
        np.save(out / 'codes' / f'{i:06d}.npy', codes)
        rows.append({'prompt': r['prompt'], 'codes': f'codes/{i:06d}.npy'})
    (out / 'speech.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    print(f'encoded {len(rows)} replies ({skipped} skipped as too long) -> {out}/speech.jsonl; codec {codec.codebooks} x {codec.codebook_size}, {codec.frame_rate} frames/s')


if __name__ == '__main__':
    main()
