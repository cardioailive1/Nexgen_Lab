"""Make a small SYNTHETIC multimodal dataset to check the pipeline end to end (no real data needed).

  python make_demo_export.py --out demo [--with-speech]

Creates demo/export/ in the same layout as the Behavior Lab export (train.jsonl, images/, audio/):
  - 4 kinds of picture (a bright quadrant) with the question "which part is bright?"  -> "top left" etc.
  - 4 kinds of tone (low to high pitch) with the question "how high is the tone?"    -> "very low" etc.
  - plain text lines
With --with-speech it also writes demo/pairs.jsonl and spoken-reply wavs (tone sequences), so you can try the speech chain with the real Mimi codec:
  python encode_speech_pairs.py --pairs demo/pairs.jsonl --out demo/speech --codec mimi
The data is synthetic and meaningless; it only shows that the loss can fall and nothing crashes.
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image

NAMES = ['top left', 'top right', 'bottom left', 'bottom right']
PITCH = ['very low', 'low', 'high', 'very high']
FREQ = [200, 500, 1200, 2500]


def write_wav(path, x, sr):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=200, help='examples per kind'); ap.add_argument('--with-speech', action='store_true')
    a = ap.parse_args()
    out = Path(a.out); exp = out / 'export'
    (exp / 'images').mkdir(parents=True, exist_ok=True); (exp / 'audio').mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []
    for i in range(a.n):
        c = i % 4
        img = rng.integers(0, 70, (64, 64, 3)).astype(np.uint8)
        y, x = (c // 2) * 32, (c % 2) * 32
        img[y:y + 32, x:x + 32] += 150
        Image.fromarray(img).save(exp / 'images' / f'{i}.png')
        lines.append({'messages': [{'role': 'user', 'content': [{'type': 'image', 'image': f'images/{i}.png'}, {'type': 'text', 'text': 'which part is bright?'}]}, {'role': 'assistant', 'content': NAMES[c]}]})
        t = np.arange(16000) / 16000.0
        tone = 0.4 * np.sin(2 * np.pi * FREQ[c] * (1 + 0.02 * rng.standard_normal()) * t) + 0.02 * rng.standard_normal(16000)
        write_wav(exp / 'audio' / f'{i}.wav', tone, 16000)
        lines.append({'messages': [{'role': 'user', 'content': [{'type': 'audio', 'audio': f'audio/{i}.wav'}, {'type': 'text', 'text': 'how high is the tone?'}]}, {'role': 'assistant', 'content': PITCH[c]}]})
        lines.append({'messages': [{'role': 'user', 'content': 'say hello'}, {'role': 'assistant', 'content': 'hello, I can see and hear'}]})
    (exp / 'train.jsonl').write_text('\n'.join(json.dumps(l) for l in lines) + '\n')
    if a.with_speech:
        (out / 'replies').mkdir(exist_ok=True)
        pairs = []
        for c, word in enumerate(['say one', 'say two', 'say three', 'say four']):
            t = np.arange(24000 * 2) / 24000.0
            f = np.where((t * 2).astype(int) % 2 == 0, FREQ[c], FREQ[(c + 1) % 4])        # a two-note reply per prompt
            write_wav(out / 'replies' / f'{c}.wav', 0.4 * np.sin(2 * np.pi * np.cumsum(f) / 24000), 24000)
            pairs += [{'prompt': word, 'audio': f'replies/{c}.wav'}] * 25
        (out / 'pairs.jsonl').write_text('\n'.join(json.dumps(p) for p in pairs) + '\n')
    print(f'wrote {len(lines)} examples to {exp}' + (' and speech pairs to ' + str(out / 'pairs.jsonl') if a.with_speech else ''))


if __name__ == '__main__':
    main()
