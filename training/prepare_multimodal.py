"""Turn the Behavior Lab's multimodal export (and optional extra text and speech) into training examples for the multimodal MoE.

  python prepare_multimodal.py --export collab-multimodal-export/ --out data/mm_proof --tokenizer byte \
      [--text docs.jsonl] [--speech-pairs speech.jsonl] [--image-size 64] [--audio-frames 400] [--max-len 1024]

Inputs
  --export         a folder holding train.jsonl, images/ and audio/ (unzip Behavior Lab > Collaborative > "Multimodal export").
                   Messages can mix {"type":"image"}, {"type":"video","video":"videos/x.mp4"} (sampled at --video-fps, up to --max-video-frames frames, each frame read like an image; needs ffmpeg), {"type":"audio"} (16 kHz mono PCM16 wav) and {"type":"text"} blocks.
  --text           optional .jsonl/.txt of plain documents, trained as text-only examples (keeps the language side strong).
  --speech-pairs   optional .jsonl of {"prompt": "text the user says", "codes": "path/to/codes.npy"} where the .npy holds the assistant's
                   spoken reply as audio-codec codes, shape [frames, codebooks]. Make the codes with encode_speech_pairs.py
                   (Mimi codec by default, CC-BY 4.0, 8 x 2048 codes; or any codec you have checked the licence of) and match
                   audio_codebooks / audio_codebook_size in the config. Without this input the model hears and sees but is not taught to speak.
  --image-pairs    optional .jsonl of {"prompt": "what to draw", "codes": "path/to/codes.npy"} where the .npy holds the picture as image-codec codes (image_grid^2 values
                   in raster order). Make them with encode_image_pairs.py and match --image-grid / --image-codebook-size. This teaches the model to DRAW (image_gen).
                   --image-prompt-drop P leaves the prompt out of that fraction of the examples, which is what makes classifier-free guidance work when drawing.
Output: <out>/train.pt, <out>/val.pt (lists of examples), <out>/meta.json. Proof scale: everything is held in memory.
Only data you have the right to train on belongs here; the Behavior Lab only exports examples you approved.
"""
import argparse
import json
import math
import random
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch

from moe_model import MoEConfig
from mm_data import build_example
from prepare_tokens import make_encoder, read_docs

SR, N_FFT, HOP = 16000, 400, 160


def read_wav(path):
    with wave.open(str(path), 'rb') as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if width != 2:
            raise ValueError(f'{path}: only 16-bit PCM wav is supported')
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != SR and len(x):
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / sr)), np.arange(len(x)), x).astype(np.float32)
    return x


def mel_filters(n_mels):
    hz2m = lambda f: 2595 * np.log10(1 + f / 700)
    m2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = m2hz(np.linspace(hz2m(0), hz2m(SR / 2), n_mels + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)))
    return fb


def log_mel(x, n_mels, frames):
    """Log-mel spectrogram [n_mels, frames] of a 16 kHz clip, padded or cut to `frames` (10 ms each)."""
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    win = np.hanning(N_FFT).astype(np.float32)
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    mel = np.log10(np.maximum(mel_filters(n_mels) @ spec.T, 1e-10))
    mel = (np.maximum(mel, mel.max() - 8.0) + 4.0) / 4.0
    if mel.shape[1] < frames:
        mel = np.pad(mel, ((0, 0), (0, frames - mel.shape[1])), constant_values=mel.min())
    return mel[:, :frames].astype(np.float32)


def load_image(path, size):
    from PIL import Image
    im = Image.open(path).convert('RGB').resize((size, size))
    return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def load_video(path, size, fps, max_frames):
    """Frames of a video clip as uint8 [n, 3, size, size], `fps` frames per second, at most `max_frames` (needs ffmpeg on the PATH). The audio track is not used."""
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f'fps={fps},scale={size}:{size}', '-frames:v', str(max_frames), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise ValueError('ffmpeg is not installed, so videos cannot be read')
    except subprocess.CalledProcessError as e:
        raise ValueError(f'{path}: ffmpeg could not read it: {e.stderr.decode(errors="replace")[:200]}')
    n = len(raw) // (size * size * 3)
    if n == 0:
        raise ValueError(f'{path}: no frames')
    return np.frombuffer(raw, dtype=np.uint8)[:n * size * size * 3].reshape(n, size, size, 3).transpose(0, 3, 1, 2).copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export'); ap.add_argument('--text'); ap.add_argument('--speech-pairs'); ap.add_argument('--image-pairs')
    ap.add_argument('--image-grid', type=int, default=16); ap.add_argument('--image-codebook-size', type=int, default=1024); ap.add_argument('--image-prompt-drop', type=float, default=0.1)
    ap.add_argument('--out', required=True); ap.add_argument('--tokenizer', default='byte')
    ap.add_argument('--image-size', type=int, default=64); ap.add_argument('--patch-size', type=int, default=8)
    ap.add_argument('--n-mels', type=int, default=80); ap.add_argument('--audio-frames', type=int, default=400)
    ap.add_argument('--audio-codebooks', type=int, default=8); ap.add_argument('--audio-codebook-size', type=int, default=2048)
    ap.add_argument('--video-fps', type=float, default=1.0); ap.add_argument('--max-video-frames', type=int, default=8)
    ap.add_argument('--max-len', type=int, default=1024); ap.add_argument('--val-fraction', type=float, default=0.05); ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    if not (a.export or a.text or a.speech_pairs or a.image_pairs):
        raise SystemExit('Give at least one of --export, --text, --speech-pairs, --image-pairs.')

    text_vocab, enc = make_encoder(a.tokenizer)
    n_res = 6 if a.image_pairs else 4                          # reserved ids: the four media ids, plus <image_out> and </image_out> when the model draws
    cfg = MoEConfig(vocab_size=text_vocab + n_res, multimodal=True, image_gen=bool(a.image_pairs), image_grid=a.image_grid, image_codebook_size=a.image_codebook_size, image_size=a.image_size, patch_size=a.patch_size, n_mels=a.n_mels,
                    audio_codebooks=a.audio_codebooks, audio_codebook_size=a.audio_codebook_size, d_model=64, n_heads=4, n_kv_heads=2, n_experts=2, top_k=1, expert_dim=8)
    eos = enc('')[-1]                                         # the end-of-document token the tokenizer adds
    stats = {'examples': 0, 'images': 0, 'videos': 0, 'video_frames': 0, 'clips': 0, 'speech_replies': 0, 'drawings': 0, 'drawings_promptless': 0, 'text_only': 0, 'too_long': 0, 'skipped': 0}
    examples = []

    def add(segs):
        try:
            ex = build_example(segs, cfg)
        except ValueError as e:
            stats['skipped'] += 1; print('skipped:', e); return
        if len(ex['ids']) > a.max_len:
            stats['too_long'] += 1; return
        examples.append(ex); stats['examples'] += 1

    if a.export:
        root = Path(a.export)
        for line in (root / 'train.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            segs = []
            for m in json.loads(line)['messages']:
                asst = m['role'] == 'assistant'
                segs.append({'kind': 'text', 'ids': enc(m['role'] + ':')[:-1], 'loss': False})
                blocks = m['content'] if isinstance(m['content'], list) else [{'type': 'text', 'text': m['content']}]
                for b in blocks:
                    if b['type'] == 'image':
                        segs.append({'kind': 'image', 'array': load_image(root / b['image'], a.image_size)}); stats['images'] += 1
                    elif b['type'] == 'video':
                        try:
                            fr = load_video(root / b['video'], a.image_size, a.video_fps, a.max_video_frames)
                        except ValueError as e:
                            segs = None; stats['skipped'] += 1; print('skipped:', e); break
                        segs.append({'kind': 'video', 'frames': list(fr)}); stats['videos'] += 1; stats['video_frames'] += len(fr)
                    elif b['type'] == 'audio':
                        segs.append({'kind': 'audio_in', 'mel': log_mel(read_wav(root / b['audio']), a.n_mels, a.audio_frames)}); stats['clips'] += 1
                    else:
                        segs.append({'kind': 'text', 'ids': enc(b['text'])[:-1], 'loss': asst})
                if segs is None:
                    break
                segs.append({'kind': 'text', 'ids': [eos], 'loss': asst})
            if segs is not None:
                add(segs)
    if a.text:
        for doc in read_docs(a.text):
            ids = enc(doc)
            for i in range(0, len(ids), a.max_len - 8):
                add([{'kind': 'text', 'ids': ids[i:i + a.max_len - 8], 'loss': True}]); stats['text_only'] += 1
    if a.speech_pairs:
        base = Path(a.speech_pairs).parent
        for line in Path(a.speech_pairs).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            codes = np.load(base / r['codes'])
            add([{'kind': 'text', 'ids': enc('user:')[:-1] + enc(r['prompt'])[:-1], 'loss': False}, {'kind': 'text', 'ids': enc('assistant:')[:-1], 'loss': False},
                 {'kind': 'audio_out', 'codes': codes, 'loss': True}]); stats['speech_replies'] += 1
    if a.image_pairs:
        base, rng = Path(a.image_pairs).parent, random.Random(a.seed + 1)
        for line in Path(a.image_pairs).read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            codes = np.load(base / r['codes'])
            out_seg = {'kind': 'image_out', 'codes': codes, 'loss': True}
            if rng.random() < a.image_prompt_drop:         # no prompt at all: the 'unconditional' picture that classifier-free guidance steers away from
                add([out_seg]); stats['drawings_promptless'] += 1
            else:
                add([{'kind': 'text', 'ids': enc('user:')[:-1] + enc(r['prompt'])[:-1], 'loss': False}, {'kind': 'text', 'ids': enc('assistant:')[:-1], 'loss': False}, out_seg])
            stats['drawings'] += 1
    if not examples:
        raise SystemExit('No usable examples. ' + json.dumps(stats))
    random.Random(a.seed).shuffle(examples)
    nv = max(1, int(len(examples) * a.val_fraction)) if len(examples) > 1 else 0
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save(examples[nv:] or examples, out / 'train.pt'); torch.save(examples[:nv], out / 'val.pt')
    meta = {'multimodal': True, 'vocab_size': text_vocab + n_res, 'text_vocab': text_vocab, 'tokenizer': a.tokenizer, 'image_size': a.image_size, 'patch_size': a.patch_size,
            'n_mels': a.n_mels, 'audio_frames': a.audio_frames, 'audio_codebooks': a.audio_codebooks, 'audio_codebook_size': a.audio_codebook_size,
            'image_gen': bool(a.image_pairs), 'image_grid': a.image_grid, 'image_codebook_size': a.image_codebook_size,
            'max_len': a.max_len, 'counts': stats, 'train': len(examples) - nv, 'val': nv}
    json.dump(meta, open(out / 'meta.json', 'w'), indent=2)
    print(json.dumps(stats)); print(f'wrote {out}/ ({len(examples) - nv} train, {nv} val); model vocab_size {text_vocab + n_res}')


if __name__ == '__main__':
    main()
