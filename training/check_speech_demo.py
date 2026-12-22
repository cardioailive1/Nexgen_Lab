"""Does the trained voice say the right thing? Test for a model trained on the demo speech (make_demo_export.py --with-speech).

  python check_speech_demo.py --model runs/axiom-speech/checkpoints/model_full_step1000.pt --codec mimi --device cuda

For each prompt ('say one' ... 'say four') the model writes speech frames, the codec turns them into sound, and the script measures the pitch of
four half-second windows. The training replies were two notes alternating (A B A B). It prints how many windows have the right pitch (within 12%)
and saves the four .wav files so you can listen. Chance is low: a wrong or silent voice scores near 0 of 16.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from audio_codec import get_codec, write_wav
from make_demo_export import FREQ
from prepare_tokens import make_encoder
from speak import load_model


def dominant(x, sr):
    x = x * np.hanning(len(x))
    s = np.abs(np.fft.rfft(x, n=len(x) * 4)); f = np.fft.rfftfreq(len(x) * 4, 1 / sr)
    s[f < 80] = 0
    return float(f[int(np.argmax(s))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True); ap.add_argument('--codec', default='mimi'); ap.add_argument('--device', default='cpu'); ap.add_argument('--out', default='speech_check'); ap.add_argument('--max-frames', type=int, default=60)
    a = ap.parse_args()
    model, cfg, ck = load_model(a.model, a.device)
    import json
    _, enc = make_encoder(json.load(open(Path(ck['data_dir']) / 'meta.json'))['tokenizer'])
    codec = get_codec(a.codec, codebooks=cfg.audio_codebooks, codebook_size=cfg.audio_codebook_size, device=a.device)
    Path(a.out).mkdir(exist_ok=True)
    right = total = 0
    for c, word in enumerate(['say one', 'say two', 'say three', 'say four']):
        ids = enc('user:')[:-1] + enc(word)[:-1] + enc('assistant:')[:-1] + [cfg.special['audio_out']]
        with torch.no_grad():
            codes = model.speak(torch.tensor([ids], device=a.device), a.max_frames, stop_at_end=True)[0].cpu().numpy()
        if len(codes) == 0:
            print(f'{word!r}: the model said nothing'); total += 4; continue
        wav = codec.decode(codes); sr = codec.sample_rate
        write_wav(Path(a.out) / f'{c}.wav', wav, sr)
        want = [FREQ[c], FREQ[(c + 1) % 4]] * 2
        got = []
        for k in range(4):
            seg = wav[int((k * 0.5 + 0.1) * sr): int((k * 0.5 + 0.4) * sr)]
            got.append(dominant(seg, sr) if len(seg) > sr // 20 else 0.0)
        ok = sum(abs(g - w) <= 0.12 * w for g, w in zip(got, want)); right += ok; total += 4
        print(f'{word!r}: {len(codes)} frames ({len(wav) / sr:.1f} s); pitch of the 4 half-seconds {[round(g) for g in got]} Hz, wanted {want}: {ok}/4 right')
    print(f'SPEECH: {right}/{total} windows have the right pitch; wavs in {a.out}/')
    print('VERDICT:', 'the voice says what was asked' if right >= 0.75 * total else ('partly' if right >= 0.25 * total else 'the voice is not working yet'))


if __name__ == '__main__':
    main()
