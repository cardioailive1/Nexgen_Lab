"""Check an audio codec on REAL audio before trusting it for training: encode a wav, decode it, report, and write the result so you can listen.

  python check_codec.py --codec mimi --wav my_recording.wav --codebooks 8 [--out roundtrip.wav]

Run this on a machine that can download from Hugging Face (a RunPod pod can; the Lab sandbox cannot). If the round trip sounds bad,
nothing the model learns can sound better: fix this step first. Prints the shape of the codes (must be [frames, codebooks]),
the frame rate, the duration before and after, and a rough similarity number (correlation of the two waveforms' loudness envelopes).
"""
import argparse

import numpy as np

from audio_codec import get_codec, read_wav_mono, resample, write_wav


def envelope(x, sr, win=0.05):
    n = max(1, int(sr * win))
    m = len(x) // n
    return np.abs(x[:m * n]).reshape(m, n).mean(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--codec', default='mimi'); ap.add_argument('--wav', required=True); ap.add_argument('--out', default='roundtrip.wav')
    ap.add_argument('--codebooks', type=int, default=8); ap.add_argument('--codebook-size', type=int, default=2048); ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    codec = get_codec(a.codec, codebooks=a.codebooks, codebook_size=a.codebook_size, device=a.device)
    x, sr = read_wav_mono(a.wav)
    codes = codec.encode(x, sr)
    y = codec.decode(codes)
    write_wav(a.out, y, codec.sample_rate)
    ref = resample(x, sr, codec.sample_rate)
    n = min(len(ref), len(y))
    ea, eb = envelope(ref[:n], codec.sample_rate), envelope(y[:n], codec.sample_rate)
    corr = float(np.corrcoef(ea, eb)[0, 1]) if len(ea) > 2 else float('nan')
    print(f'codes {codes.shape} (frames x codebooks), max code {int(codes.max())} of {codec.codebook_size}; {codec.frame_rate} frames/s')
    print(f'duration in {len(x) / sr:.2f} s, out {len(y) / codec.sample_rate:.2f} s; loudness-envelope correlation {corr:.3f} (close to 1 is good)')
    assert codes.shape[1] == a.codebooks and codes.max() < a.codebook_size, 'codes do not match the codebooks / codebook size the model config expects'
    print(f'wrote {a.out}: LISTEN to it next to the original.')


if __name__ == '__main__':
    main()
