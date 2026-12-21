"""Audio codec wrappers: turn speech into discrete codes (to teach the model to speak) and codes back into sound (so it can be heard).

  MimiCodec   the open Mimi codec from Kyutai (Hugging Face `kyutai/mimi`, licence CC-BY 4.0: attribution required, check it suits you).
              24 kHz mono audio, 12.5 frames per second, 2048 codes per codebook; we use the first 8 codebooks.
              Needs `pip install transformers` and a download of the weights. NOT run in the Lab's sandbox (no access to Hugging Face).
  ToneCodec   a tiny stand-in that needs nothing: each code is a tone in its own frequency band. It is not speech; it exists so the
              whole speak pipeline (encode -> train -> generate -> decode -> wav) can be tested without a download.

The model's config must match: audio_codebooks = codec.codebooks, audio_codebook_size = codec.codebook_size.
Both codecs share this interface:   encode(wav float32 [N], sample_rate) -> int64 [frames, codebooks];   decode(codes) -> float32 wav at codec.sample_rate
"""
from __future__ import annotations

import wave

import numpy as np


def resample(x, sr_in, sr_out):
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * sr_out / sr_in))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def read_wav_mono(path):
    with wave.open(str(path), 'rb') as w:
        sr, ch = w.getframerate(), w.getnchannels()
        if w.getsampwidth() != 2:
            raise ValueError(f'{path}: only 16-bit PCM wav is supported')
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return (x.reshape(-1, ch).mean(1) if ch > 1 else x), sr


def write_wav(path, x, sr):
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


class ToneCodec:
    def __init__(self, codebooks=2, codebook_size=32, sample_rate=8000, frame_rate=12.5):
        self.codebooks, self.codebook_size, self.sample_rate, self.frame_rate = codebooks, codebook_size, sample_rate, frame_rate
        self.hop = int(round(sample_rate / frame_rate))
        self.step = 2                                          # FFT bins between neighbouring code values
        need = codebooks * codebook_size * self.step
        if need > self.hop // 2:
            raise ValueError(f'ToneCodec: {codebooks} x {codebook_size} codes do not fit in {self.hop // 2} frequency bins')
        self.base = np.arange(codebooks) * codebook_size * self.step + 4          # first FFT bin of each codebook's band

    def _freq(self, k, c):
        return (self.base[k] + c * self.step) * self.sample_rate / self.hop

    def decode(self, codes):
        codes = np.asarray(codes)
        t = np.arange(self.hop) / self.sample_rate
        out = [sum(np.sin(2 * np.pi * self._freq(k, int(c)) * t) for k, c in enumerate(row)) / self.codebooks for row in codes]
        return np.concatenate(out).astype(np.float32) * 0.8 if out else np.zeros(0, np.float32)

    def encode(self, wav, sample_rate):
        x = resample(np.asarray(wav, dtype=np.float32), sample_rate, self.sample_rate)
        n = max(1, int(np.ceil(len(x) / self.hop)))
        x = np.pad(x, (0, n * self.hop - len(x))).reshape(n, self.hop)
        spec = np.abs(np.fft.rfft(x * np.hanning(self.hop), axis=1))
        codes = np.zeros((n, self.codebooks), dtype=np.int64)
        for k in range(self.codebooks):
            lo = self.base[k]
            band = spec[:, lo:lo + self.codebook_size * self.step:self.step]
            codes[:, k] = band.argmax(1)
        return codes


class MimiCodec:
    def __init__(self, model_id='kyutai/mimi', codebooks=8, device='cpu'):
        import torch
        from transformers import MimiModel
        self.torch, self.device = torch, device
        self.model = MimiModel.from_pretrained(model_id).to(device).eval()
        c = self.model.config
        self.sample_rate, self.frame_rate = int(c.sampling_rate), float(c.frame_rate)
        self.codebook_size, self.codebooks = int(c.codebook_size), int(codebooks)

    def encode(self, wav, sample_rate):
        torch = self.torch
        x = resample(np.asarray(wav, dtype=np.float32), sample_rate, self.sample_rate)
        with torch.no_grad():
            out = self.model.encode(torch.from_numpy(x)[None, None].to(self.device), num_quantizers=self.codebooks)
        return out.audio_codes[0].T.cpu().numpy().astype(np.int64)             # [frames, codebooks]

    def decode(self, codes):
        torch = self.torch
        c = torch.from_numpy(np.asarray(codes, dtype=np.int64)).T[None].to(self.device)      # [1, codebooks, frames]
        with torch.no_grad():
            out = self.model.decode(c)
        return out.audio_values[0, 0].cpu().numpy().astype(np.float32)


def get_codec(spec: str, **kw):
    """'mimi', 'mimi:<hf id or local folder>', or 'tone' (the test stand-in; pass codebooks and codebook_size)."""
    name, _, arg = spec.partition(':')
    if name == 'mimi':
        return MimiCodec(arg or 'kyutai/mimi', codebooks=kw.get('codebooks', 8), device=kw.get('device', 'cpu'))
    if name == 'tone':
        return ToneCodec(kw.get('codebooks', 2), kw.get('codebook_size', 32))
    raise SystemExit(f"Unknown codec '{spec}'. Use 'mimi' or 'tone'.")
