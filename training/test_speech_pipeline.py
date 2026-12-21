"""End to end on CPU with the stand-in tone codec: wav replies -> codec codes -> training data -> training -> merged model -> speak.py -> wav -> codes.
Run: python3 test_speech_pipeline.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

from audio_codec import ToneCodec, write_wav, read_wav_mono

PY = sys.executable
PROMPTS = {'say one': [3, 9, 20, 5, 11, 2], 'say two': [30, 1, 14, 14, 7, 25], 'say three': [8, 8, 8, 19, 0, 31]}
CODEC = dict(codebooks=2, codebook_size=32)


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return p.returncode, p.stdout + p.stderr


def test_mimi_wrapper_api():
    """Checks our MimiCodec against the real `transformers` Mimi code using a tiny randomly initialised model (the real kyutai/mimi weights
    cannot be downloaded in the test sandbox, so sound quality and the 8 x 2048 setting are NOT tested here)."""
    try:
        from transformers import MimiConfig, MimiModel
    except ImportError:
        print('skipped Mimi wrapper test (transformers not installed)')
        return
    from audio_codec import MimiCodec
    cfg = MimiConfig(hidden_size=64, num_filters=8, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=16, intermediate_size=128, num_quantizers=8,
                     codebook_size=64, codebook_dim=32, num_semantic_quantizers=1, vector_quantization_hidden_dimension=32, sliding_window=16, upsample_groups=64)
    with tempfile.TemporaryDirectory() as d:
        MimiModel(cfg).save_pretrained(d)
        c = MimiCodec(d, codebooks=4)
        codes = c.encode(np.random.default_rng(0).normal(0, 0.1, 48000).astype(np.float32), 24000)
        assert codes.shape == (25, 4) and codes.dtype == np.int64 and codes.max() < 64, codes.shape
        wav = c.decode(codes)
        assert wav.ndim == 1 and abs(len(wav) - 48000) < 2000
        assert c.encode(np.zeros(16000, np.float32), 16000).shape[1] == 4          # resampling from 16 kHz works
    print('ok MimiCodec wrapper runs against the real transformers Mimi code (tiny random weights): codes [25, 4], 2 s of audio back')


def main():
    test_mimi_wrapper_api()
    codec = ToneCodec(**CODEC)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        rows = []
        for i, (prompt, seq) in enumerate(PROMPTS.items()):
            codes = np.array([[c, (c * 7 + 3) % 32] for c in seq])
            assert (codec.encode(codec.decode(codes), codec.sample_rate) == codes).all()
            for rep in range(8):
                write_wav(tmp / f'r{i}_{rep}.wav', codec.decode(codes), codec.sample_rate)
                rows.append({'prompt': prompt, 'audio': f'r{i}_{rep}.wav'})
        print('ok tone codec: decode then encode gives back the same codes')
        (tmp / 'pairs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        code, out = run([PY, 'encode_speech_pairs.py', '--pairs', str(tmp / 'pairs.jsonl'), '--out', str(tmp / 'sp'), '--codec', 'tone', '--codebooks', '2', '--codebook-size', '32'])
        assert code == 0, out
        got = np.load(tmp / 'sp' / 'codes' / '000000.npy')
        assert (got == np.array([[c, (c * 7 + 3) % 32] for c in PROMPTS['say one']])).all(), got
        print('ok encode_speech_pairs:', out.strip().splitlines()[-1])
        data = tmp / 'd'
        code, out = run([PY, 'prepare_multimodal.py', '--speech-pairs', str(tmp / 'sp' / 'speech.jsonl'), '--out', str(data), '--tokenizer', 'byte', '--image-size', '16', '--patch-size', '8',
                         '--n-mels', '8', '--audio-frames', '16', '--audio-codebooks', '2', '--audio-codebook-size', '32', '--max-len', '120', '--val-fraction', '0.04'])
        assert code == 0, out
        cfg = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'o'),
               'model': {'vocab_size': 'auto', 'd_model': 64, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 48, 'max_seq_len': 128, 'multimodal': True,
                         'image_size': 16, 'patch_size': 8, 'vision_dim': 32, 'vision_layers': 1, 'vision_heads': 2, 'n_mels': 8, 'audio_dim': 32, 'audio_layers': 1, 'audio_heads': 2,
                         'audio_codebooks': 2, 'audio_codebook_size': 32},
               'seq_len': 120, 'micro_batch_size': 6, 'grad_accum': 1, 'max_steps': 400, 'lr': 0.004, 'warmup_steps': 5, 'log_every': 100, 'eval_every': 0, 'save_every': 400, 'bf16': False, 'seed': 2}
        (tmp / 'c.yaml').write_text(yaml.safe_dump(cfg))
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'c.yaml')])
        assert code == 0, out[-2000:]
        code, out = run([PY, 'export_full.py', '--run', str(tmp / 'o')])
        assert code == 0, out
        mf = out.split('wrote ')[1].split(' ')[0]
        for prompt, seq in PROMPTS.items():
            wav = tmp / 'reply.wav'
            code, out = run([PY, 'speak.py', '--model', mf, '--prompt', prompt, '--codec', 'tone', '--out', str(wav), '--max-frames', '20'])
            assert code == 0, out
            x, sr = read_wav_mono(wav)
            codes = codec.encode(x, sr)
            want = np.array([[c, (c * 7 + 3) % 32] for c in seq])
            assert codes.shape == want.shape and (codes == want).all(), (prompt, codes.tolist(), want.tolist())
        print('ok speak.py: each prompt is answered with the right spoken reply (wav decoded back to the exact codes), and it stops by itself')
    print('speech pipeline tests passed')


if __name__ == '__main__':
    main()
