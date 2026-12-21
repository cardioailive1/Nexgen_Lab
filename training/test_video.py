"""Video support: a clip becomes a run of frames, each read like an image. Run: python3 test_video.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from mm_data import collate
from moe_model import MoEConfig, MoETransformer
from test_moe_multimodal import MM

PY = sys.executable


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'ex' / 'videos').mkdir(parents=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=8:duration=4', '-pix_fmt', 'yuv420p', str(tmp / 'ex' / 'videos' / 'a.mp4')], check=True)
        rows = [{'messages': [{'role': 'user', 'content': [{'type': 'video', 'video': 'videos/a.mp4'}, {'type': 'text', 'text': 'what is this?'}]},
                              {'role': 'assistant', 'content': 'a test pattern'}]},
                {'messages': [{'role': 'user', 'content': [{'type': 'video', 'video': 'videos/missing.mp4'}, {'type': 'text', 'text': 'x'}]}, {'role': 'assistant', 'content': 'y'}]}]
        (tmp / 'ex' / 'train.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        r = subprocess.run([PY, 'prepare_multimodal.py', '--export', str(tmp / 'ex'), '--out', str(tmp / 'd'), '--tokenizer', 'byte', '--image-size', '16', '--patch-size', '8', '--n-mels', '8',
                            '--audio-frames', '16', '--audio-codebooks', '2', '--audio-codebook-size', '16', '--video-fps', '1', '--max-video-frames', '3', '--max-len', '200', '--val-fraction', '0'],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        meta = json.load(open(tmp / 'd' / 'meta.json'))
        assert meta['counts']['videos'] == 1 and meta['counts']['video_frames'] == 3 and meta['counts']['skipped'] == 1, meta['counts']
        ex = torch.load(tmp / 'd' / 'train.pt', weights_only=False)[0]
        cfg = MoEConfig(**dict(MM, vocab_size=meta['vocab_size'], max_seq_len=200))
        assert int((ex['ids'] == cfg.special['image']).sum()) == 3 * cfg.image_tokens and len(ex['images']) == 3
        ids, tg, media = collate([ex], cfg)
        _, loss, _ = MoETransformer(cfg)(ids, tg, media)
        assert torch.isfinite(loss)
        print('ok video: 4 s clip at 1 fps -> 3 frames -> %d image tokens in order; unreadable video skipped; the model runs on it' % (3 * cfg.image_tokens))
    print('video tests passed')


if __name__ == '__main__':
    main()
