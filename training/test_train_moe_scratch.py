"""CPU end-to-end test of prepare_tokens.py + train_moe_scratch.py: one process, then two processes (expert parallel), then resume.
Run: python3 test_train_moe_scratch.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''      # these are CPU tests (gloo, 2 processes): on a GPU machine hide the GPU so FSDP does not put both processes on cuda:0
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).parent
PY = sys.executable


def run(args, **kw):
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True, timeout=240, **kw)
    return r.returncode, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        text = ('the cat sat on the mat. ' * 40 + '\n') * 30
        src = tmp / 'docs.jsonl'
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 400]}) for i in range(0, 4000, 40)) + '\n', encoding='utf-8')
        data = tmp / 'data'
        code, out = run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(data), '--tokenizer', 'byte'])
        assert code == 0, out
        meta = json.load(open(data / 'meta.json'))
        assert meta['vocab_size'] == 259 and meta['tokens']['train'] > 1000, meta
        print('ok prepare_tokens:', meta['tokens'])

        cfg = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'out1'),
               'model': {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32},
               'seq_len': 32, 'micro_batch_size': 4, 'grad_accum': 1, 'max_steps': 60, 'lr': 0.003, 'warmup_steps': 5, 'log_every': 20,
               'eval_every': 30, 'eval_batches': 2, 'save_every': 30, 'bf16': False, 'seed': 3}
        cpath = tmp / 'c.yaml'
        cpath.write_text(yaml.safe_dump(cfg))

        code, out = run([PY, 'train_moe_scratch.py', '--config', str(cpath)])
        assert code == 0, out
        rows = [json.loads(l) for l in (tmp / 'out1' / 'train_log.jsonl').read_text().splitlines()]
        assert rows[-1]['ce'] < rows[0]['ce'] * 0.7, rows
        assert (tmp / 'out1' / 'latest').read_text() == '60' and (tmp / 'out1' / 'step_60' / 'rank0.pt').exists()
        assert 'val_ce' in out
        print('ok 1 process: ce %.3f -> %.3f, checkpoint written, validation printed' % (rows[0]['ce'], rows[-1]['ce']))

        cfg2 = dict(cfg, output_dir=str(tmp / 'out2'), max_steps=40)
        (tmp / 'c2.yaml').write_text(yaml.safe_dump(cfg2))
        env = dict(os.environ, OMP_NUM_THREADS='1')
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29571', 'train_moe_scratch.py', '--config', str(tmp / 'c2.yaml')], env=env)
        assert code == 0, out[-3000:]
        rows2 = [json.loads(l) for l in (tmp / 'out2' / 'train_log.jsonl').read_text().splitlines()]
        assert rows2[-1]['ce'] < rows2[0]['ce'] * 0.8, rows2
        assert (tmp / 'out2' / 'step_40' / 'rank0.pt').exists() and (tmp / 'out2' / 'step_40' / 'rank1.pt').exists()
        print('ok 2 processes (expert parallel): ce %.3f -> %.3f, one checkpoint file per rank' % (rows2[0]['ce'], rows2[-1]['ce']))

        cfg3 = dict(cfg2, max_steps=50)
        (tmp / 'c3.yaml').write_text(yaml.safe_dump(cfg3))
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29572', 'train_moe_scratch.py', '--config', str(tmp / 'c3.yaml'), '--resume'], env=env)
        assert code == 0 and 'resumed from step 40' in out, out[-2000:]
        print('ok resume from step 40 to 50')

        code, out = run([PY, 'train_moe_scratch.py', '--config', 'config_moe_target.yaml'])
        assert code != 0 and 'spec_only' in out
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(cpath), '--max-steps', '1', '--dry-run'])
        assert code == 0 and 'parameters' in out
        bad = dict(cfg, model=dict(cfg['model'], n_experts=7))
        (tmp / 'bad.yaml').write_text(yaml.safe_dump(bad))
        print('ok spec-only config refuses to start; dry run works')
    print('train_moe_scratch tests passed')



def make_multimodal_fixture(tmp):
    """A tiny Behavior-Lab-style export: pictures and tones decide the assistant's reply; plus speech pairs and plain text."""
    import wave
    import numpy as np
    from PIL import Image
    exp = tmp / 'export'; (exp / 'images').mkdir(parents=True); (exp / 'audio').mkdir()
    rng = np.random.default_rng(0)
    lines = []
    for i in range(48):
        c = i % 2
        arr = rng.integers(0, 60, (16, 16, 3)).astype(np.uint8); arr[:, :, c] += 180        # red-ish or green-ish picture
        Image.fromarray(arr).save(exp / 'images' / f'{i}.png')
        t = np.arange(2560) / 16000.0
        tone = (0.4 * np.sin(2 * np.pi * (500 if c == 0 else 1500) * t) * 32767).astype(np.int16)
        with wave.open(str(exp / 'audio' / f'{i}.wav'), 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(tone.tobytes())
        lines.append({'messages': [{'role': 'user', 'content': [{'type': 'image', 'image': f'images/{i}.png'}, {'type': 'text', 'text': 'colour?'}]}, {'role': 'assistant', 'content': ['red', 'green'][c]}]})
        lines.append({'messages': [{'role': 'user', 'content': [{'type': 'audio', 'audio': f'audio/{i}.wav'}, {'type': 'text', 'text': 'pitch?'}]}, {'role': 'assistant', 'content': ['low', 'high'][c]}]})
    (exp / 'train.jsonl').write_text('\n'.join(json.dumps(l) for l in lines) + '\n')
    (tmp / 'codes').mkdir()
    sp = []
    for c, word in enumerate(['say one', 'say two']):
        np.save(tmp / 'codes' / f'{c}.npy', np.array([[(c * 5 + i) % 32, (c + 3 * i) % 32] for i in range(6)]))
        for _ in range(12):
            sp.append({'prompt': word, 'codes': f'codes/{c}.npy'})
    (tmp / 'speech.jsonl').write_text('\n'.join(json.dumps(x) for x in sp) + '\n')
    (tmp / 'docs.jsonl').write_text('\n'.join(json.dumps({'text': 'the cat sat on the mat. ' * 12}) for _ in range(6)) + '\n')
    return exp


def test_multimodal():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exp = make_multimodal_fixture(tmp)
        data = tmp / 'mm'
        code, out = run([PY, 'prepare_multimodal.py', '--export', str(exp), '--text', str(tmp / 'docs.jsonl'), '--speech-pairs', str(tmp / 'speech.jsonl'), '--out', str(data),
                         '--tokenizer', 'byte', '--image-size', '16', '--patch-size', '8', '--n-mels', '8', '--audio-frames', '16', '--audio-codebooks', '2', '--audio-codebook-size', '32', '--max-len', '120'])
        assert code == 0, out
        meta = json.load(open(data / 'meta.json'))
        assert meta['vocab_size'] == 263 and meta['counts']['images'] == 48 and meta['counts']['clips'] == 48 and meta['counts']['speech_replies'] == 24, meta
        print('ok prepare_multimodal:', meta['counts'])
        cfg = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'o1'),
               'model': {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 128, 'multimodal': True,
                         'image_size': 16, 'patch_size': 8, 'vision_dim': 32, 'vision_layers': 1, 'vision_heads': 2, 'n_mels': 8, 'audio_dim': 32, 'audio_layers': 1, 'audio_heads': 2,
                         'audio_codebooks': 2, 'audio_codebook_size': 32},
               'seq_len': 120, 'micro_batch_size': 4, 'grad_accum': 1, 'max_steps': 120, 'lr': 0.003, 'warmup_steps': 5, 'log_every': 20, 'eval_every': 60, 'eval_batches': 2,
               'save_every': 120, 'bf16': False, 'seed': 3}
        (tmp / 'm.yaml').write_text(yaml.safe_dump(cfg))
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'm.yaml')])
        assert code == 0, out[-3000:]
        rows = [json.loads(l) for l in (tmp / 'o1' / 'train_log.jsonl').read_text().splitlines()]
        sp_rows = [r['audio_ce'] for r in rows if r.get('audio_ce')]
        assert rows[-1]['ce'] < rows[0]['ce'] * 0.5 and len(sp_rows) >= 2 and sp_rows[-1] < sp_rows[0] * 0.4, rows
        print('ok multimodal training, 1 process: text ce %.2f -> %.2f, speech ce %.2f -> %.2f' % (rows[0]['ce'], rows[-1]['ce'], sp_rows[0], sp_rows[-1]))
        cfg2 = dict(cfg, output_dir=str(tmp / 'o2'), max_steps=60)
        (tmp / 'm2.yaml').write_text(yaml.safe_dump(cfg2))
        env = dict(os.environ, OMP_NUM_THREADS='1')
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29581', 'train_moe_scratch.py', '--config', str(tmp / 'm2.yaml')], env=env)
        assert code == 0, out[-3000:]
        rows2 = [json.loads(l) for l in (tmp / 'o2' / 'train_log.jsonl').read_text().splitlines()]
        assert rows2[-1]['ce'] < rows2[0]['ce'] and (tmp / 'o2' / 'step_60' / 'rank1.pt').exists()
        print('ok multimodal training, 2 processes (expert parallel): text ce %.2f -> %.2f' % (rows2[0]['ce'], rows2[-1]['ce']))
        # all the memory/speed switches together on 2 processes, then resume from the sharded checkpoint
        m3 = dict(cfg['model'], activation_checkpointing=True, expert_impl='batched')
        cfg4 = dict(cfg, model=m3, shard_dense=True, output_dir=str(tmp / 'o4'), max_steps=40, save_every=40)
        (tmp / 'm4.yaml').write_text(yaml.safe_dump(cfg4))
        torun = [PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29582', 'train_moe_scratch.py', '--config', str(tmp / 'm4.yaml')]
        code, out = run(torun, env=env)
        if code: open('/tmp/out4.txt','w').write(out)
        assert code == 0, out[-3000:]
        rows4 = [json.loads(l) for l in (tmp / 'o4' / 'train_log.jsonl').read_text().splitlines()]
        assert rows4[-1]['ce'] < rows4[0]['ce'] and 'shard_dense=True' in out, rows4
        print('ok 2 processes with FSDP dense sharding + activation checkpointing + batched experts: text ce %.2f -> %.2f' % (rows4[0]['ce'], rows4[-1]['ce']))
        cfg5 = dict(cfg4, max_steps=50)
        (tmp / 'm5.yaml').write_text(yaml.safe_dump(cfg5))
        code, out = run([PY, '-m', 'torch.distributed.run', '--nproc_per_node', '2', '--master_port', '29583', 'train_moe_scratch.py', '--config', str(tmp / 'm5.yaml'), '--resume'], env=env)
        assert code == 0 and 'resumed from step 40' in out, out[-3000:]
        rows5 = [json.loads(l) for l in (tmp / 'o4' / 'train_log.jsonl').read_text().splitlines()]
        assert rows5[-1]['step'] == 50 and rows5[-1]['ce'] < rows4[0]['ce'], rows5[-2:]
        print('ok resume from the sharded checkpoint: step 40 -> 50, text ce %.2f' % rows5[-1]['ce'])
        # text-only data into a multimodal model (or the reverse) is refused with a clear message
        td = tmp / 'textdata'
        run([PY, 'prepare_tokens.py', '--input', str(tmp / 'docs.jsonl'), '--out', str(td), '--tokenizer', 'byte'])
        bad = dict(cfg, data_dir=str(td), output_dir=str(tmp / 'o3'))
        (tmp / 'bad.yaml').write_text(yaml.safe_dump(bad))
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'bad.yaml')])
        assert code != 0 and 'prepare_multimodal.py' in out, out[-500:]
        print('ok text-only data into a multimodal model is refused')


if __name__ == '__main__':
    main()
    test_multimodal()
    print('multimodal training tests passed')
