"""CPU end-to-end test of the Axiom stage chain on a tiny model: pretrain -> midtrain -> SFT, the chat format, loss masking, and the stage guard.
Run: python3 test_stages_pipeline.py"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

from axiom_chat import ChatEncoder, CHAT_TOKENS, IGNORE
import stages

HERE = Path(__file__).parent
PY = sys.executable


def run(args, env=None):
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True, timeout=300, env=env)
    return r.returncode, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / 'docs.jsonl'
        text = ('the cat sat on the mat. the dog ate the bone. ' * 20)
        src.write_text('\n'.join(json.dumps({'text': text[i:i + 300]}) for i in range(0, 600, 10)) + '\n')
        # without reserved chat tokens the SFT data prep must refuse, with a plain message
        plain = tmp / 'plain'
        assert run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(plain), '--tokenizer', 'byte'])[0] == 0
        code, out = run([PY, 'prepare_sft.py', '--input', str(src), '--pretrain-data', str(plain), '--out', str(tmp / 'x')])
        assert code != 0 and 'reserve-chat-tokens' in out, out
        print('ok SFT data refuses a corpus tokenised without chat tokens')

        data = tmp / 'data'
        code, out = run([PY, 'prepare_tokens.py', '--input', str(src), '--out', str(data), '--tokenizer', 'byte', '--reserve-chat-tokens'])
        assert code == 0, out
        meta = json.load(open(data / 'meta.json'))
        assert meta['vocab_size'] == 263 and meta['chat_tokens']['<|end|>'] == 262, meta
        print('ok chat tokens reserved: vocab', meta['vocab_size'])

        enc = ChatEncoder.from_dir(data)
        ids, lab = enc.encode([{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}], 'be nice')
        trained = [i for i, l in zip(ids, lab) if l != IGNORE]
        assert bytes(trained[:-1]).decode() == 'hello' and trained[-1] == enc.ct['<|end|>'], trained
        assert all(l == IGNORE for l in lab[:len(ids) - len(trained) - 0][:5]), lab
        assert lab[0] == IGNORE and ids[0] == 256
        assert ids.count(enc.ct['<|assistant|>']) == 1 and lab[ids.index(enc.ct['<|assistant|>'])] == IGNORE
        p = enc.prompt([{'role': 'user', 'content': 'hi'}], 'be nice')
        assert ids[:len(p)] == p and p[-1] == enc.ct['<|assistant|>']
        r = enc.encode_response([{'role': 'user', 'content': 'hi'}], 'yo', 'be nice')
        assert [l for l in r[1] if l != IGNORE][-1] == enc.ct['<|end|>'] and bytes(l for l in r[1] if l != IGNORE and l < 256) == b'yo'
        assert enc.encode([{'role': 'user', 'content': 'x' * 100}, {'role': 'assistant', 'content': 'y'}], max_len=20) is None
        print('ok chat format: loss only on the assistant answer + <|end|>; too-long rows are dropped, not cut')

        model = {'vocab_size': 'auto', 'd_model': 48, 'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'n_experts': 8, 'top_k': 2, 'expert_dim': 32, 'max_seq_len': 32}
        pre = {'status': 'runnable', 'data_dir': str(data), 'output_dir': str(tmp / 'pre'), 'model': model, 'seq_len': 32, 'micro_batch_size': 4, 'grad_accum': 1,
               'max_steps': 40, 'lr': 0.003, 'warmup_steps': 5, 'log_every': 20, 'save_every': 20, 'bf16': False, 'seed': 3}
        (tmp / 'pre.yaml').write_text(yaml.safe_dump(pre))
        # an UNFINISHED pretraining checkpoint (stopped after 20 of 40 steps) must not be accepted
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'pre.yaml'), '--max-steps', '20'])
        assert code == 0, out
        m = json.load(open(tmp / 'pre' / 'step_20' / 'meta.json'))
        assert m['stage'] == 'pretrain' and m['completed'] is True, m           # 20 of 20 planned (max-steps override) -> complete
        # a checkpoint saved mid-run is not complete
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'pre.yaml')])
        assert code == 0, out
        m20 = json.load(open(tmp / 'pre' / 'step_20' / 'meta.json'))
        m40 = json.load(open(tmp / 'pre' / 'step_40' / 'meta.json'))
        assert m20['completed'] is False and m40['completed'] is True and m40['tokens'] == 40 * 4 * 32, (m20, m40)
        print('ok pretraining stamps stage/completed/tokens:', m40['tokens'], 'tokens')

        sft_cfg = {'init_from': str(tmp / 'pre'), 'data_dir': str(tmp / 'sft'), 'output_dir': str(tmp / 'sftout'), 'micro_batch_size': 4, 'grad_accum': 1,
                   'epochs': 6, 'lr': 0.003, 'log_every': 5}
        rows = [{'system': 'You are Axiom.', 'messages': [{'role': 'user', 'content': f'say {w}'}, {'role': 'assistant', 'content': f'{w}!'}]} for w in ['a', 'b', 'c', 'd'] * 12]
        (tmp / 'sft.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        code, out = run([PY, 'prepare_sft.py', '--input', str(tmp / 'sft.jsonl'), '--pretrain-data', str(data), '--out', str(tmp / 'sft'), '--max-len', '64'])
        assert code == 0 and 'tokens carry loss' in out, out
        (tmp / 'sft.yaml').write_text(yaml.safe_dump(sft_cfg))

        # guard 1: too few tokens
        code, out = run([PY, 'sft_moe.py', '--config', str(tmp / 'sft.yaml')])
        assert code != 0 and 'only 5,120 tokens' in out and 'cannot follow modes' in out, out
        print('ok SFT refuses a base with too few tokens')
        # guard 2: unfinished checkpoint
        (tmp / 'sft_unfinished.yaml').write_text(yaml.safe_dump(dict(sft_cfg, init_from=str(tmp / 'pre' / 'step_20'))))
        code, out = run([PY, 'sft_moe.py', '--config', str(tmp / 'sft_unfinished.yaml'), '--allow-weak-base'])
        assert code != 0 and 'did not finish' in out, out
        print('ok SFT refuses an unfinished checkpoint, even with --allow-weak-base')
        # SFT itself
        code, out = run([PY, 'sft_moe.py', '--config', str(tmp / 'sft.yaml'), '--min-base-tokens', '1000'])
        assert code == 0, out[-3000:]
        rowsl = [json.loads(l) for l in (tmp / 'sftout' / 'train_log.jsonl').read_text().splitlines()]
        assert rowsl[-1]['ce'] < rowsl[0]['ce'] * 0.6, rowsl
        ms = json.load(open(tmp / 'sftout' / ('step_%d' % rowsl[-1]['step']) / 'meta.json'))
        assert ms['stage'] == 'sft' and ms['completed'] and ms['parent'].endswith('step_40') and [h['stage'] for h in ms['stage_history']] == ['pretrain', 'sft'], ms
        print('ok SFT: ce %.3f -> %.3f, stamped stage sft with its parent' % (rowsl[0]['ce'], rowsl[-1]['ce']))

        # SFT must not touch the system prompt / user tokens: check masking on real prepared rows
        sft_rows = torch.load(tmp / 'sft' / 'train.pt')
        e = sft_rows[0]
        assert sum(1 for l in e['labels'] if l != IGNORE) == 3, e                 # 'a!' + <|end|>
        print('ok prepared rows carry loss on 3 tokens only (answer + end)')

        # mid-training
        mid_model = dict(model, max_seq_len=64, rope_theta=500000.0, attn_window=16, global_every=2)
        mid = {'status': 'runnable', 'stage': 'midtrain', 'init_from': str(tmp / 'pre'), 'data_dir': str(data), 'output_dir': str(tmp / 'mid'), 'model': mid_model,
               'seq_len': 64, 'micro_batch_size': 2, 'grad_accum': 1, 'max_steps': 20, 'lr': 0.001, 'warmup_steps': 2, 'log_every': 10, 'bf16': False, 'seed': 4}
        (tmp / 'mid.yaml').write_text(yaml.safe_dump(mid))
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'mid.yaml')])
        assert code != 0 and 'weakly pretrained' in out, out
        code, out = run([PY, 'train_moe_scratch.py', '--config', str(tmp / 'mid.yaml'), '--min-base-tokens', '1000'])
        assert code == 0, out[-3000:]
        mm = json.load(open(tmp / 'mid' / 'step_20' / 'meta.json'))
        assert mm['stage'] == 'midtrain' and mm['completed'] and mm['tokens'] == 40 * 128 + 20 * 2 * 64 and mm['model']['rope_theta'] == 500000.0, mm
        assert 'mid-training from' in out
        print('ok mid-training: longer sequences, larger rope_theta, tokens add up over the lineage:', mm['tokens'])
        # SFT can start from the mid-trained checkpoint, and the lineage shows the chain
        (tmp / 'sft2.yaml').write_text(yaml.safe_dump(dict(sft_cfg, init_from=str(tmp / 'mid'), output_dir=str(tmp / 'sft2out'), epochs=1)))
        code, out = run([PY, 'sft_moe.py', '--config', str(tmp / 'sft2.yaml'), '--allow-weak-base'])
        assert code == 0, out[-2000:]
        chain = stages.lineage(str(tmp / 'sft2out'))
        assert [m['stage'] for _, m in chain] == ['sft', 'midtrain', 'pretrain'], [m['stage'] for _, m in chain]
        code, out = run([PY, 'stages.py', 'lineage', str(tmp / 'sft2out')])
        assert code == 0 and out.count('\n') == 3, out
        print('ok lineage: sft <- midtrain <- pretrain')
        # SFT from an SFT checkpoint, and mid-training from an SFT checkpoint, are refused
        (tmp / 'sft3.yaml').write_text(yaml.safe_dump(dict(sft_cfg, init_from=str(tmp / 'sftout'), output_dir=str(tmp / 'sft3out'))))
        code, out = run([PY, 'sft_moe.py', '--config', str(tmp / 'sft3.yaml'), '--allow-weak-base'])
        assert code != 0 and 'cannot start from a "sft"' in out, out
        print('ok stage order enforced (no SFT on top of SFT)')

        # ── preference tuning (DPO): needs a finished SFT checkpoint; makes the model prefer the chosen answer ──
        pairs = []
        for w in ['a', 'b', 'c', 'd'] * 6:
            pairs.append({'system': 'You are Axiom.', 'messages': [{'role': 'user', 'content': f'say {w}'}], 'chosen': f'{w}!', 'rejected': f'{w}?? i do not know'})
        (tmp / 'pairs.jsonl').write_text('\n'.join(json.dumps(x) for x in pairs) + '\n')
        code, out = run([PY, 'prepare_dpo.py', '--input', str(tmp / 'pairs.jsonl'), '--pretrain-data', str(data), '--out', str(tmp / 'dpo'), '--max-len', '64'])
        assert code == 0 and 'train' in out, out
        dpo_cfg = {'init_from': str(tmp / 'sftout'), 'data_dir': str(tmp / 'dpo'), 'output_dir': str(tmp / 'dpoout'), 'micro_batch_size': 2, 'grad_accum': 1, 'epochs': 8, 'lr': 0.001, 'beta': 0.5, 'log_every': 1}
        (tmp / 'dpo.yaml').write_text(yaml.safe_dump(dpo_cfg))
        (tmp / 'dpo_bad.yaml').write_text(yaml.safe_dump(dict(dpo_cfg, init_from=str(tmp / 'pre'))))
        code, out = run([PY, 'dpo_moe.py', '--config', str(tmp / 'dpo_bad.yaml')])
        assert code != 0 and 'cannot start from a "pretrain"' in out, out
        print('ok DPO refuses a base that has not been supervised fine-tuned')
        code, out = run([PY, 'dpo_moe.py', '--config', str(tmp / 'dpo.yaml')])
        assert code == 0, out[-3000:]
        rl = [json.loads(l) for l in (tmp / 'dpoout' / 'train_log.jsonl').read_text().splitlines()]
        assert abs(rl[0]['dpo_loss'] - 0.6931) < 0.01 and abs(rl[0]['margin']) < 1e-3, rl[0]      # at step 1 the policy IS the reference: margin 0, loss ln 2
        assert rl[-1]['dpo_loss'] < rl[0]['dpo_loss'] * 0.7 and rl[-1]['pair_acc'] >= 0.9, rl
        last = [json.loads(l) for l in out.splitlines() if l.startswith('{"held_out_pair_accuracy"')][0]
        assert last['held_out_pair_accuracy'] is not None and last['held_out_pair_accuracy'] >= 0.75, last
        mp = json.load(open(tmp / 'dpoout' / ('step_%d' % rl[-1]['step']) / 'meta.json'))
        assert mp['stage'] == 'preference' and mp['completed'] and [m for m in [h['stage'] for h in mp['stage_history']]] == ['pretrain', 'sft', 'preference'], mp
        print('ok DPO: loss %.3f -> %.3f, pair accuracy %.2f, held-out %.2f, lineage pretrain > sft > preference' % (rl[0]['dpo_loss'], rl[-1]['dpo_loss'], rl[-1]['pair_acc'], last['held_out_pair_accuracy']))
    print('ALL PASS')


if __name__ == '__main__':
    main()
