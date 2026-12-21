"""CPU tests for the optional pretrained eyes (SigLIP-style) and ears (Whisper-style) using tiny randomly initialised towers saved to disk
(the real checkpoints cannot be downloaded in the test sandbox). Run: python3 test_moe_pretrained.py"""
import tempfile

import numpy as np
import torch
from transformers import SiglipVisionConfig, SiglipVisionModel, WhisperConfig, WhisperModel

from mm_data import build_example, collate
from moe_model import MoEConfig, MoETransformer, count_params
from test_moe_multimodal import MM, example, ASK_IMG

CLASSES = 4


def towers(tmp):
    torch.manual_seed(11)
    SiglipVisionModel(SiglipVisionConfig(image_size=16, patch_size=8, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)).save_pretrained(f'{tmp}/sig')
    WhisperModel(WhisperConfig(num_mel_bins=8, d_model=32, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=64, decoder_layers=1, decoder_attention_heads=2,
                               decoder_ffn_dim=64, vocab_size=60000, max_source_positions=1500, max_target_positions=32)).save_pretrained(f'{tmp}/wh')
    return f'{tmp}/sig', f'{tmp}/wh'


def tower_sum(m):
    return float(sum(p.double().sum() for p in m.vision.tower.parameters()))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sig, wh = towers(tmp)
        kw = dict(MM, vision_encoder=sig, vision_dim=32, audio_encoder=wh, audio_dim=32, n_mels=8, audio_pool=4, max_seq_len=420)
        cfg = MoEConfig(**kw)
        assert cfg.audio_tokens(3000) == 375 and cfg.image_tokens == 4
        torch.manual_seed(0)
        m = MoETransformer(cfg)
        saved = float(sum(p.double().sum() for p in SiglipVisionModel.from_pretrained(sig).parameters()))
        assert abs(tower_sum(m) - saved) < 1e-6, 'the random initialisation overwrote the pretrained weights'
        tower_params = sum(p.numel() for p in list(m.vision.tower.parameters()) + list(m.audio_in.tower.parameters()))
        actual = sum(p.numel() for p in m.parameters())
        assert actual - tower_params == count_params(cfg)['total'], (actual - tower_params, count_params(cfg)['total'])
        assert not any(p.requires_grad for p in m.vision.tower.parameters()) and m.vision.proj.weight.requires_grad
        print('ok pretrained towers load, are not overwritten by the random init, are frozen, and the parameter count (projections only) matches')

        mel = torch.randn(2, 8, 3000)
        a = m.audio_in(mel)
        assert a.shape == (2, 375, cfg.d_model), a.shape
        ids = torch.full((1, 400), 5)
        ids[0, :375] = cfg.special['audio_in']
        _, loss, _ = m(ids, torch.full((1, 400), 7), {'mels': mel[:1]})
        loss.backward()
        assert m.audio_in.proj.weight.grad is not None and all(p.grad is None for p in m.audio_in.tower.parameters())
        print('ok pretrained ears: 30 s of audio becomes 375 tokens, gradient reaches the projection only')

        # the brain learns to use the frozen pretrained eyes
        cfg2 = MoEConfig(**dict(MM, vision_encoder=sig, vision_dim=32))
        torch.manual_seed(1)
        m2 = MoETransformer(cfg2)
        before = tower_sum(m2)
        opt = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=3e-3)
        rng = np.random.default_rng(0)
        for step in range(200):
            c = rng.integers(0, CLASSES, 8)
            ids, tg, media = collate([example('eyes', int(k), rng) for k in c], cfg2)
            _, loss, _ = m2(ids, tg, media)
            opt.zero_grad(); loss.backward(); opt.step()
        assert abs(tower_sum(m2) - before) < 1e-9, 'the frozen tower changed'
        m2.eval()
        ok = 0
        for c in range(CLASSES):
            for _ in range(8):
                ids, tg, media = collate([example('eyes', c, rng)], cfg2)
                pos = int((tg[0] != -100).nonzero()[0])
                ok += int(m2(ids, None, media)[0, pos].argmax()) == 10 + c
        assert ok >= 30, ok
        print('ok it names the picture through the frozen pretrained eyes: %d/32 on new pictures' % ok)
    print('pretrained encoder tests passed')


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
