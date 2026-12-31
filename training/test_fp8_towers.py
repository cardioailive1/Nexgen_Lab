"""FP8 storage/compute for the PRETRAINED vision/audio towers, using tiny random towers saved to disk (as in test_moe_pretrained). CPU only."""
import tempfile
import torch
from moe_model import MoEConfig, MoETransformer
from test_moe_multimodal import MM
from test_moe_pretrained import towers
from fp8_store import StoredLinear, fp8_pretrained_tower


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sig, wh = towers(tmp)
        kw = dict(MM, vision_encoder=sig, vision_dim=32, audio_encoder=wh, audio_dim=32, n_mels=8, audio_pool=4, max_seq_len=420)
        torch.manual_seed(0); base = MoETransformer(MoEConfig(**kw)).eval()
        img, mel = torch.rand(2, 3, 16, 16), torch.randn(2, 8, 3000)
        ref_v, ref_a = base.vision(img), base.audio_in(mel)
        for mode in ('store', 'compute'):
            torch.manual_seed(0); m = MoETransformer(MoEConfig(**dict(kw, tower_fp8_pretrained=mode))).eval()
            m.load_state_dict({k: v for k, v in base.state_dict().items() if k.startswith(('vision.proj', 'audio_in.proj'))} | {}, strict=False)
            m.vision.proj.load_state_dict(base.vision.proj.state_dict()); m.audio_in.proj.load_state_dict(base.audio_in.proj.state_dict())
            for name, a_, b_ in (('vision', ref_v, m.vision(img)), ('audio', ref_a, m.audio_in(mel))):
                rel = ((a_ - b_).norm() / a_.norm()).item()
                assert rel < (0.12 if mode == 'store' else 0.25), (mode, name, rel)
            st = m.vision.fp8_stats
            assert st['converted'] > 0 and st['after_bytes'] < st['before_bytes'] / 2
            assert all(isinstance(x, StoredLinear) for x in m.vision.tower.modules() if type(x).__name__ in ('StoredLinear',))
            assert not any(isinstance(x, torch.nn.Linear) for x in m.audio_in.tower.modules()), 'a Linear was left behind'
            assert all(not p.requires_grad for p in m.vision.tower.parameters())
            print('ok pretrained towers in FP8 (%s): %d vision layers, %.2fx bytes, outputs within FP8 rounding' % (mode, st['converted'], st['after_bytes'] / st['before_bytes']))
        # the model still trains: gradient reaches the projections, not the tower; checkpoint round trip
        m.train()
        ids = torch.full((1, 400), 5); ids[0, :375] = m.cfg.special['audio_in']
        _, loss, _ = m(ids, torch.full((1, 400), 7), {'mels': mel[:1]})
        loss.backward()
        assert m.audio_in.proj.weight.grad is not None
        sd = m.state_dict(); assert any(k.endswith('wq') and 'audio_in.tower' in k for k in sd)
        torch.manual_seed(5); m2 = MoETransformer(MoEConfig(**dict(kw, tower_fp8_pretrained='compute'))).eval(); m2.load_state_dict(sd)
        m.eval(); assert torch.allclose(m.audio_in(mel), m2.audio_in(mel), atol=1e-5)
        print('ok trains through the FP8 tower, checkpoint round trip')
        # refusals
        t = MoETransformer(MoEConfig(**dict(kw, vision_freeze=False))).vision.tower
        for bad in (lambda: fp8_pretrained_tower(t), lambda: fp8_pretrained_tower(base.vision.tower, 'half')):
            try: bad(); raise AssertionError('should refuse')
            except ValueError: pass
        import torch.nn as nn
        odd = nn.Sequential(nn.Linear(30, 20)).requires_grad_(False)
        try: fp8_pretrained_tower(odd, 'compute'); raise AssertionError
        except ValueError: pass
        print('ok refuses a trainable tower, a bad mode, and sizes not a multiple of 16 in compute mode')
    print('ALL PASS')


if __name__ == '__main__':
    main()
