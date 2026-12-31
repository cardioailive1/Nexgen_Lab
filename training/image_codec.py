"""Image codec: turns a picture into a grid of discrete codes (so Axiom can learn to write pictures) and codes back into a picture.

  VQCodec   a small VQ-VAE trained here: a convolutional encoder shrinks the picture by `downsample`, each position snaps to the nearest of `codebook_size`
            learned vectors, and a convolutional decoder redraws the picture from those. image_size / downsample = the grid (image_grid) the model writes.
            It is a SMALL, from-scratch codec: fine for the proof (shapes, colours, simple scenes) but it blurs detail. Real picture quality needs a much bigger,
            properly trained tokenizer (an open VQGAN-style one, or one trained here for days on millions of images) with the same interface. None was run here.
Interface (any codec that has it can be used):   codec.image_size, codec.grid, codec.codebook_size
    encode(uint8 [3, H, W]) -> int64 [grid * grid]      decode(int64 [grid * grid] or [grid, grid]) -> uint8 [3, H, W]
The model's config must match: image_grid = codec.grid, image_codebook_size = codec.codebook_size.

  python image_codec.py train --images folder/ --out codec.pt --image-size 64 --downsample 8 --codebook-size 1024 --steps 20000
Only train on pictures you have the right to use.
"""
from __future__ import annotations

import struct
import sys
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _res(c):
    return nn.Sequential(nn.GroupNorm(8 if c % 8 == 0 else 1, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8 if c % 8 == 0 else 1, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))


class _Stage(nn.Module):
    def __init__(self, c):
        super().__init__(); self.f = _res(c)

    def forward(self, x):
        return x + self.f(x)


class VQCodec(nn.Module):
    def __init__(self, image_size=64, downsample=8, codebook_size=1024, width=64, code_dim=32, commit=0.25):
        super().__init__()
        if image_size % downsample or downsample & (downsample - 1):
            raise ValueError('image_size must divide by downsample, which must be a power of two')
        self.image_size, self.downsample, self.codebook_size, self.code_dim, self.commit = image_size, downsample, codebook_size, code_dim, commit
        self.grid = image_size // downsample
        n = int(np.log2(downsample))
        enc, c = [nn.Conv2d(3, width, 3, padding=1)], width
        for _ in range(n):
            enc += [nn.Conv2d(c, c, 4, stride=2, padding=1), nn.SiLU(), _Stage(c)]
        enc += [nn.Conv2d(c, code_dim, 1)]
        self.enc = nn.Sequential(*enc)
        dec = [nn.Conv2d(code_dim, c, 3, padding=1), _Stage(c)]
        for _ in range(n):
            dec += [nn.ConvTranspose2d(c, c, 4, stride=2, padding=1), nn.SiLU(), _Stage(c)]
        dec += [nn.GroupNorm(8 if c % 8 == 0 else 1, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1)]
        self.dec = nn.Sequential(*dec)
        self.codebook = nn.Parameter(torch.randn(codebook_size, code_dim) * 0.1)

    def _quantise(self, z):                                    # z [B, D, g, g]
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.code_dim)
        d = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.codebook.t() + self.codebook.pow(2).sum(1)[None]
        idx = d.argmin(1)
        q = self.codebook[idx].view(z.shape[0], self.grid, self.grid, self.code_dim).permute(0, 3, 1, 2)
        return idx.view(z.shape[0], -1), q

    def forward(self, x):
        """x float [B,3,H,W] in [0,1]. Returns (reconstruction, loss, indices)."""
        z = self.enc(x * 2 - 1)
        idx, q = self._quantise(z)
        loss_q = F.mse_loss(q, z.detach()) + self.commit * F.mse_loss(z, q.detach())
        qs = z + (q - z).detach()                              # straight-through
        r = (self.dec(qs) + 1) / 2
        return r, F.mse_loss(r, x) + loss_q, idx

    @torch.no_grad()
    def revive_dead_codes(self, used, z):
        """Re-seed the codes that were not used (`used`: bool [codebook_size]) from encoder outputs `z` of the current batch. Stops the codebook collapsing."""
        dead = (~used.to(z.device)).nonzero().flatten()
        if len(dead):
            flat = z.permute(0, 2, 3, 1).reshape(-1, self.code_dim)
            pick = flat[torch.randint(0, len(flat), (len(dead),), device=z.device)]
            self.codebook[dead] = pick + 0.01 * torch.randn_like(pick)
        return len(dead)

    def fit(self, images, steps=2000, batch_size=32, lr=2e-3, seed=0, log_every=0, revive_every=50):
        """images: uint8 array [N,3,H,W]. Trains in place; returns the final reconstruction error (mean squared, pixels in 0..1)."""
        g = torch.Generator().manual_seed(seed)
        data = torch.from_numpy(np.asarray(images)).float().div(255.0)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.train()
        seen = torch.zeros(self.codebook_size, dtype=torch.bool)
        last = float('nan')
        for s in range(steps):
            x = data[torch.randint(0, len(data), (min(batch_size, len(data)),), generator=g)]
            r, loss, idx = self(x)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            seen[idx.unique().cpu()] = True
            if revive_every and (s + 1) % revive_every == 0 and s + 1 < steps * 0.8:
                with torch.no_grad():
                    self.revive_dead_codes(seen, self.enc(x * 2 - 1))
                seen[:] = False
            last = float(F.mse_loss(r.detach(), x))
            if log_every and (s + 1) % log_every == 0:
                print(f'codec step {s + 1}/{steps}: reconstruction error {last:.5f}', flush=True)
        self.eval()
        return last

    @torch.no_grad()
    def encode(self, image):
        x = torch.from_numpy(np.asarray(image, dtype=np.uint8)).float().div(255.0).unsqueeze(0)
        self.eval()
        idx, _ = self._quantise(self.enc(x.to(self.codebook.device) * 2 - 1))
        return idx[0].cpu().numpy().astype(np.int64)

    @torch.no_grad()
    def decode(self, codes):
        c = torch.as_tensor(np.asarray(codes), dtype=torch.long, device=self.codebook.device).reshape(1, -1)
        if c.shape[1] != self.grid ** 2:
            raise ValueError(f'expected {self.grid ** 2} codes, got {c.shape[1]}')
        q = self.codebook[c.clamp(0, self.codebook_size - 1)].view(1, self.grid, self.grid, self.code_dim).permute(0, 3, 1, 2)
        self.eval()
        return (((self.dec(q) + 1) / 2).clamp(0, 1)[0] * 255).round().byte().cpu().numpy()

    def save(self, path):
        torch.save({'config': dict(image_size=self.image_size, downsample=self.downsample, codebook_size=self.codebook_size, width=self.enc[0].out_channels,
                                   code_dim=self.code_dim, commit=self.commit), 'state': self.state_dict()}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = cls(**ck['config']); m.load_state_dict(ck['state'])
        return m.to(device).eval()


def get_codec(name, device='cpu'):
    """`name` is the path of a VQCodec checkpoint saved with VQCodec.save. (Other codecs can be added here as long as they have the interface above.)"""
    return VQCodec.load(name, device)


def write_png(path, image):
    """uint8 [3,H,W] -> a .png file, with no imaging library needed."""
    a = np.asarray(image, dtype=np.uint8).transpose(1, 2, 0)
    h, w, _ = a.shape
    raw = b''.join(b'\x00' + a[y].tobytes() for y in range(h))
    def chunk(t, d):
        c = struct.pack('>I', len(d)) + t + d
        return c + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


def load_images(folder, size):
    """All .png/.jpg/.jpeg/.webp pictures of a folder, squashed to size x size, as uint8 [N,3,size,size] (needs Pillow)."""
    from pathlib import Path
    from PIL import Image
    out = []
    for p in sorted(Path(folder).rglob('*')):
        if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp'):
            out.append(np.asarray(Image.open(p).convert('RGB').resize((size, size)), dtype=np.uint8).transpose(2, 0, 1))
    if not out:
        raise SystemExit(f'no pictures found in {folder}')
    return np.stack(out)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['train']); ap.add_argument('--images', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--image-size', type=int, default=64); ap.add_argument('--downsample', type=int, default=8); ap.add_argument('--codebook-size', type=int, default=1024)
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch-size', type=int, default=32); ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    imgs = load_images(a.images, a.image_size)
    m = VQCodec(a.image_size, a.downsample, a.codebook_size).to(a.device)
    err = m.fit(imgs, a.steps, a.batch_size, log_every=max(1, a.steps // 20))
    m.save(a.out)
    print(f'saved {a.out}: grid {m.grid} x {m.grid}, {m.codebook_size} codes, reconstruction error {err:.5f}. Model config: image_grid {m.grid}, image_codebook_size {m.codebook_size}')


if __name__ == '__main__':
    main()
