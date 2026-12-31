"""Build and batch multimodal training sequences for moe_model.py (text + images + speech in, text + speech out).

An example is an ordered list of segments:
  {'kind': 'text',      'ids': [...], 'loss': bool}        text tokens; loss=True means the model is trained to produce them
  {'kind': 'image',     'array': uint8 [3, H, W]}          one image (becomes image_tokens placeholders)
  {'kind': 'video',     'frames': [uint8 [3, H, W], ...]}  a clip as frames in time order: each frame is read like an image (the model sees them one after another)
  {'kind': 'audio_in',  'mel': float32 [n_mels, frames]}   one speech clip heard by the model (becomes audio_tokens(frames) placeholders)
  {'kind': 'audio_out', 'codes': int64 [frames, C], 'loss': bool}   speech the model says, as codec codes (<audio_out>, frames, </audio_out>)
  {'kind': 'image_out', 'codes': int64 [image_grid^2] (or [grid, grid]), 'loss': bool}   a picture the model draws, as image-codec codes in raster order
                                                    (<image_out>, one position per code, </image_out>); needs image_gen. Put the text prompt BEFORE it.

`build_example` turns that into token ids, next-token targets and the media tensors; `collate` pads a list of examples into one batch.
"""
from __future__ import annotations

import numpy as np
import torch

from moe_model import MoEConfig


def build_example(segments, cfg: MoEConfig) -> dict:
    sp = cfg.special
    ids, kind, loss = [], [], []                  # kind: 't' text, 'i' image, 'a' audio_in, 'f' speech frame, 'g' drawn-image token
    images, mels, frame_codes, draw_codes = [], [], {}, {}
    expanded = []
    for seg in segments:
        if seg['kind'] == 'video':
            if not len(seg['frames']):
                raise ValueError('a video needs at least one frame')
            expanded += [{'kind': 'image', 'array': f} for f in seg['frames']]
        else:
            expanded.append(seg)
    for seg in expanded:
        k = seg['kind']
        if k == 'text':
            for t in seg['ids']:
                if t >= min(sp.values()):
                    raise ValueError('text id collides with the reserved media ids')
            ids += list(seg['ids']); kind += ['t'] * len(seg['ids']); loss += [bool(seg.get('loss'))] * len(seg['ids'])
        elif k == 'image':
            n = cfg.image_tokens
            ids += [sp['image']] * n; kind += ['i'] * n; loss += [False] * n; images.append(np.asarray(seg['array'], dtype=np.uint8))
        elif k == 'audio_in':
            n = cfg.audio_tokens(seg['mel'].shape[1])
            ids += [sp['audio_in']] * n; kind += ['a'] * n; loss += [False] * n; mels.append(np.asarray(seg['mel'], dtype=np.float32))
        elif k == 'audio_out':
            codes = np.asarray(seg['codes'], dtype=np.int64)
            if codes.ndim != 2 or codes.shape[1] != cfg.audio_codebooks or codes.max() >= cfg.audio_codebook_size or codes.min() < 0:
                raise ValueError(f'audio codes must be [frames, {cfg.audio_codebooks}] with values below {cfg.audio_codebook_size}')
            lf = bool(seg.get('loss', True))
            ids.append(sp['audio_out']); kind.append('t'); loss.append(lf)                       # start marker (a text-vocabulary token)
            for row in codes:
                frame_codes[len(ids)] = row
                ids.append(sp['audio_out']); kind.append('f'); loss.append(lf)                   # placeholder id; its input is the code frame
            ids.append(sp['audio_end']); kind.append('t'); loss.append(lf)                       # end marker
        elif k == 'image_out':
            if not cfg.image_gen:
                raise ValueError('an image_out segment needs image_gen: true in the model config')
            codes = np.asarray(seg['codes'], dtype=np.int64).reshape(-1)
            if len(codes) != cfg.image_out_tokens or codes.max() >= cfg.image_codebook_size or codes.min() < 0:
                raise ValueError(f'image codes must be {cfg.image_out_tokens} values (a {cfg.image_grid} x {cfg.image_grid} grid) below {cfg.image_codebook_size}')
            lf = bool(seg.get('loss', True))
            ids.append(sp['image_out']); kind.append('t'); loss.append(lf)                       # start marker (a text-vocabulary token)
            for c in codes:
                draw_codes[len(ids)] = int(c)
                ids.append(sp['image_out']); kind.append('g'); loss.append(lf)                   # placeholder id; its input is the image code
            ids.append(sp['image_end']); kind.append('t'); loss.append(lf)                       # end marker
        else:
            raise ValueError('unknown segment kind ' + str(k))
    T, C = len(ids), cfg.audio_codebooks
    targets = [-100] * T
    atargets = np.full((T, C), -100, dtype=np.int64)
    acodes = np.full((T, C), -1, dtype=np.int64)
    icodes, itargets = np.full(T, -1, dtype=np.int64), np.full(T, -100, dtype=np.int64)
    for p in range(T - 1):
        q = p + 1
        if loss[q] and kind[q] == 't':
            targets[p] = ids[q]
        elif loss[q] and kind[q] == 'f':
            atargets[p] = frame_codes[q]
            targets[p] = ids[q]                     # the text head learns 'another speech frame follows' (id <audio_out>); the end marker says 'stop'
        elif loss[q] and kind[q] == 'g':
            itargets[p] = draw_codes[q]
            targets[p] = ids[q]                     # likewise: id <image_out> = 'another image token follows', </image_out> = 'the picture is done'
    for p, row in frame_codes.items():
        acodes[p] = row
    for p, c in draw_codes.items():
        icodes[p] = c
    return {'ids': np.asarray(ids, dtype=np.int64), 'targets': np.asarray(targets, dtype=np.int64), 'audio_codes': acodes, 'audio_targets': atargets, 'image_codes': icodes, 'image_targets': itargets,
            'images': images, 'mels': mels}


def collate(examples, cfg: MoEConfig, device='cpu'):
    T = max(len(e['ids']) for e in examples)
    B, C = len(examples), cfg.audio_codebooks
    ids = np.zeros((B, T), dtype=np.int64); tg = np.full((B, T), -100, dtype=np.int64)
    ac = np.full((B, T, C), -1, dtype=np.int64); at = np.full((B, T, C), -100, dtype=np.int64)
    ic = np.full((B, T), -1, dtype=np.int64); it = np.full((B, T), -100, dtype=np.int64)
    for i, e in enumerate(examples):
        n = len(e['ids'])
        ids[i, :n], tg[i, :n], ac[i, :n], at[i, :n] = e['ids'], e['targets'], e['audio_codes'], e['audio_targets']
        if 'image_codes' in e:                              # examples saved before image generation existed do not have these
            ic[i, :n], it[i, :n] = e['image_codes'], e['image_targets']
    media = {}
    imgs = [a for e in examples for a in e['images']]
    mels = [m for e in examples for m in e['mels']]
    if imgs:
        media['images'] = torch.from_numpy(np.stack(imgs)).float().div(255.0).to(device)
    if mels:
        F_ = max(m.shape[1] for m in mels)
        if any(m.shape[1] != F_ for m in mels):
            raise ValueError('audio clips in one batch must have the same number of frames (prepare_multimodal.py pads them)')
        media['mels'] = torch.from_numpy(np.stack(mels)).to(device)
    if (ac[..., 0] >= 0).any():
        media['audio_codes'] = torch.from_numpy(ac).to(device)
        media['audio_targets'] = torch.from_numpy(at).to(device)
    if (ic >= 0).any():
        media['image_codes'] = torch.from_numpy(ic).to(device)
        media['image_targets'] = torch.from_numpy(it).to(device)
    return torch.from_numpy(ids).to(device), torch.from_numpy(tg).to(device), media
