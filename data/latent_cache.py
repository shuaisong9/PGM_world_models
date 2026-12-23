"""VAE-latent cache for memory training: encode every rollout once, then train from memory-mapped arrays.

    python -m data.latent_cache --data_dir DATA --vae LOGDIR/vae/best.tar --out DATA/latents

Per split, <out>/<split>/ holds mu.npy, logsigma.npy (frames, LSIZE) float32, actions.npy (frames, ASIZE),
rewards.npy, terminals.npy (frames,) float32, offsets.npy (files + 1,) int64 and files.json (rollout paths,
in split_files order); <out>/meta.json names the VAE (path, epoch, precision). Rollout k is rows offsets[k]:offsets[k+1].
"""
import argparse
import json
import os
from bisect import bisect
from os.path import join

import numpy as np
import torch
import torch.nn.functional as f
import torch.utils.data

from data.split import SPLITS, split_files
from models.vae import VAE
from utils.misc import LSIZE, RED_SIZE, SIZE


@torch.no_grad()
def encode_frames(vae: VAE, frames: np.ndarray, device: torch.device, batch: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """uint8 (T, SIZE, SIZE, 3) -> mu, logsigma (T, LSIZE), with the transform memory_training uses."""
    mus, logsigmas = [], []
    for i in range(0, len(frames), batch):
        x = torch.from_numpy(frames[i:i + batch]).to(device).permute(0, 3, 1, 2).contiguous().float() / 255
        x = f.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE, mode='bilinear', align_corners=True)
        mu, logsigma = vae.encoder(x)
        mus.append(mu.cpu().numpy())
        logsigmas.append(logsigma.cpu().numpy())
    return np.concatenate(mus), np.concatenate(logsigmas)


def build_split(vae: VAE, data_dir: str, split: str, out: str, device: torch.device) -> None:
    files = split_files(data_dir, split)
    lengths = []
    for fn in files:
        with np.load(fn) as d:
            lengths.append(d['rewards'].shape[0])
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    n = int(offsets[-1])
    os.makedirs(out, exist_ok=True)
    tmp = {}
    for name, width in (('mu', LSIZE), ('logsigma', LSIZE), ('actions', None), ('rewards', 0), ('terminals', 0)):
        if name == 'actions':
            with np.load(files[0]) as d:
                width = d['actions'].shape[1]
        shape = (n, width) if width else (n,)
        tmp[name] = np.lib.format.open_memmap(join(out, f'{name}.tmp.npy'), mode='w+', dtype=np.float32, shape=shape)
    for k, fn in enumerate(files):
        a, b = offsets[k], offsets[k + 1]
        with np.load(fn) as d:
            tmp['mu'][a:b], tmp['logsigma'][a:b] = encode_frames(vae, d['observations'], device)
            for key in ('actions', 'rewards', 'terminals'):
                tmp[key][a:b] = d[key]
        if k % 500 == 0:
            print(f"{split}: {k}/{len(files)}", flush=True)
    for name, arr in tmp.items():
        arr.flush()
        del arr
        os.replace(join(out, f'{name}.tmp.npy'), join(out, f'{name}.npy'))
    np.save(join(out, 'offsets.npy'), offsets)
    with open(join(out, 'files.json'), 'w') as fh:
        json.dump(files, fh)


class LatentSequenceDataset(torch.utils.data.Dataset):
    """Cached counterpart of RolloutSequenceDataset: same buffer API (_files, _buffer_size, load_next_buffer)
    and the same (obs, action, reward, terminal, next_obs) indexing, with obs/next_obs the VAE posterior
    stats (seq_len, 2 * LSIZE) = [mu, logsigma] instead of frames. Arrays are memory-mapped (shared page cache)."""

    def __init__(self, cache_dir: str, seq_len: int, buffer_size: int = 200, split: str = 'train') -> None:
        d = join(cache_dir, split)
        self._seq_len = seq_len
        self._arrays = {k: np.load(join(d, f'{k}.npy'), mmap_mode='r')
                        for k in ('mu', 'logsigma', 'actions', 'rewards', 'terminals')}
        self._offsets = np.load(join(d, 'offsets.npy'))
        with open(join(d, 'files.json')) as fh:
            self._index = {fn: k for k, fn in enumerate(json.load(fh))}
        self._files = list(self._index)
        self._buffer_size = min(buffer_size, len(self._files))
        self._buffer_index = 0
        self._buffer_starts: list[int] = []
        self._cum_size: list[int] | None = None

    def load_next_buffer(self) -> None:
        names = self._files[self._buffer_index:self._buffer_index + self._buffer_size]
        self._buffer_index = (self._buffer_index + self._buffer_size) % len(self._files)
        self._buffer_starts, self._cum_size = [], [0]
        for fn in names:
            k = self._index[fn]
            a, b = int(self._offsets[k]), int(self._offsets[k + 1])
            self._buffer_starts.append(a)
            self._cum_size.append(self._cum_size[-1] + (b - a) - self._seq_len)

    def __len__(self) -> int:
        if not self._cum_size:
            self.load_next_buffer()
        return self._cum_size[-1]

    def __getitem__(self, i: int):
        file_index = bisect(self._cum_size, i) - 1
        a = self._buffer_starts[file_index] + i - self._cum_size[file_index]
        s = self._seq_len
        stats = np.concatenate([self._arrays['mu'][a:a + s + 1], self._arrays['logsigma'][a:a + s + 1]], axis=1)
        action, reward, terminal = (np.array(self._arrays[k][a + 1:a + s + 1]) for k in ('actions', 'rewards', 'terminals'))
        return stats[:-1], action, reward, terminal, stats[1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--vae', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', nargs='+', default=list(SPLITS))
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vae = VAE(3, LSIZE).to(device).eval()
    state = torch.load(args.vae, map_location=device)
    vae.load_state_dict(state['state_dict'])
    os.makedirs(args.out, exist_ok=True)
    with open(join(args.out, 'meta.json'), 'w') as fh:
        json.dump({'vae': args.vae, 'epoch': state['epoch'], 'precision': float(state['precision'])}, fh)
    for split in args.splits:
        build_split(vae, args.data_dir, split, join(args.out, split), device)


if __name__ == '__main__':
    main()
