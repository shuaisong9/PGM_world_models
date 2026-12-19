""" Shared pieces for training the controller in a dream.

    RewardHead   predicts the reward and the episode end of a transition from the memory
                 state after the action and the next latent: (state[0], z_{t+1}) -> (r_t, done_t)
    DreamEnv     a batched, GPU "environment" in which the memory model replaces CarRacing:
                 every step samples z_{t+1} ~ p(z' | h) and a reward from the RewardHead.

Works with any memory model that has initial_state / step / sample_next (original MDN-RNN,
lstm_mdrnn, ssm_mdrnn, diffusion models, ensembles, RSSM, KVAE memory).
"""
import glob
from os.path import join

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.misc import LSIZE, ASIZE, RSIZE, RED_SIZE
from models import VAE
from models.load_memory import load_memory, load_original_mdrnn

# CarRacing action box: steer [-1, 1], gas [0, 1], brake [0, 1]
ACT_LOW = torch.tensor([-1.0, 0.0, 0.0])
ACT_HIGH = torch.tensor([1.0, 1.0, 1.0])


def load_any_memory(logdir, name, device):
    if name == "original":
        model, _ = load_original_mdrnn(join(logdir, "mdrnn", "best.tar"), device)
    else:
        model, _ = load_memory(join(logdir, "memory", name, "best.tar"), device)
    return model.to(device).eval()


def load_vae(logdir, device):
    vae = VAE(3, LSIZE).to(device)
    ck = torch.load(join(logdir, "vae", "best.tar"), map_location=device, weights_only=False)
    vae.load_state_dict(ck["state_dict"])
    return vae.eval()


@torch.no_grad()
def encode_frames(vae, frames_uint8, device):
    """frames: (N, H, W, 3) uint8 numpy -> encoder means (N, LSIZE)."""
    x = torch.as_tensor(frames_uint8, device=device).permute(0, 3, 1, 2).float() / 255
    if x.shape[-1] != RED_SIZE:
        x = F.interpolate(x, size=RED_SIZE, mode="bilinear", align_corners=True)
    mu, _ = vae.encoder(x)
    return mu


def clip_actions(a):
    return torch.max(torch.min(a, ACT_HIGH.to(a.device)), ACT_LOW.to(a.device))


def rollout_files(data_dir, train=True):
    """Same files and split as data/loaders.py (ctallec): every <data_dir>/<subdir>/*.npz, last 600 = test."""
    import os
    files = [join(data_dir, sd, f) for sd in os.listdir(data_dir) if os.path.isdir(join(data_dir, sd))
             for f in os.listdir(join(data_dir, sd)) if f.endswith(".npz")]
    if not files:
        raise FileNotFoundError(f"no rollouts (*.npz) in subfolders of {data_dir}; pass --data_dir")
    return files[:-600] if train else files[-600:]


class RewardHead(nn.Module):
    """(memory features after the action, next latent) -> (reward, done logit)."""

    def __init__(self, feat_dim=RSIZE, latents=LSIZE, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim + latents, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 2))

    def forward(self, feat, z_next):
        out = self.net(torch.cat([feat, z_next], -1))
        return out[..., 0], out[..., 1]


class DreamEnv:
    """Batched dream. Episodes start from real first frames of training rollouts.

    step semantics match the real pipeline (utils/misc_memory.py):
        a_t = controller(z_t, state[0]);  state = M.step(a_t, z_t, state);
        z_{t+1} ~ M.sample_next(state, tau);  r_t, done_t ~ RewardHead(state[0], z_{t+1})
    """

    def __init__(self, memory, reward_head, vae, data_dir, device, tau=1.0, n_start_files=200,
                 sample_done=True, seed=0):
        self.M, self.R, self.device, self.tau, self.sample_done = memory, reward_head, device, tau, sample_done
        files = rollout_files(data_dir, train=True)
        rng = np.random.default_rng(seed)
        files = [files[i] for i in rng.permutation(len(files))[:n_start_files]]
        frames = np.stack([np.load(f)["observations"][0] for f in files])
        self.start_z = encode_frames(vae, frames, device)          # (n_start, LSIZE)
        self.ensemble = hasattr(memory, "members")

    @torch.no_grad()
    def rollout(self, W, b, n_episodes, time_limit=1000, start_idx=None):
        """W: (P, ASIZE, LSIZE + RSIZE), b: (P, ASIZE) controllers; each runs n_episodes dreams.
        Returns the imagined return of every episode, (P, n_episodes)."""
        P = W.size(0)
        B = P * n_episodes
        Wb = W.repeat_interleave(n_episodes, 0)                    # (B, A, D)
        bb = b.repeat_interleave(n_episodes, 0)
        if start_idx is None:
            start_idx = torch.randint(len(self.start_z), (B,), device=self.device)
        z = self.start_z[start_idx]
        state = self.M.initial_state(B, self.device)
        member = None
        if self.ensemble:                                          # one member per dream (PETS)
            member = torch.arange(B, device=self.device) % len(self.M.members)
        ret = torch.zeros(B, device=self.device)
        alive = torch.ones(B, dtype=torch.bool, device=self.device)
        for _ in range(time_limit):
            inp = torch.cat([z, state[0].float()], -1)
            a = clip_actions(torch.einsum("bad,bd->ba", Wb, inp) + bb)
            state = self.M.step(a, z, state)
            if member is None:
                z = self.M.sample_next(state, self.tau).float()
            else:
                zs = torch.stack([m.sample_next(s, self.tau) for m, s in zip(self.M.members, state[1])])
                z = zs[member, torch.arange(B, device=self.device)].float()
            r, d_logit = self.R(state[0].float(), z)
            ret = ret + r * alive
            if self.sample_done:
                done = torch.bernoulli(torch.sigmoid(d_logit)).bool()
            else:
                done = torch.sigmoid(d_logit) > 0.5
            alive = alive & ~done
            if not alive.any():
                break
        return ret.view(P, n_episodes)


def unflatten_controller(params, latents=LSIZE, recurrents=RSIZE, actions=ASIZE):
    """CMA-ES vectors (P, n) -> W (P, A, D), b (P, A); same order as utils.misc.flatten_parameters
    on models.Controller (fc.weight row-major, then fc.bias)."""
    D = latents + recurrents
    W = params[:, :actions * D].view(-1, actions, D)
    b = params[:, actions * D:actions * D + actions]
    return W, b