""" Shared pieces for training the controller in a dream.

    RewardHead   predicts the probability that a transition reaches a new track tile, from the memory
                 state after the action and the latents before and after it: (state[0], z_t, z_{t+1}) -> E[r_t]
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
    if name.startswith("pixel_"):                     # Experiment 9 pixel RSSM (models/pixel_rssm_memory.py)
        from models.pixel_rssm_memory import load_pixel_rssm
        return load_pixel_rssm(logdir, name, device)[0]
    if name == "original":
        model, _ = load_original_mdrnn(join(logdir, "mdrnn", "best.tar"), device)
    else:
        model, _ = load_memory(join(logdir, "memory", name, "best.tar"), device)
    return model.to(device).eval()


def load_vae(logdir, device, memory=None):
    """The World Models VAE; for a pixel RSSM, its own frame encoder (posterior over s with h = 0)."""
    if memory is not None and memory.startswith("pixel_"):
        from models.pixel_rssm_memory import load_pixel_rssm
        return load_pixel_rssm(logdir, memory, device)[1]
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
    mu, _ = vae.encoder(x.contiguous())       # permute() leaves x non-contiguous; the encoder uses view()
    return mu


def clip_actions(a):
    return torch.max(torch.min(a, ACT_HIGH.to(a.device)), ACT_LOW.to(a.device))


def rollout_files(data_dir, train=True):
    """Same files and split as data/loaders.py: <data_dir>/split.json when it exists (train or test), otherwise
    the original rule (every <data_dir>/<subdir>/*.npz in directory order, last 600 = test)."""
    import os
    if os.path.exists(join(data_dir, "split.json")):
        from data.split import split_files
        return split_files(data_dir, "train" if train else "test")
    files = [join(data_dir, sd, f) for sd in os.listdir(data_dir) if os.path.isdir(join(data_dir, sd))
             for f in os.listdir(join(data_dir, sd)) if f.endswith(".npz")]
    if not files:
        raise FileNotFoundError(f"no rollouts (*.npz) in subfolders of {data_dir}; pass --data_dir")
    if len(files) <= 600:                    # tiny datasets (tests): use everything
        return files
    return files[:-600] if train else files[-600:]


class RewardHead(nn.Module):
    """CarRacing reward is -0.1 per frame plus about +2.8 when the car reaches a new track tile (about 1% of steps
    in our rollouts). So we predict the EVENT "new tile" as a probability, from the memory features after the action
    and the latent before and after it (the motion of the road between z_t and z_{t+1} is the visible cue):
        p_t = sigmoid(f(feat_{t+1}, z_t, z_{t+1})),    E[r_t] = r_neg + p_t (r_pos - r_neg).
    Episodes in the data end only at the 1000-step limit, so there is no done prediction: dreams run 1000 steps."""

    def __init__(self, feat_dim=RSIZE, latents=LSIZE, hidden=256, r_neg=-0.1, r_pos=2.8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim + 2 * latents, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.register_buffer("r_neg", torch.tensor(float(r_neg)))
        self.register_buffer("r_pos", torch.tensor(float(r_pos)))

    def logit(self, feat, z, z_next):
        return self.net(torch.cat([feat, z, z_next], -1)).squeeze(-1)

    def expected_reward(self, feat, z, z_next):
        return self.r_neg + torch.sigmoid(self.logit(feat, z, z_next)) * (self.r_pos - self.r_neg)


def _map_state(fn, state):
    if torch.is_tensor(state):
        return fn(state)
    if isinstance(state, (tuple, list)):
        return type(state)(_map_state(fn, x) for x in state)
    return state


def _rows_finite(state, B):
    ok = torch.ones(B, dtype=torch.bool)
    def chk(x):
        nonlocal ok
        if x.is_floating_point() and x.dim() >= 1 and x.size(0) == B:
            ok = ok.to(x.device) & torch.isfinite(x.reshape(B, -1)).all(1)
        return x
    _map_state(chk, state)
    return ok


def _reset_rows(state, init, rows):
    """Replace the batch rows `rows` (bool, B) of every batch-first tensor in `state` by those of `init`."""
    if torch.is_tensor(state):
        if state.dim() >= 1 and state.size(0) == rows.numel() and state.shape == init.shape:
            return torch.where(rows.view(-1, *[1] * (state.dim() - 1)), init, state)
        return state
    if isinstance(state, (tuple, list)):
        return type(state)(_reset_rows(s_, i_, rows) for s_, i_ in zip(state, init))
    return state


class DreamEnv:
    """Batched dream. Episodes start from real first frames of training rollouts.

    step semantics match the real pipeline (utils/misc_memory.py):
        a_t = controller(z_t, state[0]);  state = M.step(a_t, z_t, state);
        z_{t+1} ~ M.sample_next(state, tau);  r_t = E[r | state[0], z_t, z_{t+1}] from the RewardHead
    """

    def __init__(self, memory, reward_head, vae, data_dir, device, tau=1.0, n_start_files=200,
                 seed=0):
        self.M, self.R, self.device, self.tau = memory, reward_head, device, tau
        self.n_broken, self.n_episodes = 0, 0          # dreams cut short by a numerical blow-up of the model
        files = rollout_files(data_dir, train=True)
        rng = np.random.default_rng(seed)
        files = [files[i] for i in rng.permutation(len(files))[:n_start_files]]
        frames = np.stack([np.load(f)["observations"][0] for f in files])
        self.start_z = encode_frames(vae, frames, device)          # (n_start, LSIZE)
        self.ensemble = hasattr(memory, "members")
        # bounds beyond which a dream state is treated as a numerical blow-up (real latents are ~N(0, 1))
        self.z_max = max(10.0, 3 * float(self.start_z.abs().max()))
        self.feat_max = 1e3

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
        broken = torch.zeros(B, dtype=torch.bool, device=self.device)
        init = None
        for _ in range(time_limit):
            inp = torch.cat([z, state[0].float()], -1)
            a = clip_actions(torch.einsum("bad,bd->ba", Wb, inp) + bb)
            state = self.M.step(a, z, state)
            if member is None:
                z_next = self.M.sample_next(state, self.tau).float()
            else:
                zs = torch.stack([m.sample_next(s, self.tau) for m, s in zip(self.M.members, state[1])])
                z_next = zs[member, torch.arange(B, device=self.device)].float()
            # numerical blow-up of the model's state (seen with the KVAE under unstable regimes): the dream of
            # that episode is over; it keeps paying the per-frame -0.1 (no tiles), so breaking the model never pays
            # "broken" = not finite, or so large that it is meaningless: a KVAE belief can grow huge in float64
            # before it overflows, and then becomes inf in the float32 reward head (NaN rewards) or saturates it
            # (a tile every step), which CMA-ES would exploit
            feat = state[0].float()
            ok = _rows_finite(state, B).to(self.device) & torch.isfinite(z_next).all(-1) & torch.isfinite(feat).all(-1)
            ok &= (z_next.abs().amax(-1) <= self.z_max) & (feat.abs().amax(-1) <= self.feat_max)
            bad = ~ok & ~broken
            if bad.any():
                broken |= bad
                init = init if init is not None else self.M.initial_state(B, self.device)
                state = _reset_rows(state, init, broken)
                z_next = torch.where(broken[:, None], self.start_z[start_idx], z_next)
            r = self.R.expected_reward(state[0].float(), z, z_next)
            broken |= ~torch.isfinite(r)                        # last safety net
            ret = ret + torch.where(broken, self.R.r_neg.expand_as(r), r)
            z = z_next
        self.n_broken += int(broken.sum()); self.n_episodes += B
        return ret.view(P, n_episodes)


def unflatten_controller(params, latents=LSIZE, recurrents=RSIZE, actions=ASIZE):
    """CMA-ES vectors (P, n) -> W (P, A, D), b (P, A); same order as utils.misc.flatten_parameters
    on models.Controller (fc.weight row-major, then fc.bias)."""
    D = latents + recurrents
    W = params[:, :actions * D].view(-1, actions, D)
    b = params[:, actions * D:actions * D + actions]
    return W, b
