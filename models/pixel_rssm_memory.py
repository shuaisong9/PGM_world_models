""" Use the pixel RSSM of Experiment 9 (PlaNet / Dreamer style) as the memory of the World Models controller,
in the real game and in the dream, without changing the controller (still Controller(32, 256, 3)).

The pixel RSSM observes frames, not VAE latents, so the pieces map as follows:
    "latent" the controller sees   z_t  := s_t, the stochastic state (32 numbers)
                                          real game: posterior mean  E q(s_t | h_t, x_t)
                                          dream:     prior sample    s_t ~ p(s_t | h_t)          (Dreamer imagination)
    memory features                h-feat := [h_t, mu_p(h_t), log sd_p(h_t)]  (192 + 32 + 32 = 256 numbers)
    memory step                    h_{t+1} = GRU(h_t, [s_t, a_t])
    reward in the dream            the RSSM's own reward head r(h_{t+1}, s_{t+1}) (trained with the model)

Classes:
    PixelRSSMMemory   memory interface (initial_state / step / sample_next / mean_next), keeps the last h so that
    FrameEncoder      the "VAE" of the pipeline can compute the posterior over s_t from the current frame
    PixelRewardHead   reward interface of dream_utils.RewardHead (expected_reward, r_neg)

    load_pixel_rssm(logdir, name, device) -> (memory, encoder, reward_head, checkpoint)
"""
import math
from os.path import join

import torch
import torch.nn as nn

from models.pixel_rssm import PixelRSSM, _gauss


class PixelRSSMMemory(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model
        self._h = None                      # h of the CURRENT step, read by FrameEncoder

    def initial_state(self, bsize, device):
        h = torch.zeros(bsize, self.m.H, device=device)
        self._h = h
        return (self.m.features(h), h)

    def step(self, action, latent, state):
        """latent = s_t (32), action = a_t -> state for t+1."""
        h = self.m.gru(self.m.inp(torch.cat([latent, action], -1)), state[1])
        self._h = h
        return (self.m.features(h), h)

    @torch.no_grad()
    def sample_next(self, state, tau=1.0):
        mp, sp = _gauss(self.m.prior(state[1]))
        return mp + sp * math.sqrt(tau) * torch.randn_like(sp)

    @torch.no_grad()
    def mean_next(self, state):
        return _gauss(self.m.prior(state[1]))[0]

    @torch.no_grad()
    def posterior_mean(self, frames, h=None):
        """frames (B, 3, 64, 64) in [0, 1] -> E q(s | h, x); h defaults to the current step's h (or 0)."""
        if h is None:
            h = self._h if self._h is not None and self._h.size(0) == frames.size(0) else \
                torch.zeros(frames.size(0), self.m.H, device=frames.device)
        e = self.m.embed(frames.unsqueeze(1))[:, 0]
        return _gauss(self.m.post(torch.cat([h, e], -1)))[0]


class FrameEncoder(nn.Module):
    """Stands in for the VAE in utils/misc_memory.py and dream_utils.py."""

    def __init__(self, memory):
        super().__init__()
        self.mem = memory
        self.encoder = _StartEncoder(memory)

    def forward(self, obs):                  # as VAE.forward: (recon, mu, logsigma)
        return None, self.mem.posterior_mean(obs), None


class _StartEncoder(nn.Module):
    """vae.encoder(x) for the first frame of a dream: posterior with h = 0."""

    def __init__(self, memory):
        super().__init__()
        self.mem = memory

    def forward(self, x):
        h0 = torch.zeros(x.size(0), self.mem.m.H, device=x.device)
        return self.mem.posterior_mean(x, h0), None


class PixelRewardHead(nn.Module):
    """dream_utils.RewardHead interface, using the reward head trained inside the pixel RSSM."""

    def __init__(self, memory, r_neg=-0.1):
        super().__init__()
        self.mem = memory
        self.register_buffer("r_neg", torch.tensor(float(r_neg)))

    def expected_reward(self, feat, z, z_next):
        h = feat[:, :self.mem.m.H]                       # features start with h_{t+1}
        return self.mem.m.rew(torch.cat([h, z_next], -1)).squeeze(-1)


def load_pixel_rssm(logdir, name, device):
    """name = 'pixel_scratch' or 'pixel_init' (exp_dir/rssm_pixel/<name>/best.tar)."""
    ck = torch.load(join(logdir, "rssm_pixel", name, "best.tar"), map_location=device, weights_only=False)
    model = PixelRSSM(3, free_nats=ck["free_nats"], kl_balance=ck["kl_balance"]).to(device)
    model.load_state_dict(ck["state_dict"])
    for q in model.parameters():
        q.requires_grad_(False)
    mem = PixelRSSMMemory(model).to(device).eval()
    ck.setdefault("precision", -ck.get("val", float("nan")))
    return mem, FrameEncoder(mem).eval(), PixelRewardHead(mem).to(device).eval(), ck
