""" Pixel RSSM: the recurrent state-space model as in PlaNet / Dreamer (Hafner et al. 2019, 2020),
observing the FRAMES directly with its own CNN encoder and decoder, trained end to end.

    h_t = GRU(h_{t-1}, [s_{t-1}, a_{t-1}])              deterministic memory
    s_t ~ p(s_t | h_t)          = N(mu_p, sd_p)         prior (transition)
    s_t ~ q(s_t | h_t, e(x_t))  = N(mu_q, sd_q)         posterior, e = CNN embedding of the frame
    x_t ~ p(x_t | h_t, s_t)                             CNN decoder (squared error, as trainvae.py)
    r_t ~ p(r_t | h_{t+1}, s_{t+1})                     reward of the transition x_t, a_t -> x_{t+1}

ELBO per sequence:  sum_t  -||x_t - dec(h_t, s_t)||^2  -  KL_bal[ q(s_t|h_t,x_t) || p(s_t|h_t) ]  (+ reward)
with KL balancing (DreamerV2) and free nats. Sizes match our latent RSSM (models/rssm.py):
deterministic 192, stochastic 32, so the controller features [h, mu_p, log sd_p] are 256 numbers.
The encoder/decoder have the World Models VAE's conv architecture, so they can start from its weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _gauss(x, floor=0.1):
    mu, raw = x.chunk(2, -1)
    return mu, F.softplus(raw) + floor


def _kl(mq, sq, mp, sp):
    return (torch.log(sp / sq) + (sq ** 2 + (mq - mp) ** 2) / (2 * sp ** 2) - 0.5).sum(-1)


class PixelRSSM(nn.Module):
    def __init__(self, actions=3, stoch=32, deter=192, units=256, kl_balance=0.8, free_nats=1.0, reward=True):
        super().__init__()
        self.A, self.S, self.H = actions, stoch, deter
        self.kl_balance, self.free_nats, self.use_reward = kl_balance, free_nats, reward
        # encoder: same convs as the World Models VAE encoder (64x64x3 -> 2x2x256 -> 1024)
        self.conv1 = nn.Conv2d(3, 32, 4, stride=2)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2)
        self.conv3 = nn.Conv2d(64, 128, 4, stride=2)
        self.conv4 = nn.Conv2d(128, 256, 4, stride=2)
        E = 2 * 2 * 256
        # dynamics
        self.inp = nn.Sequential(nn.Linear(stoch + actions, units), nn.ELU())
        self.gru = nn.GRUCell(units, deter)
        self.prior = nn.Sequential(nn.Linear(deter, units), nn.ELU(), nn.Linear(units, 2 * stoch))
        self.post = nn.Sequential(nn.Linear(deter + E, units), nn.ELU(), nn.Linear(units, 2 * stoch))
        # decoder: same deconvs as the World Models VAE decoder, from [h, s] instead of z
        self.fc_dec = nn.Linear(deter + stoch, 1024)
        self.deconv1 = nn.ConvTranspose2d(1024, 128, 5, stride=2)
        self.deconv2 = nn.ConvTranspose2d(128, 64, 5, stride=2)
        self.deconv3 = nn.ConvTranspose2d(64, 32, 6, stride=2)
        self.deconv4 = nn.ConvTranspose2d(32, 3, 6, stride=2)
        self.rew = nn.Sequential(nn.Linear(deter + stoch, units), nn.ELU(), nn.Linear(units, 1))

    # ------------------------------------------------------------------ pieces
    def init_from_vae(self, vae):
        """Copy the World Models VAE's conv / deconv weights (in order, when shapes match)."""
        src = [m for m in vae.encoder.modules() if isinstance(m, nn.Conv2d)]
        dst = [self.conv1, self.conv2, self.conv3, self.conv4]
        srcd = [m for m in vae.decoder.modules() if isinstance(m, nn.ConvTranspose2d)]
        dstd = [self.deconv1, self.deconv2, self.deconv3, self.deconv4]
        n = 0
        for s_, d_ in list(zip(src, dst)) + list(zip(srcd, dstd)):
            if s_.weight.shape == d_.weight.shape:
                d_.load_state_dict(s_.state_dict()); n += 1
        return n

    def embed(self, x):
        """x (B, T, 3, 64, 64) -> (B, T, 1024)."""
        B, T = x.shape[:2]
        y = x.reshape(B * T, *x.shape[2:])
        y = F.relu(self.conv1(y)); y = F.relu(self.conv2(y)); y = F.relu(self.conv3(y)); y = F.relu(self.conv4(y))
        return y.reshape(B, T, -1)

    def decode(self, h, s):
        """h (..., H), s (..., S) -> frames (..., 3, 64, 64)."""
        lead = h.shape[:-1]
        y = self.fc_dec(torch.cat([h, s], -1)).reshape(-1, 1024, 1, 1)
        y = F.relu(self.deconv1(y)); y = F.relu(self.deconv2(y)); y = F.relu(self.deconv3(y))
        return torch.sigmoid(self.deconv4(y)).reshape(*lead, 3, 64, 64)

    def features(self, h):
        """Controller features [h, mu_p, log sd_p] (256 numbers), as models/rssm.py."""
        mp, sp = _gauss(self.prior(h))
        return torch.cat([h, mp, torch.log(sp)], -1)

    def observe(self, emb, actions, observed=None, sample=True):
        """Filter a sequence. emb (B, T, E), actions (B, T-1, A); observed (B, T) bool (default all):
        at unobserved steps the state comes from the prior (prediction), not the posterior.
        Returns dict of (B, T, .): h, mp, sp, mq, sq, s (s = posterior sample/mean or prior sample/mean)."""
        B, T = emb.shape[:2]
        h = emb.new_zeros(B, self.H)
        out = {k: [] for k in ("h", "mp", "sp", "mq", "sq", "s")}
        for t in range(T):
            mp, sp = _gauss(self.prior(h))
            mq, sq = _gauss(self.post(torch.cat([h, emb[:, t]], -1)))
            sq_ = mq + sq * torch.randn_like(sq) if sample else mq
            sp_ = mp + sp * torch.randn_like(sp) if sample else mp
            s = sq_ if observed is None else torch.where(observed[:, t:t + 1], sq_, sp_)
            for k, v in zip(out, (h, mp, sp, mq, sq, s)):
                out[k].append(v)
            if t < T - 1:
                h = self.gru(self.inp(torch.cat([s, actions[:, t]], -1)), h)
        return {k: torch.stack(v, 1) for k, v in out.items()}

    # ------------------------------------------------------------------ objective
    def loss_terms(self, x, actions, rewards=None, train=True):
        """Per-sequence terms (B,): reconstruction (-squared error), KL (balanced + free nats when train,
        plain KL otherwise), reward (-squared error), and the ELBO without the reward."""
        f = self.observe(self.embed(x), actions, sample=True)
        recon = -((self.decode(f["h"], f["s"]) - x) ** 2).flatten(2).sum(-1).sum(1)
        if train:
            a = self.kl_balance
            kl_t = a * _kl(f["mq"].detach(), f["sq"].detach(), f["mp"], f["sp"]) + \
                (1 - a) * _kl(f["mq"], f["sq"], f["mp"].detach(), f["sp"].detach())
            kl_t = kl_t.clamp(min=self.free_nats)
        else:
            kl_t = _kl(f["mq"], f["sq"], f["mp"], f["sp"])
        kl = kl_t.sum(1)
        rew = torch.zeros_like(recon)
        if self.use_reward and rewards is not None:
            r_hat = self.rew(torch.cat([f["h"][:, 1:], f["s"][:, 1:]], -1)).squeeze(-1)
            rew = -((r_hat - rewards) ** 2).sum(1)
        return dict(recon=recon, kl=kl, reward=rew, elbo=recon - kl, f=f)
