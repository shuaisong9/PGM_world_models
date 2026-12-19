""" RSSM memory: a recurrent state-space model with a STOCHASTIC hidden state,
so the memory carries a belief (a distribution), not a single point.

Same graph as the MDN-RNN plus a stochastic state s_t (Dreamer's RSSM, Hafner et al. 2019):

    h_{t+1} = GRU(h_t, [s_t, a_t])               deterministic path (memory)
    s_t     ~ p(s_t | h_t)        = N(mu_p, sd_p)  prior      (belief before seeing z_t)
    s_t     ~ q(s_t | h_t, z_t)   = N(mu_q, sd_q)  posterior  (belief after seeing z_t: the filter update)
    z_t     ~ p(z_t | h_t, s_t)   = N(mu_z, sd_z)  emission   (the VAE latent)

Training maximises the sequence ELBO
    sum_t E_q[ log p(z_t | h_t, s_t) ] - KL( q(s_t | h_t, z_t) || p(s_t | h_t) ),
a lower bound on log p(z_{0:S} | a), with KL balancing and free nats as in DreamerV2.

Next-latent likelihood, comparable with the MDN-RNN's NLL: a particle filter
(sequential importance sampling with resampling) with q as proposal; its weighted
particles ARE the belief p(s_t | z_{<=t}, a_{<t}), and the average incremental weight
estimates p(z_{t+1} | z_{<=t}, a_{<=t}). See log_prob_seq.
The Gaussian emission is unimodal, but averaging over s makes the predictive a
continuous mixture, the role the MDN's discrete mixture plays in World Models.

Controller features (state[0], size `hiddens`): [h_t, mu_p, log sd_p], i.e. the
memory AND the belief's mean and spread, so the controller can see uncertainty.
Same interface as WorldMemory: element_losses / losses / sample_seq / log_prob_seq /
initial_state / step / sample_next / reward_done.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


def _gauss(x):
    mu, raw = x.chunk(2, -1)
    return mu, F.softplus(raw) + 0.1          # std floor keeps the KL well behaved


def _kl(mq, sq, mp, sp):
    """KL(N(mq, sq) || N(mp, sp)) summed over the last dim."""
    return (torch.log(sp / sq) + (sq ** 2 + (mq - mp) ** 2) / (2 * sp ** 2) - 0.5).sum(-1)


def _logn(x, mu, sd):
    return (-0.5 * ((x - mu) / sd) ** 2 - torch.log(sd) - 0.5 * LOG2PI).sum(-1)


class _HeadInfo(nn.Module):
    """memory_training reads model.head.is_likelihood (the 'head' loss is a likelihood bound)."""
    is_likelihood = True


class RSSM(nn.Module):
    def __init__(self, latents, actions, hiddens, stoch=32, units=256, kl_balance=0.8, free_nats=1.0,
                 n_particles=64):
        super().__init__()
        assert hiddens > 2 * stoch, "hiddens must hold [h, mu_p, log sd_p]"
        self.L, self.A, self.S = latents, actions, stoch
        self.H = hiddens - 2 * stoch                     # deterministic size; features = hiddens
        self.hiddens = hiddens
        self.kl_balance, self.free_nats, self.n_particles = kl_balance, free_nats, n_particles
        self.inp = nn.Sequential(nn.Linear(stoch + actions, units), nn.ELU())
        self.gru = nn.GRUCell(units, self.H)
        self.prior = nn.Sequential(nn.Linear(self.H, units), nn.ELU(), nn.Linear(units, 2 * stoch))
        self.post = nn.Sequential(nn.Linear(self.H + latents, units), nn.ELU(), nn.Linear(units, 2 * stoch))
        self.emit = nn.Sequential(nn.Linear(self.H + stoch, units), nn.ELU(), nn.Linear(units, units), nn.ELU(),
                                  nn.Linear(units, 2 * latents))
        self.aux = nn.Linear(hiddens, 2)                 # reward, done logit (as WorldMemory)
        self.head = _HeadInfo()
        self.step_sample = False                         # controller: use the posterior mean in step()

    # ------------------------------------------------------------------ pieces
    def _feat(self, h):
        mp, sp = _gauss(self.prior(h))
        return torch.cat([h, mp, torch.log(sp)], -1), mp, sp

    def _emit(self, h, s):
        mu, raw = self.emit(torch.cat([h, s], -1)).chunk(2, -1)
        return mu, F.softplus(raw) + 1e-3

    def _filter(self, actions, latents, sample=True):
        """Run the posterior over a sequence. actions/latents (S, B, .).
        Returns per step t (0..S-1): h_t, prior (mp, sp), posterior (mq, sq), s_t, and h_{t+1} after a_t."""
        S, B = actions.shape[:2]
        h = latents.new_zeros(B, self.H)
        out = {k: [] for k in ("h", "mp", "sp", "mq", "sq", "s", "h_next")}
        for t in range(S):
            mp, sp = _gauss(self.prior(h))
            mq, sq = _gauss(self.post(torch.cat([h, latents[t]], -1)))
            s = mq + sq * torch.randn_like(sq) if sample else mq
            h_next = self.gru(self.inp(torch.cat([s, actions[t]], -1)), h)
            for k, v in zip(out, (h, mp, sp, mq, sq, s, h_next)):
                out[k].append(v)
            h = h_next
        return {k: torch.stack(v) for k, v in out.items()}

    def _kl_term(self, mq, sq, mp, sp):
        a = self.kl_balance
        kl = a * _kl(mq.detach(), sq.detach(), mp, sp) + (1 - a) * _kl(mq, sq, mp.detach(), sp.detach())
        return kl.clamp(min=self.free_nats) if self.training else _kl(mq, sq, mp, sp)

    # ------------------------------------------------------------------ training
    def element_losses(self, actions, latents, rewards, terminals, next_latents, include_reward):
        """Time-major (S, B, .). Element t carries the ELBO term of z_{t+1} (and of z_0 at t = 0)."""
        S, B = actions.shape[:2]
        f = self._filter(actions, latents)
        # terms for z_0 .. z_{S-1}
        mu, sd = self._emit(f["h"], f["s"])
        rec = _logn(latents, mu, sd)
        kl = self._kl_term(f["mq"], f["sq"], f["mp"], f["sp"])
        # term for z_S, the last next latent
        hS = f["h_next"][-1]
        mpS, spS = _gauss(self.prior(hS))
        mqS, sqS = _gauss(self.post(torch.cat([hS, next_latents[-1]], -1)))
        sS = mqS + sqS * torch.randn_like(sqS)
        muS, sdS = self._emit(hS, sS)
        recS = _logn(next_latents[-1], muS, sdS)
        klS = self._kl_term(mqS, sqS, mpS, spS)
        neg = -(rec - kl)                                         # (S, B): -ELBO term of z_t
        negS = -(recS - klS)                                      # (B,)
        head = torch.cat([neg[1:], negS[None]], 0)                # element t <-> z_{t+1}
        head[0] = head[0] + neg[0]
        feats, _, _ = self._feat(f["h_next"])
        rd = self.aux(feats)
        bce = F.binary_cross_entropy_with_logits(rd[..., 1], terminals, reduction="none")
        mse = F.mse_loss(rd[..., 0], rewards, reduction="none") if include_reward else torch.zeros_like(bce)
        loss = (head + bce + mse) / (self.L + (2 if include_reward else 1))
        return dict(loss=loss, head=head, bce=bce, mse=mse,
                    kl=torch.cat([kl[1:], klS[None]], 0), rec=-torch.cat([rec[1:], recS[None]], 0))

    def losses(self, *args, **kwargs):
        return {k: v.mean() for k, v in self.element_losses(*args, **kwargs).items()}

    # ------------------------------------------------------------------ evaluation
    def _particles(self, actions, latents, n):
        S, B = actions.shape[:2]
        rep = lambda x: x.unsqueeze(2).expand(-1, -1, n, -1).reshape(S, B * n, -1)
        f = self._filter(rep(actions), rep(latents), sample=True)
        h1 = f["h_next"]                                          # (S, B*n, H): h_{t+1}
        mp, sp = _gauss(self.prior(h1))
        s1 = mp + sp * torch.randn_like(sp)
        mu, sd = self._emit(h1, s1)
        return mu.view(S, B, n, -1), sd.view(S, B, n, -1)

    @torch.no_grad()
    def log_prob_seq(self, actions, latents, next_latents):
        """Particle-filter (SMC) estimate of log p(z_{t+1} | z_{<=t}, a_{<=t}) per position, (S*B,).

        Proposal q(s_k | h_k, z_k), importance weights p(z_k | h_k, s_k) p(s_k | h_k) / q(s_k | h_k, z_k),
        multinomial resampling every step. The weighted particles are the belief p(s_k | z_{<=k});
        the log of the average incremental weight estimates log p(z_k | z_{<k}). Its sum over k is an
        unbiased estimate of p(z_{0:S}) in the likelihood (so a stochastic lower bound in the log)."""
        n = self.n_particles
        S, B = actions.shape[:2]
        zs = torch.cat([latents[:1], next_latents], 0)                      # z_0 .. z_S
        rep = lambda x: x.unsqueeze(-2).expand(*x.shape[:-1], n, x.size(-1)).reshape(*x.shape[:-2], B * n, x.size(-1))
        zs, acts = rep(zs), rep(actions)
        h = zs.new_zeros(B * n, self.H)
        logw_prev = zs.new_full((B, n), -math.log(n))
        incs = []
        for k in range(S + 1):
            mp, sp = _gauss(self.prior(h))
            mq, sq = _gauss(self.post(torch.cat([h, zs[k]], -1)))
            s = mq + sq * torch.randn_like(sq)
            mu, sd = self._emit(h, s)
            logw = (_logn(zs[k], mu, sd) + _logn(s, mp, sp) - _logn(s, mq, sq)).view(B, n)
            inc = torch.logsumexp(logw_prev + logw, 1)                       # log p(z_k | z_<k), (B,)
            incs.append(inc)
            probs = torch.softmax(logw_prev + logw, 1)
            idx = torch.multinomial(probs, n, replacement=True)               # resample
            flat = (idx + torch.arange(B, device=idx.device)[:, None] * n).reshape(-1)
            s, h = s[flat], h[flat]
            logw_prev = zs.new_full((B, n), -math.log(n))
            if k < S:
                h = self.gru(self.inp(torch.cat([s, acts[k]], -1)), h)
        return torch.stack(incs[1:]).reshape(-1)

    @torch.no_grad()
    def sample_seq(self, actions, latents, n_samples=1, tau=1.0):
        """Samples of z_{t+1} for every position: (n, S*B, L)."""
        mu, sd = self._particles(actions, latents, n_samples)    # (S, B, n, L)
        z = mu + sd * math.sqrt(tau) * torch.randn_like(sd)
        return z.permute(2, 0, 1, 3).reshape(n_samples, -1, self.L)

    # ------------------------------------------------------------------ step-by-step (controller, dreams)
    def initial_state(self, bsize, device):
        h = torch.zeros(bsize, self.H, device=device)
        feat, _, _ = self._feat(h)
        return (feat, h)

    def step(self, action, latent, state):
        """Absorb z_t (posterior update) and a_t, return the state for t+1."""
        h = state[1]
        mq, sq = _gauss(self.post(torch.cat([h, latent], -1)))
        s = mq + sq * torch.randn_like(sq) if self.step_sample else mq
        h = self.gru(self.inp(torch.cat([s, action], -1)), h)
        feat, _, _ = self._feat(h)
        return (feat, h)

    @torch.no_grad()
    def sample_next(self, state, tau=1.0):
        h = state[1]
        mp, sp = _gauss(self.prior(h))
        s = mp + sp * torch.randn_like(sp)
        mu, sd = self._emit(h, s)
        return mu + sd * math.sqrt(tau) * torch.randn_like(sd)

    @torch.no_grad()
    def mean_next(self, state):
        """Point prediction of the next latent: emission mean at the prior mean of s (no sampling)."""
        h = state[1]
        mp, _ = _gauss(self.prior(h))
        mu, _ = self._emit(h, mp)
        return mu

    def reward_done(self, state):
        rd = self.aux(state[0])
        return rd[:, 0], rd[:, 1]
