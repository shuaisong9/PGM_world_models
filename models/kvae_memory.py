""" KVAE as a memory model for the controller: the controller reads the Kalman BELIEF.

Wraps a trained KalmanDynamics (models/kvae.py, Experiment 8) in the same step interface
as every other memory model (initial_state / step), so traincontroller_memory.py and
utils/misc_memory.py use it unchanged.

Timing (same as the MDN-RNN): at time t, before z_t is used, the state holds the
predicted belief  p(s_t | z_{<t}, a_{<t}) = N(m_{t|t-1}, P_{t|t-1});
step(a_t, z_t) does the Kalman update with z_t, then predicts t+1 with a_t.

Controller features (state[0], size `hiddens` = 256, as the controller expects):
    [ m_{t|t-1} (d),  log std of P_{t|t-1} (d),  zeros ]
i.e. the belief's mean AND its uncertainty.

Only FROZEN variants are supported here: they use the World Models VAE latents, which is
the VAE the controller already loads. A joint variant has its own fine-tuned VAE.
Create the checkpoint with export_kvae_memory.py.
"""
import torch
import torch.nn as nn

from models.kvae import KalmanDynamics


class KVAEMemory(nn.Module):
    def __init__(self, latents, actions, hiddens, state_dim=16, K=8):
        super().__init__()
        assert hiddens >= 2 * state_dim
        self.L, self.d, self.hiddens = latents, state_dim, hiddens
        self.dyn = KalmanDynamics(latents, actions, state_dim, K)

    # ---------------------------------------------------------------- helpers
    def _consts(self, device, dt=torch.float64):
        d = self.dyn
        Q = torch.diag(d.log_q.clamp(-9, 3).exp().to(device, dt))
        R = torch.diag(d.log_r.clamp(-9, 3).exp().to(device, dt))
        return Q, R

    def _feat(self, m, P):
        B = m.size(0)
        logstd = 0.5 * torch.log(torch.diagonal(P, dim1=1, dim2=2).clamp_min(1e-12))
        pad = m.new_zeros(B, self.hiddens - 2 * self.d)
        return torch.cat([m, logstd, pad], -1).float()

    def _mats(self, prev, hc):
        alpha, hc = self.dyn._alpha(prev, hc)
        A, Bm, C = self.dyn._mats(alpha, torch.float64)
        return A, Bm, C, hc

    # ---------------------------------------------------------------- interface
    def initial_state(self, bsize, device):
        d = self.dyn
        m = torch.zeros(bsize, self.d, dtype=torch.float64, device=device)
        P = torch.diag_embed(d.log_p0.clamp(-9, 5).exp().to(device, torch.float64)).expand(bsize, -1, -1).clone()
        prev = torch.zeros(bsize, self.L, device=device)
        A, Bm, C, hc = self._mats(prev, None)
        return (self._feat(m, P), m, P, C, hc)

    def step(self, action, latent, state):
        _, m, P, C, hc = state
        Q, R = self._consts(m.device)
        a = latent.to(torch.float64)
        # Kalman update with z_t
        S = C @ P @ C.transpose(1, 2) + R
        S = 0.5 * (S + S.transpose(1, 2))
        chol = torch.linalg.cholesky(S)
        K = torch.cholesky_solve(C @ P, chol).transpose(1, 2)
        m = m + (K @ (a - (C @ m.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
        IKC = torch.eye(self.d, dtype=m.dtype, device=m.device) - K @ C
        P = IKC @ P @ IKC.transpose(1, 2) + K @ R @ K.transpose(1, 2)
        # mixture weights for t+1 from z_t, then predict with a_t
        A, Bm, C, hc = self._mats(latent, hc)
        m = (A @ m.unsqueeze(-1)).squeeze(-1) + (Bm @ action.to(torch.float64).unsqueeze(-1)).squeeze(-1)
        P = A @ P @ A.transpose(1, 2) + Q
        return (self._feat(m, P), m, P, C, hc)

    # ---------------------------------------------------------------- evaluation (eval_memory.py, exp7_ood.py)
    @torch.no_grad()
    def _predictive(self, actions, latents, next_latents):
        """Time-major inputs (S, B, .). Kalman one-step predictives for z_1..z_S."""
        z = torch.cat([latents[:1], next_latents], 0).transpose(0, 1)       # (B, S+1, L)
        f = self.dyn.filter(z, actions.transpose(0, 1))
        return f["ll_t"][:, 1:], f["pred_mean"][:, 1:], f["pred_cov"][:, 1:]

    @torch.no_grad()
    def log_prob_seq(self, actions, latents, next_latents):
        """Exact log p(z_{t+1} | z_{<=t}, a_{<=t}) per position, (S*B,), time-major order."""
        ll, _, _ = self._predictive(actions, latents, next_latents)
        return ll.transpose(0, 1).reshape(-1).float()

    @torch.no_grad()
    def sample_seq(self, actions, latents, n_samples=1, tau=1.0, next_latents=None):
        """Samples of z_{t+1} for every position, (n, S*B, L). Uses only z_{<=t}: the filter's
        prediction for step t+1 does not look at z_{t+1}."""
        nl = next_latents if next_latents is not None else torch.cat([latents[1:], latents[-1:]], 0)
        _, mean, cov = self._predictive(actions, latents, nl)
        if tau != 1.0:
            cov = tau * cov
        x = torch.distributions.MultivariateNormal(mean, cov).sample((n_samples,))   # (n, B, S, L)
        return x.transpose(1, 2).reshape(n_samples, -1, self.L).float()

    @torch.no_grad()
    def sample_next(self, state, tau=1.0):
        _, m, P, C, _ = state
        _, R = self._consts(m.device)
        S = C @ P @ C.transpose(1, 2) + tau * R
        S = 0.5 * (S + S.transpose(1, 2))
        mean = (C @ m.unsqueeze(-1)).squeeze(-1)
        # sample by Cholesky without validation: a row whose belief has blown up (inf/nan, e.g. after a long dream
        # under an unstable regime) gives a non-finite sample instead of raising; the caller decides what to do
        L, info = torch.linalg.cholesky_ex(S + 1e-6 * torch.eye(S.size(-1), dtype=S.dtype, device=S.device))
        eps = torch.randn_like(mean)
        z = mean + (L @ eps.unsqueeze(-1)).squeeze(-1)
        z[info != 0] = float("nan")
        return z.float()

    @torch.no_grad()
    def mean_next(self, state):
        _, m, _, C, _ = state
        return (C @ m.unsqueeze(-1)).squeeze(-1).float()

    def reward_done(self, state):
        z = state[0].new_zeros(state[0].size(0))
        return z, z
