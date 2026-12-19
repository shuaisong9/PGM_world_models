""" Kalman VAE dynamics (Fraccaro et al., 2017) on top of the World Models VAE.

Generative model (frames x_t, VAE latents a_t, hidden state s_t, actions u_t):

    s_1 ~ N(0, P0)
    s_{t+1} = A_t s_t + B_t u_t + w_t,    w_t ~ N(0, Q)
    a_t     = C_t s_t + v_t,              v_t ~ N(0, R)
    x_t     ~ p_psi(x_t | a_t)            (the VAE decoder)

with locally linear, globally nonlinear dynamics: the matrices are mixtures of
K base matrices, A_t = sum_k alpha_{t,k} A_k (same for B_t, C_t), and the
weights alpha_t = softmax(LSTM(a_{<t})) come from a small "dynamics parameter
network". K = 1 is a plain linear-Gaussian state-space model.

Given the latents a_{1:T} and the weights, everything about s is exact:
  * the Kalman filter gives the marginal likelihood log p(a_{1:T} | u)
    (prediction-error decomposition) and the one-step predictive
    p(a_t | a_{<t}, u) = N(C_t m_{t|t-1}, C_t P_{t|t-1} C_t^T + R),
  * the RTS smoother gives the posterior p(s_t | a_{1:T}, u).

KVAE trains the VAE and the dynamics jointly by maximising the ELBO
    E_q(a|x) [ log p(x|a) + log p_gamma(a | u) - log q(a|x) ],
i.e. the LGSSM replaces the VAE's N(0, I) prior on the latents.

This file has no project-specific imports so it can be unit-tested alone.
"""
import math

import torch
import torch.nn as nn

LOG2PI = math.log(2 * math.pi)


class KalmanDynamics(nn.Module):
    def __init__(self, obs_dim, act_dim, state_dim=16, K=8, mix_hidden=64):
        super().__init__()
        L, U, d = obs_dim, act_dim, state_dim
        self.L, self.U, self.d, self.K = L, U, d, K
        self.A = nn.Parameter(torch.eye(d).repeat(K, 1, 1) + 0.01 * torch.randn(K, d, d))
        self.B = nn.Parameter(0.01 * torch.randn(K, d, U))
        self.C = nn.Parameter(torch.randn(K, L, d) / math.sqrt(d))
        self.log_q = nn.Parameter(torch.full((d,), math.log(0.05)))
        self.log_r = nn.Parameter(torch.full((L,), math.log(0.1)))
        self.log_p0 = nn.Parameter(torch.zeros(d))
        if K > 1:
            self.cell = nn.LSTMCell(L, mix_hidden)
            self.mix_out = nn.Linear(mix_hidden, K)

    # ------------------------------------------------------------------
    def _alpha(self, prev, hc):
        """Mixture weights for this step from the previous latent. Returns (alpha (B,K), hc)."""
        if self.K == 1:
            return prev.new_ones(prev.size(0), 1), hc
        hc = self.cell(prev.float(), hc)
        return torch.softmax(self.mix_out(hc[0]), -1), hc

    def _mats(self, alpha, dt):
        A = torch.einsum('bk,kij->bij', alpha.to(dt), self.A.to(dt))
        B = torch.einsum('bk,kij->bij', alpha.to(dt), self.B.to(dt))
        C = torch.einsum('bk,kij->bij', alpha.to(dt), self.C.to(dt))
        return A, B, C

    def filter(self, a, u, mask=None, dtype=torch.float64):
        """Kalman filter with switching matrices.

        a: (B, T, L) latents; u: (B, T-1, U) actions (u_t acts between t and t+1);
        mask: (B, T) bool, True where a_t is observed (default: all). At an
        unobserved step there is no update, and the mixing network is fed the
        predicted mean instead of a_t (so masking also gives open-loop prediction).

        Returns a dict with
          ll        (B,)        sum over observed steps of log p(a_t | a_<t, u)
          ll_t      (B, T)      per-step log predictive (0 where unobserved)
          pred_mean (B, T, L)   C_t m_{t|t-1}
          pred_cov  (B, T, L, L)
          and m_p, P_p, m_f, P_f, A, C (lists over t) for the smoother.
        """
        Bsz, T, L = a.shape
        dev, dt = a.device, dtype
        if mask is None:
            mask = torch.ones(Bsz, T, dtype=torch.bool, device=dev)
        a64 = a.to(dt)
        Q = torch.diag_embed(self.log_q.clamp(-9, 3).exp().to(dt)).expand(Bsz, -1, -1)
        R = torch.diag_embed(self.log_r.clamp(-9, 3).exp().to(dt)).expand(Bsz, -1, -1)
        Id = torch.eye(self.d, dtype=dt, device=dev).expand(Bsz, -1, -1)
        m = torch.zeros(Bsz, self.d, dtype=dt, device=dev)
        P = torch.diag_embed(self.log_p0.clamp(-9, 5).exp().to(dt)).expand(Bsz, -1, -1)
        prev = torch.zeros(Bsz, L, device=dev, dtype=a.dtype)
        hc = None
        out = {k: [] for k in ("m_p", "P_p", "m_f", "P_f", "A", "C", "pred_mean", "pred_cov", "ll_t")}
        for t in range(T):
            alpha, hc = self._alpha(prev, hc)
            A, Bm, C = self._mats(alpha, dt)
            if t > 0:                                   # predict
                m = (A @ m.unsqueeze(-1)).squeeze(-1) + (Bm @ u[:, t - 1].to(dt).unsqueeze(-1)).squeeze(-1)
                P = A @ P @ A.transpose(1, 2) + Q
            y = (C @ m.unsqueeze(-1)).squeeze(-1)
            S = C @ P @ C.transpose(1, 2) + R
            S = 0.5 * (S + S.transpose(1, 2))
            chol = torch.linalg.cholesky(S)
            diff = a64[:, t] - y
            w = torch.linalg.solve_triangular(chol, diff.unsqueeze(-1), upper=False).squeeze(-1)
            ll = -0.5 * (L * LOG2PI + 2 * torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(-1)
                         + (w ** 2).sum(-1))
            obs = mask[:, t]
            out["m_p"].append(m); out["P_p"].append(P); out["A"].append(A); out["C"].append(C)
            out["pred_mean"].append(y); out["pred_cov"].append(S)
            out["ll_t"].append(torch.where(obs, ll, torch.zeros_like(ll)))
            # update (Joseph form)
            Kg = torch.cholesky_solve(C @ P, chol).transpose(1, 2)          # P C^T S^-1, (B, d, L)
            m_u = m + (Kg @ diff.unsqueeze(-1)).squeeze(-1)
            IKC = Id - Kg @ C
            P_u = IKC @ P @ IKC.transpose(1, 2) + Kg @ R @ Kg.transpose(1, 2)
            m = torch.where(obs[:, None], m_u, m)
            P = torch.where(obs[:, None, None], P_u, P)
            out["m_f"].append(m); out["P_f"].append(P)
            prev = torch.where(obs[:, None], a[:, t], y.to(a.dtype))
        res = {k: v for k, v in out.items() if k in ("m_p", "P_p", "m_f", "P_f", "A", "C")}
        res["ll_t"] = torch.stack(out["ll_t"], 1)
        res["ll"] = res["ll_t"].sum(1)
        res["pred_mean"] = torch.stack(out["pred_mean"], 1)
        res["pred_cov"] = torch.stack(out["pred_cov"], 1)
        return res

    @staticmethod
    def smooth(f):
        """Rauch-Tung-Striebel smoother on the output of filter().
        Returns smoothed state means (B, T, d) and the latent means C_t m_{t|T} (B, T, L)."""
        T = len(f["m_f"])
        m_s, P_s = [None] * T, [None] * T
        m_s[-1], P_s[-1] = f["m_f"][-1], f["P_f"][-1]
        for t in range(T - 2, -1, -1):
            A1, Pp1 = f["A"][t + 1], f["P_p"][t + 1]
            J = torch.linalg.solve(Pp1, A1 @ f["P_f"][t]).transpose(1, 2)   # P_f A^T Pp^-1
            m_s[t] = f["m_f"][t] + (J @ (m_s[t + 1] - f["m_p"][t + 1]).unsqueeze(-1)).squeeze(-1)
            P_s[t] = f["P_f"][t] + J @ (P_s[t + 1] - Pp1) @ J.transpose(1, 2)
        ms = torch.stack(m_s, 1)
        a_s = torch.stack([(f["C"][t] @ m_s[t].unsqueeze(-1)).squeeze(-1) for t in range(T)], 1)
        return ms, a_s
