"""Linear-Gaussian state-space model: Kalman filter, RTS smoother, EM (moved from exp5_lgssm.py).

    s_{t+1} = A s_t + B a_t + b + w,  w ~ N(0, Q)
    z_t     = C s_t + c + v,          v ~ N(0, diag R)
Z (N, T, L) observations, U (N, T-1, A) inputs, all float64 on CPU.
"""
import math

import torch

DT = torch.float64
LOG2PI = math.log(2 * math.pi)


def init_lgssm(Z, U, d):
    """PCA initialisation: s = top-d principal coordinates of z, then linear regression."""
    L, A_DIM = Z.size(-1), U.size(-1)
    assert d <= L
    zf = Z.reshape(-1, L)
    c = zf.mean(0)
    evals, evecs = torch.linalg.eigh(torch.cov((zf - c).T))
    V = evecs[:, -d:]                                        # (L, d)
    S = (Z - c) @ V                                          # (N, T, d)
    X = torch.cat([S[:, :-1], U, torch.ones_like(U[..., :1])], -1).reshape(-1, d + A_DIM + 1)
    Y = S[:, 1:].reshape(-1, d)
    G = torch.linalg.solve(X.T @ X + 1e-6 * torch.eye(X.size(1), dtype=DT), X.T @ Y).T
    E = Y - X @ G.T
    resid = zf - (S.reshape(-1, d) @ V.T + c)
    return {"A": G[:, :d], "B": G[:, d:d + A_DIM], "b": G[:, -1],
            "Q": E.T @ E / E.size(0) + 1e-4 * torch.eye(d, dtype=DT),
            "C": V.clone(), "c": c, "R": resid.var(0) + 1e-3,
            "mu0": S[:, 0].mean(0), "V0": torch.cov(S[:, 0].T) + 1e-3 * torch.eye(d, dtype=DT)}


def kalman_filter(p, Z, U):
    """Batched over sequences. Covariances do not depend on the data, so they are shared.
    Returns predicted/filtered means (N,T,d), covariances (T,d,d), and per-step log-likelihoods (N,T)."""
    N, T, L = Z.shape
    d = p["A"].size(0)
    I = torch.eye(d, dtype=DT)
    R = torch.diag(p["R"])
    m_pred, P_pred, m_filt, P_filt, ll = [], [], [], [], []
    for t in range(T):
        if t == 0:
            mp, Pp = p["mu0"].expand(N, d), p["V0"]
        else:
            mp = m_filt[-1] @ p["A"].T + U[:, t - 1] @ p["B"].T + p["b"]
            Pp = p["A"] @ P_filt[-1] @ p["A"].T + p["Q"]
        Sm = p["C"] @ Pp @ p["C"].T + R
        Sm = 0.5 * (Sm + Sm.T)
        Lc = torch.linalg.cholesky(Sm)
        innov = Z[:, t] - (mp @ p["C"].T + p["c"])
        sol = torch.cholesky_solve(innov.T, Lc).T                      # S^{-1} innov
        ll.append(-0.5 * ((innov * sol).sum(-1) + 2 * torch.log(torch.diagonal(Lc)).sum() + L * LOG2PI))
        K = torch.cholesky_solve(p["C"] @ Pp, Lc).T                    # P C^T S^{-1}
        m_filt.append(mp + innov @ K.T)
        IKC = I - K @ p["C"]
        Pf = IKC @ Pp @ IKC.T + K @ R @ K.T                            # Joseph form
        P_filt.append(0.5 * (Pf + Pf.T))
        m_pred.append(mp)
        P_pred.append(Pp)
    return (torch.stack(m_pred, 1), torch.stack(P_pred), torch.stack(m_filt, 1),
            torch.stack(P_filt), torch.stack(ll, 1))


def rts_smoother(p, m_pred, P_pred, m_filt, P_filt):
    N, T, d = m_filt.shape
    m_s, P_s, P_cross = [None] * T, [None] * T, [None] * (T - 1)
    m_s[-1], P_s[-1] = m_filt[:, -1], P_filt[-1]
    for t in range(T - 2, -1, -1):
        J = torch.linalg.solve(P_pred[t + 1], p["A"] @ P_filt[t]).T     # P_f A^T P_pred^{-1}
        m_s[t] = m_filt[:, t] + (m_s[t + 1] - m_pred[:, t + 1]) @ J.T
        P_s[t] = P_filt[t] + J @ (P_s[t + 1] - P_pred[t + 1]) @ J.T
        P_cross[t] = P_s[t + 1] @ J.T                                   # Cov(s_{t+1}, s_t | all)
    return torch.stack(m_s, 1), torch.stack(P_s), torch.stack(P_cross)


def em_step(p, Z, U):
    N, T, _ = Z.shape
    A_DIM = U.size(-1)
    d = p["A"].size(0)
    m_pred, P_pred, m_filt, P_filt, ll = kalman_filter(p, Z, U)
    m_s, P_s, P_cross = rts_smoother(p, m_pred, P_pred, m_filt, P_filt)
    loglik = ll.sum().item()

    # observation model: regress z_t on [s_t; 1]
    ones = torch.ones(N, T, 1, dtype=DT)
    s_hat = torch.cat([m_s, ones], -1)                                  # (N, T, d+1)
    Ess = N * P_s.sum(0) + torch.einsum('nti,ntj->ij', m_s, m_s)
    Es = m_s.sum((0, 1))
    Shat = torch.zeros(d + 1, d + 1, dtype=DT)
    Shat[:d, :d], Shat[:d, d], Shat[d, :d], Shat[d, d] = Ess, Es, Es, N * T
    Szs = torch.einsum('nti,ntj->ij', Z, s_hat)                         # (L, d+1)
    W = torch.linalg.solve(Shat + 1e-8 * torch.eye(d + 1, dtype=DT), Szs.T).T
    R = ((Z ** 2).sum((0, 1)) - (W * Szs).sum(1)) / (N * T)

    # dynamics: regress s_{t+1} on [s_t; a_t; 1]
    x_mean = torch.cat([m_s[:, :-1], U, ones[:, :-1]], -1)              # (N, T-1, D)
    D = d + A_DIM + 1
    Sxx = torch.einsum('nti,ntj->ij', x_mean, x_mean)
    Sxx[:d, :d] += N * P_s[:-1].sum(0)                                  # add E[ss^T] - m m^T
    Syx = torch.einsum('nti,ntj->ij', m_s[:, 1:], x_mean)
    Syx[:, :d] += N * P_cross.sum(0)
    G = torch.linalg.solve(Sxx + 1e-8 * torch.eye(D, dtype=DT), Syx.T).T
    Syy = N * P_s[1:].sum(0) + torch.einsum('nti,ntj->ij', m_s[:, 1:], m_s[:, 1:])
    M = N * (T - 1)
    Q = (Syy - G @ Syx.T) / M

    m0 = m_s[:, 0]
    new = {"A": G[:, :d], "B": G[:, d:d + A_DIM], "b": G[:, -1],
           "Q": 0.5 * (Q + Q.T) + 1e-6 * torch.eye(d, dtype=DT),
           "C": W[:, :d], "c": W[:, d], "R": R.clamp(min=1e-6),
           "mu0": m0.mean(0),
           "V0": P_s[0] + torch.cov(m0.T) + 1e-6 * torch.eye(d, dtype=DT)}
    return new, loglik


def lgssm_predict(p, Z, U):
    """One-step predictive mean (N, T-1, L) and covariances (T-1, L, L) for frames 1..T-1."""
    m_pred, P_pred, _, _, _ = kalman_filter(p, Z, U)
    mean = m_pred[:, 1:] @ p["C"].T + p["c"]
    cov = p["C"] @ P_pred[1:] @ p["C"].T + torch.diag(p["R"])
    return mean, 0.5 * (cov + cov.transpose(-1, -2))


def kalman_filter_masked(p, Z, U, mask):
    """Kalman filter where frame t of sequence n is observed only if mask[n, t]; otherwise predict-only.
    Covariances are per sequence. Returns filtered means (N,T,d), filtered covs (N,T,d,d),
    one-step predicted means (N,T,d) and covs (N,T,d,d) (index t = prediction of s_t from frames < t)."""
    N, T, L = Z.shape
    d = p["A"].size(0)
    I = torch.eye(d, dtype=DT)
    R = torch.diag(p["R"])
    mask = mask.to(DT)
    mf, Pf, mp_all, Pp_all = [], [], [], []
    for t in range(T):
        if t == 0:
            mp, Pp = p["mu0"].expand(N, d), p["V0"].expand(N, d, d)
        else:
            mp = mf[-1] @ p["A"].T + U[:, t - 1] @ p["B"].T + p["b"]
            Pp = p["A"] @ Pf[-1] @ p["A"].T + p["Q"]
        S = p["C"] @ Pp @ p["C"].T + R
        S = 0.5 * (S + S.transpose(-1, -2))
        K = torch.linalg.solve(S, p["C"] @ Pp).transpose(-1, -2)          # (N, d, L) = P C^T S^{-1}
        K = K * mask[:, t, None, None]
        innov = Z[:, t] - (mp @ p["C"].T + p["c"])
        m_new = mp + (K @ innov.unsqueeze(-1)).squeeze(-1)
        IKC = I - K @ p["C"]
        P_new = IKC @ Pp @ IKC.transpose(-1, -2) + K @ R @ K.transpose(-1, -2)
        mf.append(m_new)
        Pf.append(0.5 * (P_new + P_new.transpose(-1, -2)))
        mp_all.append(mp)
        Pp_all.append(Pp)
    return torch.stack(mf, 1), torch.stack(Pf, 1), torch.stack(mp_all, 1), torch.stack(Pp_all, 1)
