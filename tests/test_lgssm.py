"""LGSSM checks: masked filter reduces to the standard filter; EM log-likelihood does not decrease."""
import torch

from models.lgssm import DT, init_lgssm, em_step, kalman_filter, kalman_filter_masked


def _toy(N=8, T=40, L=5, A=2, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    As = 0.9 * torch.linalg.qr(torch.randn(d, d, generator=g, dtype=DT))[0]
    C = torch.randn(L, d, generator=g, dtype=DT)
    U = torch.randn(N, T - 1, A, generator=g, dtype=DT)
    B = torch.randn(d, A, generator=g, dtype=DT)
    s = torch.zeros(N, d, dtype=DT)
    Z = []
    for t in range(T):
        Z.append(s @ C.T + 0.1 * torch.randn(N, L, generator=g, dtype=DT))
        if t < T - 1:
            s = s @ As.T + U[:, t] @ B.T + 0.1 * torch.randn(N, d, generator=g, dtype=DT)
    return torch.stack(Z, 1), U


def test_masked_equals_standard_when_all_observed():
    Z, U = _toy()
    p = init_lgssm(Z, U, 3)
    _, _, mf, Pf, _ = kalman_filter(p, Z, U)
    mf2, Pf2, _, _ = kalman_filter_masked(p, Z, U, torch.ones(Z.shape[:2], dtype=torch.bool))
    torch.testing.assert_close(mf, mf2)
    torch.testing.assert_close(Pf.expand_as(Pf2), Pf2)


def test_masked_is_predict_only_when_dropped():
    Z, U = _toy()
    p = init_lgssm(Z, U, 3)
    mask = torch.ones(Z.shape[:2], dtype=torch.bool)
    mask[:, 5] = False
    mf, _, mp, Pp = kalman_filter_masked(p, Z, U, mask)
    torch.testing.assert_close(mf[:, 5], mp[:, 5])
    Z2 = Z.clone()
    Z2[:, 5] += 100.0                              # a dropped frame has no influence
    mf2, _, _, _ = kalman_filter_masked(p, Z2, U, mask)
    torch.testing.assert_close(mf, mf2)


def test_em_monotone():
    Z, U = _toy()
    p = init_lgssm(Z, U, 3)
    lls = []
    for _ in range(15):
        p, ll = em_step(p, Z, U)
        lls.append(ll)
    assert all(b >= a - 1e-6 * abs(a) for a, b in zip(lls, lls[1:])), lls
