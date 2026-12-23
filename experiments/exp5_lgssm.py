""" Experiment 5: linear-Gaussian baselines fitted with EM and the Kalman filter.

Course link: linear-Gaussian state-space models and the Kalman filter /
RTS smoother (L15-2018 §15.1), EM (L12-2020 §12.1), exact inference on a chain.

Models (all with actions as inputs):
    ar1              z_{t+1} = W [z_t; a_t; 1] + e,  e ~ N(0, Sigma)   (fully observed, closed form)
    lgssm_d<d>       s_{t+1} = A s_t + B a_t + b + w,  w ~ N(0, Q)
                     z_t     = C s_t + c + v,          v ~ N(0, diag R)  (hidden state of dim d, EM)

The one-step predictive of the LGSSM is exact: p(z_{t+1} | z_{<=t}, a_{<=t}) =
N(C m_{t+1|t} + c, C P_{t+1|t} C^T + R) from the Kalman filter, so its NLL is
directly comparable with the MDN models' NLL (same test batches and targets).
EM's training log-likelihood is logged per iteration and must never decrease.

Question: how much do the neural nonlinear models gain over the classical
linear-Gaussian model of the course?

    python -m experiments.exp5_lgssm --logdir exp_dir --state_dims 8 16 32 --em_iters 50
"""
import math
from os.path import join

import numpy as np
import torch

from utils.misc import LSIZE, ASIZE
from models.lgssm import init_lgssm, kalman_filter, rts_smoother, em_step, lgssm_predict
from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, evaluate, energy_score, write_csv, print_table,
                       new_figure, save_figure)

parser = base_parser("Experiment 5: LGSSM / Kalman baselines", default_models=["lstm_mdrnn", "mlp_mdn"])
parser.add_argument('--state_dims', nargs='*', type=int, default=[8, 16, 32])
parser.add_argument('--em_iters', type=int, default=50)
parser.add_argument('--fit_batches', type=int, default=300, help="training batches of 16 sequences for fitting")
parser.add_argument('--fit_on_means', action='store_true',
                    help="fit on encoder means (default: sampled latents, like the neural models)")
args = parser.parse_args()
out = join(args.out, "exp5_lgssm")
device = get_device()
DT = torch.float64
L, A_DIM = LSIZE, ASIZE
LOG2PI = math.log(2 * math.pi)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def collect(loader, vae, n_batches, sample):
    """Returns frames Z (N, T, L) and actions U (N, T-1, A), T = SEQ_LEN + 1, on CPU float64."""
    Zs, Us = [], []
    for _, action, z, z_next in batches(loader, vae, device, n_batches, sample=sample):
        Zs.append(torch.cat([z, z_next[-1:]], 0).transpose(0, 1).cpu())   # (B, T, L)
        Us.append(action.transpose(0, 1).cpu())                          # (B, T-1, A)
    return torch.cat(Zs).to(DT), torch.cat(Us).to(DT)


# ---------------------------------------------------------------------------
# AR(1) linear-Gaussian regression (closed form MLE)
# ---------------------------------------------------------------------------
def fit_ar1(Z, U):
    X = torch.cat([Z[:, :-1], U, torch.ones_like(U[..., :1])], -1).reshape(-1, L + A_DIM + 1)
    Y = Z[:, 1:].reshape(-1, L)
    W = torch.linalg.solve(X.T @ X + 1e-6 * torch.eye(X.size(1), dtype=DT), X.T @ Y).T
    E = Y - X @ W.T
    return {"W": W, "Sigma": E.T @ E / E.size(0) + 1e-6 * torch.eye(L, dtype=DT)}


def ar1_predict(p, Z, U):
    """Predictive mean (N, T-1, L) and covariance (L, L) for z_{t+1}."""
    X = torch.cat([Z[:, :-1], U, torch.ones_like(U[..., :1])], -1)
    return X @ p["W"].T, p["Sigma"]


def gaussian_metrics(mean, cov, y, n_samples, gen):
    """mean, y (N, T', L); cov (L, L) or (T', L, L). NLL/dim, energy score, MSE."""
    if cov.dim() == 2:
        cov = cov.expand(mean.size(1), L, L)
    Lc = torch.linalg.cholesky(cov)                                     # (T', L, L)
    diff = (y - mean).transpose(0, 1).unsqueeze(-1)                     # (T', N, L, 1)
    sol = torch.linalg.solve_triangular(Lc.unsqueeze(1), diff, upper=False).squeeze(-1)
    logdet = 2 * torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1)  # (T',)
    nll = 0.5 * ((sol ** 2).sum(-1) + logdet.unsqueeze(1) + L * LOG2PI)   # (T', N)
    eps = torch.randn(n_samples, *diff.shape[:3], generator=gen, dtype=DT)
    samples = mean.transpose(0, 1).unsqueeze(0) + (Lc.unsqueeze(0).unsqueeze(2) @ eps.unsqueeze(-1)).squeeze(-1)
    yy = y.transpose(0, 1)
    es = energy_score(samples.reshape(n_samples, -1, L), yy.reshape(-1, L))
    return {"nll_per_dim": (nll.mean() / L).item(), "energy_score": es.item(),
            "mse_mean": ((mean - y) ** 2).mean().item()}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
vae = load_vae(args.logdir, device)
train_loader = make_loader(args.data_dir, 32, args.num_workers, train=True, buffer_size=30)
Ztr, Utr = collect(train_loader, vae, args.fit_batches, sample=not args.fit_on_means)
print(f"fitting on {Ztr.size(0)} sequences of {Ztr.size(1)} frames")

fitted, em_curves = {"ar1": ("ar1", fit_ar1(Ztr, Utr))}, {}
for d in args.state_dims:
    p = init_lgssm(Ztr, Utr, d)
    curve = []
    for it in range(args.em_iters):
        p, ll = em_step(p, Ztr, Utr)
        curve.append(ll / Ztr.size(0))
        if it % 10 == 0 or it == args.em_iters - 1:
            print(f"lgssm_d{d} EM iter {it:3d}  train loglik/seq {curve[-1]:.3f}")
    drops = [i for i in range(1, len(curve)) if curve[i] < curve[i - 1] - 1e-6 * abs(curve[i - 1])]
    if drops:
        print(f"WARNING lgssm_d{d}: EM log-likelihood decreased at iterations {drops[:5]}")
    fitted[f"lgssm_d{d}"] = ("lgssm", p)
    em_curves[f"lgssm_d{d}"] = curve

# ---- evaluate on the same test batches as the neural models ----------------
test_loader = make_loader(args.data_dir, 32, args.num_workers)
Zte, Ute = collect(test_loader, vae, args.eval_batches, sample=False)
gen = torch.Generator().manual_seed(args.seed)
rows = []
for name, (kind, p) in fitted.items():
    mean, cov = ar1_predict(p, Zte, Ute) if kind == "ar1" else lgssm_predict(p, Zte, Ute)
    rows.append({"model": name, **gaussian_metrics(mean, cov, Zte[:, 1:], args.eval_samples, gen)})

neural = load_models(args.logdir, args.models or [], device)
if neural:   # fresh loader with the same seed -> exactly the same test batches as above
    test_loader = make_loader(args.data_dir, 32, args.num_workers)
    res = evaluate(neural, batches(test_loader, vae, device, args.eval_batches), args.eval_samples, args.seed)
    rows += [{"model": n, **r} for n, r in res.items()]
print_table(rows, ["model", "nll_per_dim", "energy_score", "mse_mean"])
write_csv(rows, join(out, "results.csv"))
write_csv([{"model": n, "iter": i, "train_loglik_per_seq": v} for n, c in em_curves.items()
           for i, v in enumerate(c)], join(out, "em_curves.csv"))

fig, axes = new_figure(2)
for name, c in em_curves.items():
    axes[0].plot(range(1, len(c) + 1), c, label=name)
axes[0].set_xlabel("EM iteration")
axes[0].set_title("training log-likelihood per sequence")
axes[0].legend(fontsize=8)
names = [r["model"] for r in rows]
axes[1].barh(names, [r["nll_per_dim"] for r in rows])
vals = [r["nll_per_dim"] for r in rows]
span = max(vals) - min(vals) or 1.0
axes[1].set_xlim(min(vals) - 0.5 * span, max(vals) + 0.2 * span)
axes[1].set_title("test NLL per dim (lower is better)")
png = save_figure(fig, join(out, "lgssm.png"))

run = init_wandb(args, "exp5_lgssm")
log_wandb(run, rows, "exp5_lgssm", [png])
finish_wandb(run)
