""" Experiment 6: calibration and temperature.

Course link: maximum likelihood (L4 §4.1) and statistical decision theory
(L5 §5.1). If the model is well specified, the MLE predictive is calibrated
and the NLL is minimised at temperature tau = 1. Ha & Schmidhuber's
tau = 1.15 for dream training is then a deliberate decision-theoretic choice
(robustness against model exploitation), not a better density model.

Temperature: MDN weights pi_k^(1/tau) (renormalised) and sigma * sqrt(tau);
diffusion scales the initial noise by sqrt(tau). Reported for each tau:
    nll_per_dim      exact, MDN-based models only
    energy_score, mse_mean
    coverage_<a>     fraction of true values inside the central a-interval of each
                     1-D predictive marginal (calibrated: coverage_<a> = a). MDN
                     marginals use the exact mixture CDF; diffusion uses samples.
A PIT histogram at tau = 1 is saved (flat = calibrated).

    python -m experiments.exp6_calibration --logdir exp_dir --taus 0.7 0.85 1.0 1.15 1.3
"""
from os.path import join

import numpy as np
import torch

from utils.misc import LSIZE
from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, energy_score, mse_of_mean, write_csv, print_table,
                       new_figure, save_figure, is_mdn, seq_features)
from models.ensemble_memory import EnsembleMemory

parser = base_parser("Experiment 6: calibration and temperature",
                     default_models=["lstm_mdrnn", "ssm_mdrnn", "ensemble5_lstm_mdrnn",
                                     "lstm_diffusion", "ssm_diffusion"])
parser.add_argument('--taus', nargs='*', type=float, default=[0.7, 0.85, 1.0, 1.15, 1.3])
parser.add_argument('--levels', nargs='*', type=float, default=[0.5, 0.8, 0.9, 0.95])
parser.add_argument('--pit_samples', type=int, default=32, help="samples for sample-based PIT")
parser.set_defaults(eval_batches=50)
args = parser.parse_args()
out = join(args.out, "exp6_calibration")
device = get_device()
normal = torch.distributions.Normal(0.0, 1.0)

models = load_models(args.logdir, args.models, device)
vae = load_vae(args.logdir, device)
loader = make_loader(args.data_dir, 32, args.num_workers)


def mdn_members(model):
    """List of MDN WorldMemory members, or None if the model is not MDN-based."""
    if isinstance(model, EnsembleMemory):
        return list(model.members) if all(is_mdn(m) for m in model.members) else None
    return [model] if is_mdn(model) else None


@torch.no_grad()
def tempered_params(member, action, z, tau):
    mus, sigmas, logpi = member.head.params(seq_features(member, action, z))
    logpi = torch.log_softmax(logpi / tau, dim=-1)
    return mus, sigmas * np.sqrt(tau), logpi


@torch.no_grad()
def mdn_nll_and_pit(members, action, z, y, tau):
    """Exact NLL (log of the uniform mixture over members) and per-dim PIT (N, L)."""
    lps, cdfs = [], []
    for m in members:
        mus, sig, logpi = tempered_params(m, action, z, tau)
        comp = torch.distributions.Normal(mus, sig)
        lps.append(torch.logsumexp(logpi + comp.log_prob(y.unsqueeze(1)).sum(-1), -1))
        cdfs.append((logpi.exp().unsqueeze(-1) * normal.cdf((y.unsqueeze(1) - mus) / sig)).sum(1))
    lp = torch.logsumexp(torch.stack(lps), 0) - np.log(len(members))
    return (-lp.mean() / LSIZE).item(), torch.stack(cdfs).mean(0)


totals, pit_hist, nb = {}, {}, 0
for b, action, z, z_next in batches(loader, vae, device, args.eval_batches):
    y = z_next.reshape(-1, LSIZE)
    for name, model in models.items():
        members = mdn_members(model)
        for tau in args.taus:
            torch.manual_seed(args.seed * 100003 + b)
            n_draw = max(args.eval_samples, args.pit_samples) if members is None else args.eval_samples
            s = model.sample_seq(action, z, n_draw, tau)
            m = {"energy_score": energy_score(s[:args.eval_samples], y).item(),
                 "mse_mean": mse_of_mean(s, y).item()}
            if members is not None:
                m["nll_per_dim"], pit = mdn_nll_and_pit(members, action, z, y, tau)
            else:
                pit = (s < y.unsqueeze(0)).float().mean(0) + 0.5 * (s == y.unsqueeze(0)).float().mean(0)
            for a in args.levels:
                m[f"coverage_{a:g}"] = ((pit - 0.5).abs() <= a / 2).float().mean().item()
            acc = totals.setdefault((name, tau), {})
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            if abs(tau - 1.0) < 1e-9:
                h = torch.histc(pit.flatten().float().cpu(), bins=10, min=0, max=1)
                pit_hist[name] = pit_hist.get(name, 0) + h
    nb += 1

rows = [{"model": n, "tau": t, **{k: v / nb for k, v in acc.items()}} for (n, t), acc in totals.items()]
cov_cols = [f"coverage_{a:g}" for a in args.levels]
print_table(rows, ["model", "tau", "nll_per_dim", "energy_score"] + cov_cols)
write_csv(rows, join(out, "results.csv"))

# ---- plots -----------------------------------------------------------------
fig, axes = new_figure(3)
for name in models:
    pts = sorted((r["tau"], r) for r in rows if r["model"] == name)
    taus = [t for t, _ in pts]
    if "nll_per_dim" in pts[0][1]:
        axes[0].plot(taus, [r["nll_per_dim"] for _, r in pts], "o-", label=name)
    axes[1].plot(taus, [r["energy_score"] for _, r in pts], "o-", label=name)
    r1 = next((r for t, r in pts if abs(t - 1.0) < 1e-9), None)
    if r1 is not None:
        axes[2].plot(args.levels, [r1[c] for c in cov_cols], "o-", label=name)
for ax, title in zip(axes[:2], ["NLL per dim vs tau", "energy score vs tau"]):
    ax.axvline(1.0, color="gray", ls=":")
    ax.set_xlabel("temperature tau")
    ax.set_title(title + " (lower is better)")
    ax.legend(fontsize=7)
axes[2].plot([0, 1], [0, 1], ":", color="gray", label="calibrated")
axes[2].set_xlabel("nominal level")
axes[2].set_ylabel("empirical coverage")
axes[2].set_title("coverage at tau = 1")
axes[2].legend(fontsize=7)
png1 = save_figure(fig, join(out, "calibration.png"))

fig, axes = new_figure(len(pit_hist))
for ax, (name, h) in zip(axes, pit_hist.items()):
    h = (h / h.sum() * 10).numpy()
    ax.bar(np.arange(10) / 10 + 0.05, h, width=0.1)
    ax.axhline(1.0, color="gray", ls=":")
    ax.set_title(f"PIT {name}")
    ax.set_xlabel("PIT value")
png2 = save_figure(fig, join(out, "pit_histograms.png"))

run = init_wandb(args, "exp6_calibration")
log_wandb(run, rows, "exp6_calibration", [png1, png2])
finish_wandb(run)
