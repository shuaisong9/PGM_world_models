""" Controller analysis: how do the memory models compare at DRIVING, and does
prediction quality explain it?

Run after 8_eval_controllers.sh (every controller tested on the same 100 track seeds):

    python -m analysis.controller_analysis

Inputs (all optional except the test files):
    eval_results/controller_test_<memory>.csv   per-episode returns (seed, return), from eval_controllers.py
    eval_results/memory_metrics.csv             main comparison (eval_memory.py); several files are merged
    eval_results/exp7_ood/results.csv           E7, in- and out-of-distribution; several files are merged
    eval_results/controller_progress.csv        stitched training curves (analyze_controllers.py)

Outputs in eval_results/controller_analysis/:
    fig_returns.png         distribution of the 100 test returns per memory model
    fig_paired.png          paired differences on identical tracks + significance
    fig_pred_vs_control.png prediction scores (in-distribution and under shift) vs driving return
    fig_learning.png        best-so-far training curves (if controller_progress.csv exists)
    summary.csv, paired.csv

Statistics are plain numpy (no scipy needed):
    95% CI of the mean by bootstrap; paired comparisons by a sign-flip permutation test on the
    per-track differences, Holm-corrected over all pairs; Spearman rank correlation for the scatter plots.
"""
from analysis.best_runs import label as short_label
import argparse
import csv
import glob
import os
import re
from os.path import join, exists, basename

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--results", default="eval_results")
p.add_argument("--memory_csv", nargs="*", default=None,
               help="main-comparison CSVs (merged; later files win). Default: eval_results/memory_metrics*.csv")
p.add_argument("--ood_csv", nargs="*", default=None,
               help="E7 CSVs (merged). Default: eval_results/exp7_ood/results*.csv and eval_results/backup/*ood*.csv")
p.add_argument("--solved", type=float, default=900.0)
p.add_argument("--perms", type=int, default=20000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None)
p.add_argument("--all_runs", action="store_true", help="show every run instead of the best run of each family")
args = p.parse_args()
R = args.results
OUT = args.out or join(R, "controller_analysis")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(args.seed)


def base(name):
    """controller memory name -> memory-model name used in the metric CSVs."""
    return re.sub(r"_v2$", "", name)


def style(name):
    """colour by backbone x head (as plot_results.py), hollow / dashed for ensembles."""
    n = base(name)
    col = ("#9a9a9a" if n == "original" else "#8e44ad" if "rssm" in n else
           "#f2a600" if "ssm" in n and "diffusion" in n else "#00b894" if "diffusion" in n else
           "#f47230" if "ssm" in n else "#257de0")
    return col, n.startswith("ensemble")


# --------------------------------------------------------------------------- data
returns = {}
for f in sorted(glob.glob(join(R, "controller_test_*.csv"))):
    name = basename(f)[len("controller_test_"):-4]
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    if rows and "seed" in rows[0]:
        returns[name] = {int(r["seed"]): float(r["return"]) for r in rows}
if not returns:
    raise SystemExit(f"no {R}/controller_test_<memory>.csv found: run 8_eval_controllers.sh first")
if not args.all_runs:                       # one row per model family: its best run (see best_runs.py)
    from analysis.best_runs import best_of_families
    returns = best_of_families(returns)


def read_metrics(paths, key_cols):
    merged = {}
    for f in paths:
        if not exists(f):
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = tuple(r[c] for c in key_cols)
                vals = {k: float(v) for k, v in r.items() if k not in key_cols and v not in ("", None)}
                merged.setdefault(key, {}).update(vals)
    return merged


mem_paths = args.memory_csv if args.memory_csv is not None else sorted(glob.glob(join(R, "memory_metrics*.csv")))
ood_paths = args.ood_csv if args.ood_csv is not None else (
    sorted(glob.glob(join(R, "backup", "*ood*.csv"))) + sorted(glob.glob(join(R, "exp7_ood", "results*.csv"))))
mem = {k[0]: v for k, v in read_metrics(mem_paths, ["model"]).items()}
ood = read_metrics(ood_paths, ["dataset", "model"])

# --------------------------------------------------------------------------- per-model summary
def boot_ci(x, n=5000):
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


names = sorted(returns, key=lambda n: -np.median(list(returns[n].values())))
summary = []
for n in names:
    x = np.array(list(returns[n].values()))
    lo, hi = boot_ci(x)
    row = dict(memory=n, episodes=len(x), mean=x.mean(), ci_low=lo, ci_high=hi, median=np.median(x),
               std=x.std(ddof=1), frac_solved=(x >= args.solved).mean())
    b = base(n)
    for k, v in mem.get(b, {}).items():
        row[f"id_{k}"] = v
    for (d, m), vals in ood.items():
        if m == b:
            for k, v in vals.items():
                row[f"{'ood' if d.startswith('ood') else 'id'}_{k}"] = v
    if "ood_energy_score" in row and "id_energy_score" in row:
        row["es_degradation"] = row["ood_energy_score"] - row["id_energy_score"]
    summary.append(row)

# --------------------------------------------------------------------------- figure 1: return distributions
fig, ax = plt.subplots(figsize=(max(8, 1.0 * len(names) + 3), 5))
data = [np.array(list(returns[n].values())) for n in names]
bp = ax.boxplot(data, positions=range(len(names)), widths=0.55, showfliers=False, patch_artist=True)
for i, (n, b) in enumerate(zip(names, bp["boxes"])):
    col, ens = style(n)
    b.set_facecolor("white" if ens else col); b.set_alpha(0.35 if not ens else 1); b.set_edgecolor(col)
    b.set_linewidth(2); b.set_linestyle("--" if ens else "-")
    jitter = rng.uniform(-0.18, 0.18, len(data[i]))
    ax.scatter(i + jitter, data[i], s=9, color=col, alpha=0.45, zorder=3)
    s = summary[i]
    ax.errorbar(i, s["mean"], yerr=[[s["mean"] - s["ci_low"]], [s["ci_high"] - s["mean"]]],
                fmt="D", color="black", ms=6, capsize=4, zorder=4)
    ax.text(i, min(d.min() for d in data) - 40, f"{100 * s['frac_solved']:.0f}%",
            ha="center", va="top", fontsize=8, color="#555")
ax.axhline(args.solved, color="#c0392b", ls=":", lw=1.2)
ax.text(len(names) - 0.5, args.solved + 8, f"solved ({args.solved:.0f})", color="#c0392b", fontsize=8, ha="right")
ax.set_xticks(range(len(names))); ax.set_xticklabels([short_label(n) for n in names], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("return per test episode")
ax.set_title("Controller return on the same test tracks (box = quartiles, ◆ = mean with 95% CI, % = episodes ≥ solved)")
ax.set_ylim(bottom=min(d.min() for d in data) - 90)
fig.tight_layout(); fig.savefig(join(OUT, "fig_returns.png"), dpi=160); plt.close(fig)

# --------------------------------------------------------------------------- figure 2: paired comparisons
def paired_test(a, b):
    """sign-flip permutation test on the per-track differences a - b (two-sided)."""
    d = a - b
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(args.perms, len(d)))
    null = np.abs((signs * d).mean(1))
    return d.mean(), (1 + (null >= obs - 1e-12).sum()) / (args.perms + 1)


pairs = []
for i, a in enumerate(names):
    for j, b in enumerate(names):
        if j <= i:
            continue
        seeds = sorted(set(returns[a]) & set(returns[b]))
        if len(seeds) < 5:
            continue
        xa = np.array([returns[a][s] for s in seeds]); xb = np.array([returns[b][s] for s in seeds])
        diff, pval = paired_test(xa, xb)
        pairs.append(dict(a=a, b=b, n=len(seeds), mean_diff=diff, p=pval,
                          a_wins=(xa > xb).mean()))
# Holm correction over all pairs
order = np.argsort([q["p"] for q in pairs])
m = len(pairs); running = 0.0
for rank, k in enumerate(order):
    running = max(running, min(1.0, (m - rank) * pairs[k]["p"]))
    pairs[k]["p_holm"] = running

M = np.full((len(names), len(names)), np.nan); P = np.ones_like(M)
for q in pairs:
    i, j = names.index(q["a"]), names.index(q["b"])
    M[i, j], M[j, i] = q["mean_diff"], -q["mean_diff"]
    P[i, j] = P[j, i] = q["p_holm"]
fig, ax = plt.subplots(figsize=(1.0 * len(names) + 3, 0.85 * len(names) + 2.5))
lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
for i in range(len(names)):
    for j in range(len(names)):
        if i == j or np.isnan(M[i, j]):
            continue
        star = "***" if P[i, j] < 0.001 else "**" if P[i, j] < 0.01 else "*" if P[i, j] < 0.05 else ""
        ax.text(j, i, f"{M[i, j]:+.0f}\n{star}", ha="center", va="center", fontsize=7,
                color="white" if abs(M[i, j]) > 0.6 * lim else "black")
ax.set_xticks(range(len(names))); ax.set_xticklabels([short_label(n) for n in names], rotation=40, ha="right", fontsize=8)
ax.set_yticks(range(len(names))); ax.set_yticklabels([short_label(n) for n in names], fontsize=8)
ax.set_title("Mean return difference, row − column, on identical tracks\n"
             "* p<0.05, ** p<0.01, *** p<0.001 (paired permutation test, Holm-corrected)", fontsize=10)
fig.colorbar(im, ax=ax, fraction=0.04, label="return difference")
fig.tight_layout(); fig.savefig(join(OUT, "fig_paired.png"), dpi=160); plt.close(fig)

# --------------------------------------------------------------------------- figure 3: prediction vs control
def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    return np.corrcoef(rx, ry)[0, 1]


panels = [("id_nll_per_dim", "NLL/dim, in distribution"), ("id_energy_score", "energy score, in distribution"),
          ("id_mse_mean", "MSE of mean, in distribution"), ("ood_nll_per_dim", "NLL/dim, under shift (E7)"),
          ("ood_energy_score", "energy score, under shift (E7)"), ("es_degradation", "ES increase under shift (E7)")]
panels = [(k, t) for k, t in panels if sum(k in s for s in summary) >= 3]
if panels:
    cols = min(3, len(panels)); rows_ = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(4.6 * cols, 3.9 * rows_), squeeze=False)
    for ax, (k, title) in zip(axes.flat, panels):
        pts = [s for s in summary if k in s]
        x = np.array([s[k] for s in pts]); y = np.array([s["mean"] for s in pts])
        for s in pts:
            col, ens = style(s["memory"])
            ax.errorbar(s[k], s["mean"], yerr=[[s["mean"] - s["ci_low"]], [s["ci_high"] - s["mean"]]],
                        fmt="o", mfc="white" if ens else col, mec=col, ecolor=col, ms=8, mew=2, capsize=3)
            ax.annotate(base(s["memory"]).replace("ensemble5_", "ens_"), (s[k], s["mean"]), fontsize=6.5,
                        xytext=(4, 3), textcoords="offset points")
        if x.max() > 20 * max(x.min(), 1e-9) and x.min() > 0:
            ax.set_xscale("log")
        rho = spearman(x, y)
        ax.set_title(f"{title}\nSpearman ρ = {rho:+.2f} (n = {len(pts)})", fontsize=9)
        ax.set_xlabel("← better prediction (lower)", fontsize=8)
        ax.set_ylabel("mean test return")
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle("Does better prediction give better driving? (one point per memory model, ±95% CI)", fontsize=11)
    fig.tight_layout(); fig.savefig(join(OUT, "fig_pred_vs_control.png"), dpi=160); plt.close(fig)
else:
    print("[skip] prediction-vs-control plot: no memory_metrics.csv / exp7 results matched the controller names")

# --------------------------------------------------------------------------- figure 4: learning curves
prog = join(R, "controller_progress.csv")
if exists(prog):
    curves = {}
    with open(prog) as fh:
        for r in csv.DictReader(fh):
            curves.setdefault(r["memory"], []).append((float(r["generation"]), float(r["eval_return"])))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n, pts in sorted(curves.items()):
        g, v = np.array(sorted(pts)).T
        col, ens = style(n)
        ax.plot(g, np.maximum.accumulate(v), "--" if ens else "-", color=col, lw=2, label=n)
    ax.set_xlabel("generation (restarts stitched)"); ax.set_ylabel("best evaluation return so far")
    ax.set_title("Controller training: best-so-far return"); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(join(OUT, "fig_learning.png"), dpi=160); plt.close(fig)

# --------------------------------------------------------------------------- tables
def write(rows, path):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)


write(summary, join(OUT, "summary.csv"))
write(sorted(pairs, key=lambda q: q["p_holm"]), join(OUT, "paired.csv"))
print(f"\n{'memory':28s}{'mean':>8s}{'95% CI':>18s}{'median':>8s}{'solved':>8s}")
for s in summary:
    ci = "[%.0f, %.0f]" % (s["ci_low"], s["ci_high"])
    print(f"{s['memory']:28s}{s['mean']:8.0f}{ci:>18s}{s['median']:8.0f}{100 * s['frac_solved']:7.0f}%")
sig = [q for q in pairs if q["p_holm"] < 0.05]
print(f"\n{len(sig)} of {len(pairs)} pairs differ significantly (Holm-corrected p < 0.05):")
for q in sorted(sig, key=lambda q: -abs(q["mean_diff"])):
    hi, lo = (q["a"], q["b"]) if q["mean_diff"] > 0 else (q["b"], q["a"])
    print(f"  {hi:26s} > {lo:26s} by {abs(q['mean_diff']):5.0f}   p_holm = {q['p_holm']:.4f}")
print(f"\nfigures and tables in {OUT}/")
