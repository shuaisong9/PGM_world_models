""" Paper figures from the evaluation results (eval_results/*.csv).

    python make_figures.py                       # reads eval_results/, writes figures/
    python make_figures.py --results eval_results --out figures --format pdf png

One figure per experiment plus the main comparison. Missing result files are
skipped. Every model keeps the same color and marker in every figure:
    color  = backbone x head (LSTM-MDN, Mamba-MDN, LSTM-Diffusion, Mamba-Diffusion)
    filled = single model, hollow + dashed = 5-member ensemble
Figures are sized for a 6.5 in text width; PDFs are vector, for LaTeX.
"""
import argparse
import csv
import os
import re
from os.path import join, exists

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser("Make paper figures")
parser.add_argument('--results', type=str, default='eval_results')
parser.add_argument('--out', type=str, default='figures')
parser.add_argument('--format', nargs='*', default=['pdf', 'png'])
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "lines.markersize": 5.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})

# fixed categorical order (validated palette slots 1-4); secondary encoding = marker shape
FAMILIES = {
    "lstm_mdrnn":     ("LSTM-MDN",        "#257de0", "o"),
    "ssm_mdrnn":      ("Mamba-MDN",       "#f47230", "s"),
    "lstm_diffusion": ("LSTM-Diffusion",  "#00b894", "^"),
    "ssm_diffusion":  ("Mamba-Diffusion", "#f2a600", "D"),
    "mlp_mdn":        ("MLP-MDN (no memory)", "#4d4d4d", "v"),
    "original":       ("Original MDN-RNN", "#9a9a9a", "P"),
}
ORDER = ["original", "lstm_mdrnn", "ssm_mdrnn", "lstm_diffusion", "ssm_diffusion", "mlp_mdn"]


def parse(name):
    """-> (family key, ensemble size or 0, extra tag)."""
    name = re.sub(r"_v2$", "", name)
    m = re.match(r"ensemble(\d+)_(.+)", name)
    k, base = (int(m.group(1)), m.group(2)) if m else (0, name)
    fam = next((f for f in FAMILIES if base == f or base.startswith(f + "_")), None)
    return fam, k, base[len(fam):] if fam else base


def style(name):
    """color, marker, filled, linestyle, label."""
    fam, k, _ = parse(name)
    if fam is None:
        return INK2, "x", True, ":", name
    label, color, marker = FAMILIES[fam]
    if k:
        return color, marker, False, "--", f"{label} (ensemble x{k})"
    return color, marker, True, "-", label


def sort_key(name):
    fam, k, _ = parse(name)
    return (k > 0, ORDER.index(fam) if fam in ORDER else 99, name)


def marker_kw(name, size=None):
    color, marker, filled, _, _ = style(name)
    kw = dict(marker=marker, markeredgecolor=color, markeredgewidth=1.4,
              markerfacecolor=color if filled else "white")
    if size:
        kw["markersize"] = size
    return kw


def read(path):
    if not exists(path):
        print(f"[skip] {path} not found")
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def num(r, k):
    v = r.get(k)
    return v if isinstance(v, float) else np.nan


def save(fig, name):
    for ext in args.format:
        fig.savefig(join(args.out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"saved {args.out}/{name}.[{','.join(args.format)}]")


def suptitle(fig, text):
    fig.suptitle(text, x=0.01, y=1.0, ha="left", va="bottom", fontsize=10)


def shared_legend(fig, names, ncol=None, extra=()):
    handles = [Line2D([], [], color=style(n)[0], linestyle=":", linewidth=1.4, label=style(n)[4])
               if parse(n)[0] == "mlp_mdn" else
               Line2D([], [], color=style(n)[0], linestyle=style(n)[3], **marker_kw(n), label=style(n)[4])
               for n in names] + list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=ncol or min(len(handles), 4),
               bbox_to_anchor=(0.5, -0.02), handlelength=2.6, columnspacing=1.4)


def dot_panel(ax, names, values, title, note=None):
    """Horizontal dot plot (no zero baseline: the differences are small)."""
    y = np.arange(len(names))[::-1]
    for yi, n, v in zip(y, names, values):
        if np.isfinite(v):
            ax.plot([v], [yi], linestyle="none", **marker_kw(n, 7))
    ax.set_yticks(y)
    ax.set_yticklabels([style(n)[4] for n in names])
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    vals = np.array([v for v in values if np.isfinite(v)])
    if vals.size:
        pad = 0.08 * (np.ptp(vals) or abs(vals.mean()) or 1)
        ax.set_xlim(vals.min() - pad, vals.max() + pad)
    if note:
        ax.text(0.99, 0.01, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2)


def end_labels(ax, series, min_gap=0.085):
    """Direct labels at line ends, nudged apart so they never overlap (text in ink, not series color)."""
    if not series:
        return
    y0, y1 = ax.get_ylim()
    items = sorted(((y - y0) / (y1 - y0), x, lab) for x, y, lab in series if np.isfinite(y))
    placed = []
    for fy, x, lab in items:
        fy = max(fy, placed[-1] + min_gap) if placed else fy
        placed.append(fy)
        ax.annotate(lab, xy=(x, y0 + fy * (y1 - y0)), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK, annotation_clip=False)


# ---------------------------------------------------------------------------
# main comparison
# ---------------------------------------------------------------------------
def fig_main():
    rows = read(join(args.results, "memory_metrics.csv"))
    if not rows:
        return
    rows = sorted(rows, key=lambda r: sort_key(r["model"]))
    names = [r["model"] for r in rows]
    panels = [("nll_per_dim", "NLL per dim"), ("energy_score", "Energy score"), ("mse_mean", "MSE of predictive mean")]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 0.32 * len(names) + 1.0), sharey=True)
    for ax, (k, t) in zip(axes, panels):
        dot_panel(ax, names, [num(r, k) for r in rows], t + "\n(lower is better)",
                  note="MDN models only" if k == "nll_per_dim" else None)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    suptitle(fig, "One-step prediction on held-out rollouts")
    fig.text(0.02, -0.04, "Filled: single model. Hollow: 5-member ensemble. "
             "Same test batches and seeds for every model.", fontsize=7, color=INK2)
    save(fig, "fig_main_comparison")


# ---------------------------------------------------------------------------
# E1 data size
# ---------------------------------------------------------------------------
def fig_e1():
    rows = read(join(args.results, "exp1_data_size", "results.csv"))
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3))
    kinds = [("single", "lstm_mdrnn", "Single LSTM-MDN"), ("ensemble", "ensemble5_lstm_mdrnn", "Ensemble x5")]
    for ax, (k, t) in zip(axes, [("nll_per_dim", "NLL per dim"), ("energy_score", "Energy score"),
                                 ("epistemic_var", "Epistemic variance")]):
        ends = []
        for kind, ref, lab in kinds:
            pts = sorted((r["fraction"], num(r, k)) for r in rows if r["type"] == kind)
            pts = [(x, y) for x, y in pts if np.isfinite(y)]
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, linestyle=style(ref)[3], color=style(ref)[0], **marker_kw(ref))
            ends.append((xs[-1], ys[-1], lab))
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1.0])
        ax.set_xticklabels(["1%", "3%", "10%", "30%", "100%"])
        ax.set_xlabel("fraction of training data")
        ax.set_title(t + (" (lower is better)" if k != "epistemic_var" else ""))
        if len(ends) > 1:
            end_labels(ax, ends)
    shared_legend(fig, ["lstm_mdrnn", "ensemble5_lstm_mdrnn"], ncol=2)
    suptitle(fig, "E1. Data size: the ensemble's advantage as the posterior concentrates")
    fig.subplots_adjust(bottom=0.3, wspace=0.45, right=0.9)
    save(fig, "fig_e1_data_size")


# ---------------------------------------------------------------------------
# E2 mixture components
# ---------------------------------------------------------------------------
def fig_e2():
    rows = read(join(args.results, "exp2_mixture_components", "results.csv"))
    if not rows:
        return
    rows = sorted(rows, key=lambda r: r["K"])
    K = [int(r["K"]) for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2))
    c, m = FAMILIES["lstm_mdrnn"][1], FAMILIES["lstm_mdrnn"][2]
    for ax, k, t in [(axes[0], "nll_per_dim", "NLL per dim (lower is better)"),
                     (axes[1], "eff_components", "Effective components $e^{H(\\pi)}$"),
                     (axes[2], "frac_dominant", "Share with $\\max_k \\pi_k > 0.9$")]:
        ax.plot(K, [num(r, k) for r in rows], color=c, **marker_kw("lstm_mdrnn"))
        ax.set_xscale("log", base=2)
        ax.set_xticks(K)
        ax.set_xticklabels(K)
        ax.minorticks_off()
        ax.set_xlabel("mixture components K")
        ax.set_title(t)
    axes[1].plot(K, K, ":", color=INK2, linewidth=1.2)
    axes[1].text(K[-1], K[-1], " all K used", va="center", fontsize=7, color=INK2)
    axes[2].set_ylim(0, 1.05)
    suptitle(fig, "E2. Mixture components of the LSTM-MDN head")
    fig.subplots_adjust(wspace=0.45, top=0.78)
    save(fig, "fig_e2_mixture_components")


# ---------------------------------------------------------------------------
# E3 Markov order
# ---------------------------------------------------------------------------
def fig_e3():
    rows = read(join(args.results, "exp3_markov_order", "results.csv"))
    if not rows:
        return
    names = sorted({r["model"] for r in rows}, key=sort_key)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, k, t in [(axes[0], "nll_per_dim", "NLL per dim (MDN heads)"), (axes[1], "energy_score", "Energy score")]:
        ends = []
        for n in names:
            pts = sorted((r["k"], num(r, k)) for r in rows if r["model"] == n)
            pts = [(x, y) for x, y in pts if np.isfinite(y)]
            if not pts:
                continue
            xs, ys = zip(*pts)
            if parse(n)[0] == "mlp_mdn":          # memoryless: one value, drawn as a reference line
                ax.axhline(np.mean(ys), color=style(n)[0], linestyle=":", linewidth=1.4)
                ends.append((xs[-1], np.mean(ys), "MLP (no memory)"))
                continue
            ax.plot(xs, ys, color=style(n)[0], linestyle=style(n)[3], **marker_kw(n))
            ends.append((xs[-1], ys[-1], style(n)[4]))
        ax.set_xscale("log", base=2)
        ks = sorted({int(r["k"]) for r in rows})
        ax.set_xticks(ks)
        ax.set_xticklabels(ks)
        ax.minorticks_off()
        ax.set_xlabel("context length k (frames)")
        ax.set_title(t + " (lower is better)")
        end_labels(ax, ends)
    shared_legend(fig, names, ncol=3)
    suptitle(fig, "E3. Markov order: does more history improve prediction?")
    fig.subplots_adjust(bottom=0.32, wspace=0.6, right=0.84)
    save(fig, "fig_e3_markov_order")


# ---------------------------------------------------------------------------
# E4 multi-step dreams
# ---------------------------------------------------------------------------
def fig_e4():
    rows = read(join(args.results, "exp4_multistep", "results.csv"))
    if not rows:
        return
    names = sorted({r["model"] for r in rows} - {"copy_last"}, key=sort_key)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, k, t in [(axes[0], "energy_score", "Energy score"), (axes[1], "mse_mean", "MSE of predictive mean")]:
        for n in names + ["copy_last"]:
            pts = sorted((r["horizon"], num(r, k)) for r in rows if r["model"] == n)
            if not pts:
                continue
            xs, ys = zip(*pts)
            if n == "copy_last":
                ax.plot(xs, ys, ":", color=INK2, linewidth=1.4)
            else:
                ax.plot(xs, ys, color=style(n)[0], linestyle=style(n)[3], linewidth=1.6)
                idx = list(range(0, len(xs), max(1, len(xs) // 6)))
                ax.plot([xs[i] for i in idx], [ys[i] for i in idx], linestyle="none", **marker_kw(n, 4.5))
        ax.set_xlabel("imagined steps h")
        ax.set_title(t + " (lower is better)")
    copy = Line2D([], [], linestyle=":", color=INK2, linewidth=1.4, label="Repeat last real frame")
    shared_legend(fig, names, ncol=3, extra=[copy])
    suptitle(fig, "E4. Open-loop dreams: error growth with the horizon")
    fig.subplots_adjust(bottom=0.33, wspace=0.3)
    save(fig, "fig_e4_multistep")


# ---------------------------------------------------------------------------
# E5 linear-Gaussian SSM
# ---------------------------------------------------------------------------
def fig_e5():
    rows = read(join(args.results, "exp5_lgssm", "results.csv"))
    curves = read(join(args.results, "exp5_lgssm", "em_curves.csv"))
    if not rows:
        return
    def lin_key(r):
        n = r["model"]
        if n == "ar1":
            return (0, 0)
        m = re.match(r"lgssm_d(\d+)", n)
        return (1, int(m.group(1))) if m else (2, sort_key(n))
    rows = sorted(rows, key=lin_key)
    pretty = {"ar1": "Linear AR(1), observed"}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 0.3 * len(rows) + 1.3),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    y = np.arange(len(rows))[::-1]
    labels = []
    for yi, r in zip(y, rows):
        n = r["model"]
        v = num(r, "nll_per_dim")
        m = re.match(r"lgssm_d(\d+)", n)
        if n == "ar1" or m:
            ax.plot([v], [yi], marker="o", markersize=7, markerfacecolor="white", markeredgecolor=INK,
                    markeredgewidth=1.4, linestyle="none")
            labels.append(pretty.get(n, f"Linear-Gaussian SSM, d={m.group(1)}" if m else n))
        else:
            ax.plot([v], [yi], linestyle="none", **marker_kw(n, 7))
            labels.append(style(n)[4])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    vals = np.array([num(r, "nll_per_dim") for r in rows])
    pad = 0.08 * (np.ptp(vals) or 1)
    ax.set_xlim(np.nanmin(vals) - pad, np.nanmax(vals) + pad)
    ax.set_title("Test NLL per dim (lower is better)")
    ax2 = axes[1]
    if curves:
        ds = sorted({c["model"] for c in curves}, key=lambda n: int(re.sub(r"\D", "", n) or 0))
        ramp = ["#84b9f3", "#257de0", "#0f4a96", "#0e3d7e"]          # ordinal blue ramp (steps 250-700)
        for i, n in enumerate(ds):
            pts = sorted((c["iter"], c["train_loglik_per_seq"]) for c in curves if c["model"] == n)
            xs, ys = zip(*pts)
            d = re.sub(r"\D", "", n)
            ax2.plot(np.array(xs) + 1, ys, color=ramp[min(i, len(ramp) - 1)], label=f"d = {d}")
        ax2.legend(title="state dim", title_fontsize=7.5)
        ax2.set_xlabel("EM iteration")
        ax2.set_title("EM training log-likelihood per sequence")
    suptitle(fig, "E5. Classical linear-Gaussian SSM (EM + Kalman) vs neural models")
    fig.subplots_adjust(wspace=0.35, top=0.8)
    save(fig, "fig_e5_lgssm")


# ---------------------------------------------------------------------------
# E6 calibration
# ---------------------------------------------------------------------------
def fig_e6():
    rows = read(join(args.results, "exp6_calibration", "results.csv"))
    if not rows:
        return
    names = sorted({r["model"] for r in rows}, key=sort_key)
    covs = sorted(float(k.split("_", 1)[1]) for k in rows[0] if k.startswith("coverage_"))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5))
    for ax, k, t in [(axes[0], "nll_per_dim", "NLL per dim vs $\\tau$"), (axes[1], "energy_score", "Energy score vs $\\tau$")]:
        for n in names:
            pts = sorted((r["tau"], num(r, k)) for r in rows if r["model"] == n)
            pts = [(x, y) for x, y in pts if np.isfinite(y)]
            if pts:
                ax.plot(*zip(*pts), color=style(n)[0], linestyle=style(n)[3], **marker_kw(n))
        ax.axvline(1.0, color=INK2, linestyle=":", linewidth=1)
        ax.axvline(1.15, color=INK2, linestyle=":", linewidth=1)
        ax.text(1.15, 0.02, " $\\tau$=1.15\n (Ha & S.)", transform=ax.get_xaxis_transform(), fontsize=6.5,
                color=INK2, va="bottom")
        ax.set_xlabel("temperature $\\tau$")
        ax.set_title(t + "\n(lower is better)")
    ax = axes[2]
    ax.plot([0, 1], [0, 1], ":", color=INK2, linewidth=1.2)
    for n in names:
        r1 = next((r for r in rows if r["model"] == n and abs(r["tau"] - 1.0) < 1e-9), None)
        if r1:
            ax.plot(covs, [num(r1, f"coverage_{c:g}") for c in covs], color=style(n)[0],
                    linestyle=style(n)[3], **marker_kw(n))
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.set_title("Calibration at $\\tau$=1\n(on the diagonal = calibrated)")
    shared_legend(fig, names, ncol=3)
    suptitle(fig, "E6. Calibration and temperature")
    fig.subplots_adjust(bottom=0.33, wspace=0.5, top=0.78)
    save(fig, "fig_e6_calibration")


# ---------------------------------------------------------------------------
# E7 distribution shift
# ---------------------------------------------------------------------------
def fig_e7():
    rows = read(join(args.results, "exp7_ood", "results.csv"))
    if not rows:
        return
    names = sorted({r["model"] for r in rows}, key=sort_key)
    panels = [("nll_per_dim", "NLL per dim"), ("energy_score", "Energy score"), ("epistemic_var", "Epistemic variance")]
    panels = [p for p in panels if any(np.isfinite(num(r, p[0])) for r in rows)]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.6, 0.32 * len(names) + 1.2), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(names))[::-1]
    for ax, (k, t) in zip(axes, panels):
        allv = []
        for yi, n in zip(y, names):
            vi = next((num(r, k) for r in rows if r["model"] == n and r["dataset"] == "in_distribution"), np.nan)
            vo = next((num(r, k) for r in rows if r["model"] == n and r["dataset"] == "ood_controller"), np.nan)
            if not (np.isfinite(vi) and np.isfinite(vo)):
                continue
            allv += [vi, vo]
            ax.plot([vi, vo], [yi, yi], color=GRID, linewidth=2.2, solid_capstyle="round", zorder=1)
            ax.plot([vi], [yi], "o", markersize=6, markerfacecolor="#cfcfcf", markeredgecolor="#9a9a9a", zorder=2)
            ax.plot([vo], [yi], linestyle="none", zorder=3, **marker_kw(n, 7))
        ax.set_yticks(y)
        ax.set_yticklabels([style(n)[4] for n in names])
        ax.grid(axis="y", visible=False)
        if allv:
            lo, hi = min(allv), max(allv)
            if lo > 0 and hi / lo > 10:                 # one model blows up: log axis keeps the rest readable
                ax.set_xscale("log")
                ax.set_xlim(lo / 1.3, hi * 1.3)
                ax.text(0.98, 0.99, "log scale", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2)
            else:
                pad = 0.08 * (np.ptp(allv) or 1)
                ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(t + ("\n(lower is better)" if k != "epistemic_var" else "\n(ensembles)"))
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    gray = Line2D([], [], marker="o", linestyle="none", markersize=6, markerfacecolor="#cfcfcf",
                  markeredgecolor="#9a9a9a", label="in-distribution (random policy)")
    col = Line2D([], [], marker="o", linestyle="none", markersize=6, markerfacecolor=INK2, markeredgecolor=INK2,
                 label="shifted (trained-controller rollouts), in model color")
    fig.legend(handles=[gray, col], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    suptitle(fig, "E7. Distribution shift: in-distribution vs controller rollouts")
    save(fig, "fig_e7_ood")


for f in (fig_main, fig_e1, fig_e2, fig_e3, fig_e4, fig_e5, fig_e6, fig_e7):
    try:
        f()
    except Exception as e:          # one bad file should not stop the other figures
        print(f"[error] {f.__name__}: {e}")