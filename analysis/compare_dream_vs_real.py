""" Dream-trained vs real-trained controllers, all tested in the REAL game on the same 100 tracks.

Reads every eval_results/controller_test_<name>.csv (seed, return). A controller is "dream-trained" when its
name contains "_dream" (written by 11_eval_dream.sh), otherwise "real-trained" (8_eval_controllers.sh,
12_eval_new_ctrls.sh). Obsolete runs are left out, as in compare_controllers.py.

    python -m analysis.compare_dream_vs_real
-> eval_results/dream/dream_vs_real.csv       mean, 95% CI, median, share of tracks >= 900, per controller
   eval_results/dream/dream_vs_real_tests.csv paired permutation tests: each dream controller vs
                                               (a) the real-trained controller with the same memory,
                                               (b) the best real-trained controller
   eval_results/dream/fig_dream_vs_real.png   every track as a dot, mean and 95% CI, sorted
"""
from analysis.best_runs import label as short_label
import csv
import glob
import os
import re
from os.path import join, basename

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, OUT = "eval_results", join("eval_results", "dream")
OBSOLETE = {"lstm_diffusion", "ssm_diffusion", "ensemble5_lstm_mdrnn"}
REAL_C, DREAM_C = "#257de0", "#f47230"            # categorical slots 1 and 2 (validated palette)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def load(f):
    with open(f) as fh:
        return {int(r["seed"]): float(r["return"]) for r in csv.DictReader(fh)}


ctrls = {}
for f in sorted(glob.glob(join(RES, "controller_test_*.csv"))):
    name = basename(f)[len("controller_test_"):-4]
    if name in OBSOLETE:
        continue
    d = load(f)
    if len(d) >= 10:
        ctrls[name] = d
if not ctrls:
    raise SystemExit("no eval_results/controller_test_*.csv found")
import sys
if "--all_runs" not in sys.argv:            # one row per model family: its best run (see best_runs.py)
    from analysis.best_runs import best_of_families
    ctrls = best_of_families(ctrls)

is_dream = lambda n: "_dream" in n
base = lambda n: re.sub(r"_v2$", "", n)


def read_metrics(paths, key_cols):
    merged = {}
    for f in paths:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = tuple(r[c] for c in key_cols)
                merged.setdefault(key, {}).update(
                    {k: float(v) for k, v in r.items() if k not in key_cols and v not in ("", None)})
    return merged


# memory-model prediction quality.
# default ("pixel"): E9, in pixel space, the one space where every memory can be compared (VAE-based, KVAE with its own
#   fine-tuned VAE, pixel RSSMs). "latent": the old panels, NLL / energy score on the frozen VAE's latents (E1, E7).
PANELS = os.environ.get("PANELS", "pixel")
if PANELS == "pixel":
    MEM = {k[0]: v for k, v in read_metrics([join(RES, "exp9_rssm", "metrics.csv")], ["model"]).items()} \
        if os.path.exists(join(RES, "exp9_rssm", "metrics.csv")) else {}
    METRICS = [("pred1_mse", "pixel MSE,\n1 step ahead"), ("open_loop_h43", "pixel MSE,\n43 steps ahead"),
               ("impute_mse_filter", "pixel MSE,\n10 hidden frames")]
else:
    MEM = {k[0]: v for k, v in read_metrics(sorted(glob.glob(join(RES, "memory_metrics*.csv"))), ["model"]).items()}
    for (dset, m), vals in read_metrics(sorted(glob.glob(join(RES, "exp7_ood", "results*.csv"))), ["dataset", "model"]).items():
        if dset.startswith("ood") and "energy_score" in vals:
            MEM.setdefault(m, {})["ood_energy_score"] = vals["energy_score"]
    METRICS = [("nll_per_dim", "NLL / dim"), ("energy_score", "energy score"), ("ood_energy_score", "energy score,\nshifted (E7)")]
memory_of = lambda n: re.sub(r"_dream.*$", "", n)


def spearman(x, y, n_perm=20000):
    """Spearman rank correlation with a permutation p-value (numpy only, no scipy)."""
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    a, b = rk(np.asarray(x)), rk(np.asarray(y))
    rho = float(np.corrcoef(a, b)[0, 1])
    perm = np.array([np.corrcoef(a, np.random.default_rng(i).permutation(b))[0, 1] for i in range(n_perm)])
    return rho, float((np.abs(perm) >= abs(rho) - 1e-12).mean())

def summary(r):
    m, se = r.mean(), r.std(ddof=1) / np.sqrt(len(r))
    return m, 1.96 * se


def paired_p(a, b, n=20000):
    d = a - b
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.abs((signs * d).mean(1)) >= abs(d.mean())).mean())


rows = []
for n, d in ctrls.items():
    r = np.array(list(d.values()))
    m, ci = summary(r)
    row = dict(controller=n, trained_in="dream" if is_dream(n) else "real game", memory=base(memory_of(n)),
               n_tracks=len(r), mean=round(m, 1), ci95=round(ci, 1), median=round(float(np.median(r)), 1),
               frac_ge_900=round(float((r >= 900).mean()), 3))
    for k, _ in METRICS:
        if k in MEM.get(row["memory"], {}):
            row[f"memory_{k}"] = round(MEM[row["memory"]][k], 4)
    rows.append(row)
rows.sort(key=lambda x: -x["mean"])
with open(join(OUT, "dream_vs_real.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for x in rows for k in x))); w.writeheader(); w.writerows(rows)

real = [x for x in rows if x["trained_in"] == "real game"]
best_real = real[0]["controller"] if real else None
tests = []
for x in rows:
    if x["trained_in"] != "dream":
        continue
    n = x["controller"]
    from analysis.best_runs import family
    same = next((m for m in ctrls if not is_dream(m) and family(m)[0] == family(n)[0]), memory_of(n))
    for label, ref in (("same memory", same), ("best real-trained", best_real)):
        if ref is None or ref not in ctrls or (label == "best real-trained" and ref == same):
            continue                                   # same memory already IS the best: one test is enough
        seeds = sorted(set(ctrls[n]) & set(ctrls[ref]))
        a, b = np.array([ctrls[n][s] for s in seeds]), np.array([ctrls[ref][s] for s in seeds])
        tests.append(dict(dream_controller=n, comparison=label, reference=ref, n_paired=len(seeds),
                          dream_mean=round(float(a.mean()), 1), reference_mean=round(float(b.mean()), 1),
                          difference=round(float(a.mean() - b.mean()), 1), p_value=round(paired_p(a, b), 5)))
if tests:
    with open(join(OUT, "dream_vs_real_tests.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tests[0])); w.writeheader(); w.writerows(tests)

# ---------------------------------------------------------------- figure
mets = [(k, t) for k, t in METRICS if any(f"memory_{k}" in x for x in rows)]
fig, axes = plt.subplots(1, 1 + len(mets), figsize=(8 + 1.9 * len(mets), 0.42 * len(rows) + 1.6), sharey=True,
                         gridspec_kw={"width_ratios": [4] + [1.2] * len(mets), "wspace": 0.32})
axes = np.atleast_1d(axes); ax = axes[0]
for i, x in enumerate(rows):
    col = DREAM_C if x["trained_in"] == "dream" else REAL_C
    r = np.array(list(ctrls[x["controller"]].values()))
    ax.scatter(r, i + rng.uniform(-0.18, 0.18, len(r)), s=9, color=col, alpha=0.25, linewidths=0, zorder=2)
    ax.errorbar(x["mean"], i, xerr=x["ci95"], fmt="o", color=col, ms=8, mec="white", mew=1.5,
                elinewidth=2, capsize=0, zorder=3)
    ax.text(1.005, i, f"{x['mean']:.0f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=TEXT)
# memory metrics: one panel each, own axis (lower is better); dream rows show their memory's value as a hollow marker
for axm, (k, title) in zip(axes[1:], mets):
    vals = [x.get(f"memory_{k}") for x in rows]
    for i, (x, v) in enumerate(zip(rows, vals)):
        if v is None:
            axm.text(0.5, i, "n/a", transform=axm.get_yaxis_transform(), ha="center", va="center", fontsize=7, color=TEXT2)
            continue
        dream = x["trained_in"] == "dream"
        axm.scatter(v, i, s=40, color="white" if dream else REAL_C, edgecolors=DREAM_C if dream else REAL_C,
                    linewidths=1.5, zorder=3)
    axm.set_title(title + "\n(lower = better)", fontsize=8, color=TEXT)
    axm.grid(axis="x", color=GRID, lw=0.8); axm.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        axm.spines[sp].set_visible(False)
    axm.tick_params(axis="x", labelsize=7, colors=TEXT2, labelrotation=45); axm.tick_params(axis="y", length=0)
    if PANELS == "pixel":
        axm.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
        axm.xaxis.get_offset_text().set_fontsize(7)
    present = [v for v in vals if v is not None]
    pad = 0.15 * (max(present) - min(present) + 1e-9)
    axm.set_xlim(min(present) - pad, max(present) + pad)
ax.set_yticks(range(len(rows)), [short_label(x["controller"]) for x in rows], fontsize=8, color=TEXT)
ax.set_ylim(len(rows) - 0.5, -1.3)                 # room at the top for the reference labels
ax.axvline(900, ls=(0, (2, 3)), color=TEXT2, lw=1, zorder=1)
ax.text(900, -0.95, "solved (900)", fontsize=7, color=TEXT2, ha="center")
ax.axvline(-100, ls=(0, (2, 3)), color=GRID, lw=1, zorder=1)
ax.text(-100, -0.95, "no progress (−100)", fontsize=7, color=TEXT2, ha="center")
ax.set_xlabel("return in the real game (100 tracks; dots = tracks, marker = mean ± 95% CI)", fontsize=8, color=TEXT2)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="x", labelsize=8, colors=TEXT2); ax.tick_params(axis="y", length=0)
h = [plt.Line2D([], [], marker="o", ls="", color=REAL_C, ms=7, label="trained in the real game"),
     plt.Line2D([], [], marker="o", ls="", color=DREAM_C, ms=7, label="trained in the dream")]
ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=2, fontsize=8, frameon=False)
fig.suptitle("Dream-trained vs real-trained controllers, tested in the real game", fontsize=11, color=TEXT, x=0.02, ha="left")
if mets:
    fig.text(0.99, 0.005, ("right panels: prediction quality of the controller's memory model, in pixel space (E9; open loop after 8 "
             "context frames; imputation of frames 20-29 from the past). " if PANELS == "pixel" else
             "right panels: prediction quality of the controller's memory model (main comparison; E7 = distribution shift). ")
             + "Hollow = dream-trained (same memory). n/a = not evaluated.",
             fontsize=6.5, color=TEXT2, ha="right", va="bottom")
fig.subplots_adjust(left=0.2, right=0.97, top=0.86, bottom=0.12)
fig.savefig(join(OUT, "fig_dream_vs_real.png"), dpi=170)

print(f"{'controller':38s} {'trained in':10s} {'mean':>7s} {'±95%':>6s} {'median':>7s} {'>=900':>6s}")
for x in rows:
    print(f"{x['controller']:38s} {x['trained_in']:10s} {x['mean']:7.1f} {x['ci95']:6.1f} {x['median']:7.1f} {x['frac_ge_900']:6.2f}")
for t in tests:
    print(f"{t['dream_controller']} vs {t['reference']} ({t['comparison']}): {t['dream_mean']} vs {t['reference_mean']}, "
          f"difference {t['difference']}, p {'< 0.00005' if t['p_value'] == 0 else '= ' + str(t['p_value'])}")
real_rows = [x for x in rows if x["trained_in"] == "real game"]
for k, t in METRICS:
    pts = [(x[f"memory_{k}"], x["mean"]) for x in real_rows if f"memory_{k}" in x]
    if len(pts) >= 4:
        rho, pv = spearman([a_ for a_, _ in pts], [b_ for _, b_ in pts], 5000)
        print(f"real-trained: Spearman(real return, memory {k}) = {rho:+.2f} (p = {pv:.3f}, n = {len(pts)}; "
              f"negative = better prediction goes with better driving)")
print(f"saved {OUT}/dream_vs_real.csv, dream_vs_real_tests.csv, fig_dream_vs_real.png")
