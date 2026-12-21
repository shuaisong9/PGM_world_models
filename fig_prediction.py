""" Prediction error of the four memories (E9, pixel space), 1, 10 and 20 frames ahead.

Preferred input (exp9_rssm.py --eval --rolling): every frame up to t is observed, the model predicts t+k on its own,
averaged over many starting times t, for k = 1, 10, 20, so the three horizons are measured the same way.
    eval_results/exp9_rssm/rolling.csv, rolling_per_sequence.csv
Fallback: one-step error from metrics.csv (+ pred1_per_sequence.csv) and 10 / 20 steps after a fixed 8-frame context
from horizon.csv.

    python fig_prediction.py        -> eval_results/comparisons/fig_prediction_1step.png
"""
import csv
import os
from os.path import join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = join("eval_results", "exp9_rssm")
OUT = join("eval_results", "comparisons"); os.makedirs(OUT, exist_ok=True)
MEMS = [("original MDN-LSTM", "original"), ("latent RSSM", "rssm_long"), ("RSSM", "pixel_init"), ("KVAE", "kvae_joint_k8_long")]
TEXT, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
HZ = [(1, "#257de0", "o"), (10, "#ef6c2f", "D"), (20, "#1f9e4a", "D")]    # (frames ahead, colour, marker)
rng = np.random.default_rng(0)


def read(path, key="model"):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


rolling = read(join(D, "rolling.csv"))
MEAN, PER = {}, {}                                   # MEAN[model][h], PER[model][h] = list (x1e3)
if rolling:
    for r in rolling:
        MEAN[r["model"]] = {h: 1e3 * float(r[f"h{h}"]) for h, _, _ in HZ if r.get(f"h{h}")}
    for r in read(join(D, "rolling_per_sequence.csv")) or []:
        for h, _, _ in HZ:
            if r.get(f"h{h}"):
                PER.setdefault(r["model"], {}).setdefault(h, []).append(1e3 * float(r[f"h{h}"]))
    how = "averaged over starting times t"
else:
    met = {r["model"]: r for r in read(join(D, "metrics.csv"))}
    hor = {r["model"]: r for r in (read(join(D, "horizon.csv")) or [])}
    for _, k in MEMS:
        MEAN[k] = {1: 1e3 * float(met[k]["pred1_mse"])} if met.get(k, {}).get("pred1_mse") else {}
        for h in (10, 20):
            if hor.get(k, {}).get(f"h{h}"):
                MEAN[k][h] = 1e3 * float(hor[k][f"h{h}"])
    for r in read(join(D, "pred1_per_sequence.csv")) or []:
        PER.setdefault(r["model"], {}).setdefault(1, []).append(1e3 * float(r["pred1_mse"]))
    how = "1 ahead: every frame observed; 10 and 20 ahead: open loop after 8 context frames"
copy1 = (MEAN.get("copy_last") or {}).get(1)

rows = [(lab, k) for lab, k in MEMS if MEAN.get(k)]
fig, ax = plt.subplots(figsize=(9.5, 0.8 * len(rows) + 2.3))
dy = {1: 0.0, 10: 0.0, 20: 0.0}                     # all on one line per model
for i, (lab, k) in enumerate(rows):
    for j, (h, c, mk) in enumerate(HZ):
        if h not in MEAN[k]:
            continue
        y = i + dy[h]
        pts = PER.get(k, {}).get(h) if h == 1 else None      # dots only for the one-step error
        if pts:
            ax.scatter(pts, y + rng.uniform(-0.22, 0.22, len(pts)), s=6, color=c, alpha=0.18, lw=0, zorder=2)
        ax.scatter([MEAN[k][h]], [y], s=90, marker=mk, color=c, edgecolor="white", linewidth=1.3, zorder=4)
        above = (h == 10)                                 # orange above its marker, blue and green below: no overlaps
        ax.text(MEAN[k][h], y + (-0.2 if above else 0.2), f"{MEAN[k][h]:.2f}", va="bottom" if above else "top",
                ha="center", fontsize=11, color=c, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
    if i < len(rows) - 1:
        ax.axhline(i + 0.5, color="#d0d0d0", lw=0.8, zorder=0)
if copy1:
    ax.axvline(copy1, ls=":", color=MUTED, lw=1.2)
    ax.text(copy1 + 0.03, -0.68, "copy the last frame (1 ahead)", fontsize=10, color=MUTED, va="center")
ax.set_yticks(range(len(rows)), [lab.replace("original ", "original\n") for lab, _ in rows], fontsize=13, color=TEXT)
ax.set_ylim(len(rows) - 0.5, -0.85)
allv = [v for k in MEAN for v in MEAN[k].values() if k != "copy_last"] + \
       [x for k, d in PER.items() if k != "copy_last" for x in d.get(1, [])]
means = [v for k in MEAN if k != "copy_last" for v in MEAN[k].values()]
dots = [x for k, d in PER.items() if k != "copy_last" for x in d.get(1, [])]
ax.set_xlim(0, 1.06 * max(max(means), np.percentile(dots, 99.5) if dots else 0))
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#999999")
ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=12); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("pixel MSE ×10³ of the predicted frame (" + how + ")"
              + ("\ndots = test sequences (t+1), markers = means" if PER and rolling else
                 "\ndots = test sequences (1 ahead), markers = means" if PER else ""),
              color=MUTED, fontsize=11)
ax.annotate("better", xy=(0.0, -0.3), xytext=(0.13, -0.3), xycoords="axes fraction", ha="left", va="center", fontsize=11,
            color="C4", annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color="C4", lw=1.6, shrinkA=2, shrinkB=0))
h = [plt.Line2D([], [], marker=mk, ls="", color=c, ms=8, label=f"t+{hh}" if rolling else f"{hh} frame{'s' if hh > 1 else ''} ahead") for hh, c, mk in HZ]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.48, 0.0), ncol=3, frameon=False, fontsize=11)
fig.suptitle("Predicting frames t+1, t+10 and t+20 (observed every frame up to t)" if rolling
             else "Prediction error, 1, 10 and 20 frames ahead", fontsize=14, color=TEXT)
fig.subplots_adjust(left=0.2, right=0.95, top=0.9, bottom=0.33)
fig.savefig(join(OUT, "fig_prediction_1step.png"), dpi=160, bbox_inches="tight", pad_inches=0.08)
for lab, k in rows:
    print(f"{lab:<20} " + "  ".join(f"{h} ahead: {MEAN[k][h]:.2f}" for h, _, _ in HZ if h in MEAN[k]) + "  (x 1e-3)")
print(f"saved {OUT}/fig_prediction_1step.png   [{how}]")
