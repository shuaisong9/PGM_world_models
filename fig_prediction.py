""" One-step prediction error of the four memories (E9, pixel space): given the frames up to time t, predict frame t+1.

Reads eval_results/exp9_rssm/metrics.csv (column pred1_mse) and writes eval_results/comparisons/fig_prediction_1step.png

    python fig_prediction.py
"""
import csv
import os
from os.path import join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN = join("eval_results", "exp9_rssm", "metrics.csv")
OUT = join("eval_results", "comparisons"); os.makedirs(OUT, exist_ok=True)
MEMS = [("original MDN-LSTM", "original"), ("latent RSSM", "rssm_long"), ("RSSM", "pixel_init"), ("KVAE", "kvae_joint_k8_long")]
TEXT, MUTED, GRID, COL = "#222222", "#6b6b6b", "#e6e6e6", "#257de0"

with open(IN) as fh:
    m = {r["model"]: r for r in csv.DictReader(fh)}
rows = [(lab, 1e3 * float(m[k]["pred1_mse"])) for lab, k in MEMS if m.get(k, {}).get("pred1_mse")]   # same order as the other figures
# per-sequence errors (written by exp9_rssm.py --eval since it saves pred1_per_sequence.csv), for the scatter
PER = {}
fseq = join("eval_results", "exp9_rssm", "pred1_per_sequence.csv")
if os.path.exists(fseq):
    with open(fseq) as fh:
        for r in csv.DictReader(fh):
            PER.setdefault(r["model"], []).append(1e3 * float(r["pred1_mse"]))
copy_last = 1e3 * float(m["copy_last"]["pred1_mse"]) if m.get("copy_last", {}).get("pred1_mse") else None

fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.5))
import numpy as np
rng = np.random.default_rng(0)
key = dict(MEMS)
for i, (lab, v) in enumerate(rows):
    pts = PER.get(key[lab])
    if pts:                                         # one dot per test sequence, mean = big marker
        ax.scatter(pts, i + rng.uniform(-0.22, 0.22, len(pts)), s=7, color=COL, alpha=0.18, lw=0, zorder=2)
    else:
        ax.plot([0, v], [i, i], color=COL, lw=2, alpha=0.35, zorder=1)
    ax.scatter([v], [i], s=110, color=COL, edgecolor="white", linewidth=1.5, zorder=4)
    ax.text(1.01, i, f"{v:.2f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=13, color=COL,
            fontweight="bold")
if copy_last is not None:
    ax.axvline(copy_last, ls=":", color=MUTED, lw=1.2)
    ax.text(copy_last + 0.02, -0.72, "copy the last frame", fontsize=10, color=MUTED, va="center")
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=13, color=TEXT)
ax.set_ylim(len(rows) - 0.4, -0.9)
allv = [x for lab, _ in rows for x in PER.get(key[lab], [])] + [v for _, v in rows]
ax.set_xlim(0, 1.12 * (np.percentile(allv, 99.5) if PER else max(v for _, v in rows)))
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#999999")
ax.tick_params(axis="x", colors=MUTED, length=0, labelsize=12); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("pixel MSE ×10³ of the predicted next frame (given frames up to t)"
              + ("\ndots = test sequences, marker = mean" if PER else ""), color=MUTED, fontsize=11)
ax.annotate("better", xy=(0.0, -0.42 if PER else -0.3), xytext=(0.22, -0.42 if PER else -0.3), xycoords="axes fraction", ha="left", va="center", fontsize=11,
            color="C4", annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color="C4", lw=1.6, shrinkA=2, shrinkB=0))
fig.suptitle("One-step prediction: frame t+1 from frames up to t", fontsize=14, color=TEXT)
fig.tight_layout()
fig.savefig(join(OUT, "fig_prediction_1step.png"), dpi=160, bbox_inches="tight", pad_inches=0.08)
for lab, v in rows:
    print(f"{lab:<20} {v:.3f} x 1e-3")
print(f"saved {OUT}/fig_prediction_1step.png")
