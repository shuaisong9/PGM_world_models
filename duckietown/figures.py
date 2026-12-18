"""Figure: belief RMSE vs frame-drop rate, pre-specified readout (top) and post-hoc readout (bottom).

    python -m duckietown.figures --out ~/duckietown/results/pgm-2026-12-18
"""
import argparse
from os.path import join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BELIEFS = [("V_hold", "V only (hold last z)", "#2a78d6", "o"),
           ("V+M", "V+M (MDN mean on drop)", "#eb6834", "s"),
           ("LGSSM_KF", "LGSSM Kalman filter", "#1baf7a", "^")]
ROWS = [("ridge_all", "pre-specified: ridge on all 32 z dims"),
        ("mlp_active", "post hoc: MLP on 6 active z dims")]
TARGETS = [("d", "lane offset d, RMSE (mm)", 1e3), ("phi", "heading error φ, RMSE (mrad)", 1e3)]


def figure(out: str, burst: str, title: str) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True)
    for r, (cond, row_title) in enumerate(ROWS):
        s = pd.read_csv(join(out, "belief", cond, burst, "belief_summary.csv"))
        for c, (t, label, k) in enumerate(TARGETS):
            ax = axes[r, c]
            for j, (b, name, color, mk) in enumerate(BELIEFS):
                g = s[s.belief == b].sort_values("p")
                x = g.p.to_numpy() + (j - 1) * 0.012
                y = g[f"rmse_{t}"].to_numpy() * k
                err = [y - g[f"rmse_{t}_lo"].to_numpy() * k, g[f"rmse_{t}_hi"].to_numpy() * k - y]
                ax.errorbar(x, y, yerr=err, color=color, marker=mk, markersize=7, lw=2, capsize=3, label=name)
            ax.set_ylim(bottom=0)
            ax.set_xticks([0, 0.25, 0.5])
            ax.grid(axis="y", color="#dddddd", lw=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_ylabel(label, fontsize=9)
            ax.set_title(row_title, fontsize=9, loc="left", color="#444444")
            if r == 1:
                ax.set_xlabel("frame drop rate p")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = join(out, f"rmse_vs_drop_{burst}.png")
    fig.savefig(path, dpi=150)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    for burst, title in (("burst1", "Lane-pose belief under i.i.d. frame drops (24 test episodes; 95% CI over episodes)"),
                         ("burst10", "Extra: burst drops, mean outage 10 frames = 0.83 s (95% CI over episodes)")):
        print(figure(args.out, burst, title))


if __name__ == "__main__":
    main()
