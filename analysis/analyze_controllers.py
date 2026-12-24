"""Pull all controller runs from wandb, stitch restarts, summarise and plot.

Each Slurm requeue/restart starts a new wandb run whose generation counter
restarts at 0. This script groups runs by memory model (from the run name
controller_<memory>-<jobid>), orders them by creation time, and offsets the
generations so every memory model gets one continuous training curve.

    python -m analysis.analyze_controllers                       # all memories
    python -m analysis.analyze_controllers --exclude lstm_diffusion ssm_diffusion ensemble5_lstm_mdrnn

Outputs (in eval_results/):
    controller_progress.csv   every evaluation, stitched
    controller_summary.csv    one row per memory model
    fig_controller_progress.pdf / .png
"""
import argparse
import os
import re
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import wandb

p = argparse.ArgumentParser()
p.add_argument("--entity", default=None, help="W&B entity (default: your default entity)")
p.add_argument("--project", default="pgm-world-models")
p.add_argument("--group", default="controller")
p.add_argument("--exclude", nargs="*",
               default=["lstm_diffusion", "ssm_diffusion", "ensemble5_lstm_mdrnn"],
               help="obsolete memory names (superseded by the _v2 checkpoints)")
p.add_argument("--matched-gen", type=int, default=None,
               help="generation budget for the fair comparison "
                    "(default: smallest total among the memories)")
p.add_argument("--out", default="eval_results")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

NAME_RE = re.compile(r"^controller_(.+)-(\d+)$")
api = wandb.Api(timeout=60)
runs = api.runs(f"{args.entity or api.default_entity}/{args.project}", filters={"group": args.group})

by_mem = {}
for r in runs:
    m = NAME_RE.match(r.name)
    if not m or m.group(1) in args.exclude:
        continue
    by_mem.setdefault(m.group(1), []).append(r)

progress, summary = [], []
for mem, rs in sorted(by_mem.items()):
    rs.sort(key=lambda r: r.created_at)
    offset, wall = 0, 0.0
    evals, maxes = [], []
    for r in rs:
        gens = [row["generation"] for row in r.scan_history(keys=["generation"])]
        if not gens:          # crashed before the first generation
            continue
        for row in r.scan_history(keys=["generation", "eval/return", "eval/std"]):
            evals.append((offset + row["generation"], row["eval/return"],
                          row["eval/std"], r.name))
        for row in r.scan_history(keys=["generation", "return/max"]):
            maxes.append((offset + row["generation"], row["return/max"]))
        offset += int(max(gens)) + 1
        wall += float(r.summary.get("_runtime", 0.0))
    if not evals:
        continue
    for g, ret, sd, name in evals:
        progress.append(dict(memory=mem, generation=g, eval_return=ret,
                             eval_std=sd, run=name))
    ev = np.array([(g, ret, sd) for g, ret, sd, _ in evals])
    i = int(np.argmax(ev[:, 1]))
    summary.append(dict(memory=mem, n_runs=len(rs), total_generations=offset,
                        wall_hours=round(wall / 3600, 1),
                        best_eval=round(ev[i, 1], 1), best_eval_std=round(ev[i, 2], 1),
                        gen_at_best=int(ev[i, 0]), _ev=ev))

G = args.matched_gen or min(s["total_generations"] for s in summary)
for s in summary:
    ev = s.pop("_ev")
    upto = ev[ev[:, 0] <= G]
    s[f"best_at_gen_{G}"] = round(upto[:, 1].max(), 1) if len(upto) else float("nan")
    s["last5_mean_eval"] = round(ev[-5:, 1].mean(), 1)

summary.sort(key=lambda s: -s["best_eval"])
with open(os.path.join(args.out, "controller_progress.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(progress[0]))
    w.writeheader(); w.writerows(progress)
with open(os.path.join(args.out, "controller_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader(); w.writerows(summary)

cols = list(summary[0])
print(" | ".join(cols))
for s in summary:
    print(" | ".join(str(s[c]) for c in cols))

# ---- figure: best-so-far evaluation return vs stitched generation ----------
STYLE = {  # same colours as plot_results.py
    "original": ("#9a9a9a", "-"), "lstm_mdrnn": ("#257de0", "-"),
    "ssm_mdrnn": ("#f47230", "-"), "lstm_diffusion_v2": ("#00b894", "-"),
    "ssm_diffusion_v2": ("#f2a600", "-"),
    "ensemble5_lstm_mdrnn_v2": ("#257de0", "--"), "ensemble5_ssm_mdrnn": ("#f47230", "--"),
    "ensemble5_lstm_diffusion": ("#00b894", "--"), "ensemble5_ssm_diffusion": ("#f2a600", "--"),
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for mem in sorted(by_mem):
    rows = sorted((d["generation"], d["eval_return"]) for d in progress if d["memory"] == mem)
    if not rows:
        continue
    g, r = np.array(rows).T
    c, ls = STYLE.get(mem, (None, "-"))
    axes[0].plot(g, np.maximum.accumulate(r), ls, color=c, label=mem, lw=2)
    axes[1].plot(g, r, ls, color=c, lw=1, alpha=.8)
for ax, t in zip(axes, ["best-so-far evaluation return", "each evaluation (100 rollouts)"]):
    ax.axvline(G, color="k", lw=.8, ls=":")
    ax.set_xlabel("generation (restarts stitched)"); ax.set_title(t)
axes[0].set_ylabel("return")
axes[0].legend(fontsize=7, ncol=2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(args.out, f"fig_controller_progress.{ext}"), dpi=150)
print(f"\nmatched budget G = {G} generations; wrote {args.out}/controller_*.csv and figure")
