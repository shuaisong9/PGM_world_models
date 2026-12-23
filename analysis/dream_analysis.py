""" Dream experiments: dream return vs real return, and dream-trained vs real-trained.

Reads, for every dream controller found:
    <logdir>/ctrl_<name>_dream*/best.tar         dream_return (Ĵ, 100 fixed dream starts)
    eval_results/controller_test_<name>.csv      real returns on the 100 fixed tracks (11_eval_dream.sh)
    eval_results/controller_test_<memory>.csv    real-trained controller with the same memory (paired, same seeds)
    <logdir>/dream/<memory>/reward_head.tar      reward head test AUC and R^2

    python -m analysis.dream_analysis         -> eval_results/dream/{dream_summary.csv, fig_dream_gap.png}
"""
from analysis.best_runs import label as short_label
import argparse
import csv
import glob
import os
from os.path import join, exists, basename, dirname

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--results", default="eval_results")
p.add_argument("--perms", type=int, default=20000)
p.add_argument("--all_runs", action="store_true", help="every dream controller instead of the best run of each family")
args = p.parse_args()
OUT = join(args.results, "dream"); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def returns(name):
    f = join(args.results, f"controller_test_{name}.csv")
    if not exists(f):
        return None
    with open(f) as fh:
        return {int(r["seed"]): float(r["return"]) for r in csv.DictReader(fh)}


def paired_p(a, b):
    d = a - b
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(args.perms, len(d)))
    return float((np.abs((signs * d).mean(1)) >= obs).mean())


# one row per family (best run, see best_runs.py) unless --all_runs
KEEP = None
if not args.all_runs:
    from analysis.best_runs import best_of_families
    tested = {}
    for fcsv in glob.glob(join(args.results, "controller_test_*_dream*.csv")):
        n = os.path.basename(fcsv)[len("controller_test_"):-4]
        tested[n] = returns(n)
    KEEP = set(best_of_families(tested))

rows = []
for f in sorted(glob.glob("exp_dir*/ctrl_*_dream*/best.tar")):
    if KEEP is not None and basename(dirname(f))[len("ctrl_"):] not in KEEP:
        continue
    s = torch.load(f, map_location="cpu", weights_only=False)
    if s.get("trained_in") != "dream":
        continue
    name, memory, logdir = basename(dirname(f))[len("ctrl_"):], s["memory"], dirname(dirname(f))
    row = dict(controller=name, memory=memory, tau=s.get("tau", 1.0), generation=s["epoch"],
               dream_return=round(s["dream_return"], 1))
    rh = join(logdir, "dream", memory, "reward_head.tar")
    if exists(rh):
        rhd = torch.load(rh, map_location="cpu", weights_only=False)
        row["reward_head_tile_AUC"] = round(rhd.get("tile_auc", float("nan")), 3)
        row["reward_head_R2"] = round(rhd["reward_r2"], 3)
    R = returns(name)
    if R is None:
        print(f"{name}: no real-game test yet (run 11_eval_dream.sh)")
        rows.append(row); continue
    r = np.array(list(R.values()))
    row.update(real_mean=round(float(r.mean()), 1), real_sem=round(float(r.std(ddof=1) / np.sqrt(len(r))), 1),
               real_frac_ge_900=round(float((r >= 900).mean()), 3), gap=round(float(s["dream_return"] - r.mean()), 1))
    # real-trained reference, same seeds: the chosen real-game controller of the same model type
    # (latent RSSM -> rssm_long, pixel RSSM -> pixel_init, as in analysis_figures.py), else the same memory
    ref = {"rssm": "rssm_long", "rssm_long": "rssm_long", "pixel_scratch": "pixel_init", "pixel_init": "pixel_init"}.get(memory, memory)
    row["real_trained_ref"] = ref
    Rr = returns(ref)
    if Rr is not None:
        seeds = sorted(set(R) & set(Rr))
        a, b = np.array([R[k] for k in seeds]), np.array([Rr[k] for k in seeds])
        row.update(real_trained_mean=round(float(b.mean()), 1), dream_minus_real_trained=round(float(a.mean() - b.mean()), 1),
                   paired_p=round(paired_p(a, b), 4), n_paired=len(seeds))
    rows.append(row)

if not rows:
    raise SystemExit("no dream controllers found (exp_dir*/ctrl_*_dream*/best.tar)")
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(join(OUT, "dream_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
for r in rows:
    print({k: v for k, v in r.items()})

# ---- figure: dream return vs real return (gap), with the real-trained controller as reference
done = [r for r in rows if "real_mean" in r]
if done:
    fig, ax = plt.subplots(figsize=(7, 0.7 * len(done) + 1.6))
    for i, r in enumerate(done):
        ax.plot([r["real_mean"], r["dream_return"]], [i, i], color="#bbbbbb", lw=3, zorder=1)
        ax.errorbar(r["real_mean"], i, xerr=1.96 * r["real_sem"], fmt="o", color="#257de0", ms=8, zorder=3,
                    label="real game (dream-trained)" if i == 0 else None)
        ax.scatter(r["dream_return"], i, marker="D", color="#f2a600", s=60, zorder=3,
                   label="in the dream ($\\hat J$)" if i == 0 else None)
        if "real_trained_mean" in r:
            ax.scatter(r["real_trained_mean"], i, marker="^", color="#1f9e4a", s=90, zorder=3,
                       edgecolor="white", linewidth=1,
                       label="real-trained, same model type" if not any("real_trained_mean" in q for q in done[:i]) else None)
    ax.set_yticks(range(len(done)), [short_label(r["controller"]) for r in done])
    ax.set_xlabel("return (100 episodes)"); ax.axvline(900, ls=":", color="#999999")
    ax.set_title("Dream-to-reality gap"); ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.invert_yaxis(); fig.tight_layout(); fig.savefig(join(OUT, "fig_dream_gap.png"), dpi=160)
print(f"saved {OUT}/dream_summary.csv" + (f" and {OUT}/fig_dream_gap.png" if done else ""))
