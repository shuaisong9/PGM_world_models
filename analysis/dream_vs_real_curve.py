""" Dream return vs real-game return over dream training.

Tests every snapshot ctrl_<name>/snapshots/gen_*.tar (and last.tar, best.tar) of a dream-trained controller in the
REAL game, on the same track seeds as eval_controllers.py, and plots the imagined return J_hat (recorded at training
time on 100 fixed dream starts) next to the real return J of the same controller.

    python -m analysis.dream_vs_real_curve --memory rssm --name rssm_dream_curve --episodes 20

-> eval_results/dream/curve_<name>.csv and fig_curve_<name>.png
"""
import argparse
import csv
import glob
import os
from os.path import basename, join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.misc import transform
from utils.misc_memory import MemoryRolloutGenerator

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", required=True)
p.add_argument("--name", required=True, help="dream controller folder ctrl_<name>")
p.add_argument("--episodes", type=int, default=20, help="real tracks per snapshot (seeds seed0 ..)")
p.add_argument("--seed0", type=int, default=100000)
p.add_argument("--time-limit", type=int, default=1000)
p.add_argument("--out", default="eval_results/dream")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cdir = join(args.logdir, f"ctrl_{args.name}")

files = sorted(glob.glob(join(cdir, "snapshots", "gen_*.tar")))
extra = [f for f in (join(cdir, "last.tar"), join(cdir, "best.tar")) if os.path.exists(f)]
assert files or extra, f"no snapshots in {cdir}: train with --snapshot_every"

gen = MemoryRolloutGenerator(args.logdir, device, args.time_limit, args.memory)


@torch.no_grad()
def real_returns(state_dict):
    gen.controller.load_state_dict(state_dict)
    out = []
    for k in range(args.episodes):
        obs, _ = gen.env.reset(seed=args.seed0 + k)
        hidden = gen.mdrnn.initial_state(1, device)
        total, i = 0.0, 0
        while True:
            action, hidden = gen.get_action_and_transition(transform(obs).unsqueeze(0).to(device), hidden)
            obs, r, term, trunc, _ = gen.env.step(action)
            total += r
            if term or trunc or i > args.time_limit:
                break
            i += 1
        out.append(total)
    return np.array(out)


rows = []
for f in files + extra:
    ck = torch.load(f, map_location=device, weights_only=False)
    J = real_returns(ck["state_dict"])
    tag = "snapshot" if "snapshots" in f else basename(f)[:-4]
    rows.append(dict(which=tag, generation=int(ck["epoch"]), dream_return=float(ck["dream_return"]),
                     real_mean=float(J.mean()), real_sem=float(J.std() / np.sqrt(len(J))), sigma=ck.get("sigma", float("nan"))))
    print(f"{tag:<9} gen {ck['epoch']:>6}   dream {ck['dream_return']:7.1f}   real {J.mean():7.1f} +- {J.std() / np.sqrt(len(J)):.1f}",
          flush=True)

with open(join(args.out, f"curve_{args.name}.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

snap = sorted([r for r in rows if r["which"] == "snapshot"], key=lambda r: r["generation"])
fig, ax = plt.subplots(figsize=(8, 4.2))
if snap:
    g = [r["generation"] for r in snap]
    ax.plot(g, [r["dream_return"] for r in snap], "-D", color="#f2a600", ms=5, label="in the dream ($\\hat J$)")
    ax.errorbar(g, [r["real_mean"] for r in snap], yerr=[1.96 * r["real_sem"] for r in snap], fmt="-o", color="#257de0",
                ms=5, capsize=2, label=f"real game ($J$, {args.episodes} tracks)")
for r in rows:
    if r["which"] in ("last", "best"):
        ax.scatter(r["generation"], r["real_mean"], marker="^" if r["which"] == "best" else "s", s=70, color="#1f9e4a",
                   zorder=4, label=f"{r['which']}.tar, real")
ax.axhline(-100, ls=":", color="#bbbbbb"); ax.axhline(900, ls=":", color="#777777")
ax.set_xlabel("CMA-ES generation"); ax.set_ylabel("return")
ax.set_title(f"Dream vs real return during dream training ({args.name})", loc="left")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(join(args.out, f"fig_curve_{args.name}.png"), dpi=160)
print(f"saved {args.out}/curve_{args.name}.csv and fig_curve_{args.name}.png")
