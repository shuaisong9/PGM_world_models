""" Score ANY controller inside a memory model's dream: does the dream rank controllers like the real game does?

    python -m analysis.dream_score --memory original     # ctrl_original (real-trained) and ctrl_original_dream* in the original's dream
    python -m analysis.dream_score --memory rssm --ctrls rssm rssm_dream original
-> prints and saves eval_results/dream/dream_score_<memory>[_tau..].csv:
   controller, dream return (100 fixed dream starts, same as traincontroller_dream.py), real return if tested

The real-trained controllers were never optimised for the dream, so they are an honest probe of the dream reward:
if the real-trained 'original' (about 840 in the real game) scores LOWER in the dream than the dream-trained one
(about 0 in the real game), the dream's objective is misaligned with the real one.
"""
import argparse
import csv
import glob
import os
from os.path import join, exists, basename, dirname

import numpy as np
import torch

from train.dream_utils import load_any_memory, load_vae, RewardHead, DreamEnv

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", default="original")
p.add_argument("--tau", type=float, default=1.0)
p.add_argument("--ctrls", nargs="*", default=None, help="controller folder names without ctrl_ (default: all)")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--data_dir", default="datasets/carracing")
p.add_argument("--results", default="eval_results")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vae = load_vae(args.logdir, dev)
M = load_any_memory(args.logdir, args.memory, dev)
head = RewardHead().to(dev).eval()
head.load_state_dict(torch.load(join(args.logdir, "dream", args.memory, "reward_head.tar"), map_location=dev,
                                weights_only=False)["state_dict"])
env = DreamEnv(M, head, vae, args.data_dir, dev, tau=args.tau, seed=args.seed)
starts = torch.randint(len(env.start_z), (args.episodes,), generator=torch.Generator().manual_seed(123)).to(dev)

# default: the controllers whose inputs mean the same thing in this dream, i.e. those of THIS memory:
# the real-trained ctrl_<memory> and the dream-trained ctrl_<memory>_dream*
names = args.ctrls or sorted(n for n in (basename(dirname(f))[len("ctrl_"):] for f in glob.glob(join(args.logdir, "ctrl_*", "best.tar")))
                             if n == args.memory or n.startswith(args.memory + "_dream"))
rows = []
for n in names:
    f = join(args.logdir, f"ctrl_{n}", "best.tar")
    if not exists(f):
        print(f"[skip] {n}: no {f}"); continue
    sd = torch.load(f, map_location=dev, weights_only=False)["state_dict"]
    W, b = sd["fc.weight"].float()[None], sd["fc.bias"].float()[None]
    torch.manual_seed(args.seed)
    R = env.rollout(W, b, args.episodes, start_idx=starts).cpu().numpy().ravel()
    row = {"controller": n, "dream_mean": round(float(R.mean()), 1), "dream_sem": round(float(R.std(ddof=1) / np.sqrt(len(R))), 1)}
    real = join(args.results, f"controller_test_{n}.csv")
    if exists(real):
        with open(real) as fh:
            r = np.array([float(x["return"]) for x in csv.DictReader(fh)])
        row["real_mean"] = round(float(r.mean()), 1)
    rows.append(row)
    print(row, flush=True)

if rows:
    both = [r for r in rows if "real_mean" in r]
    if len(both) >= 3:
        rk = lambda v: np.argsort(np.argsort(np.asarray(v))).astype(float)
        rho = float(np.corrcoef(rk([r["dream_mean"] for r in both]), rk([r["real_mean"] for r in both]))[0, 1])
        print(f"Spearman rank correlation dream vs real over {len(both)} controllers: {rho:.2f}")
    out = join(args.results, "dream"); os.makedirs(out, exist_ok=True)
    tag = args.memory + (f"_tau{args.tau:g}" if args.tau != 1.0 else "")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(join(out, f"dream_score_{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"saved {out}/dream_score_{tag}.csv")
