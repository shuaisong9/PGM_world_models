"""Final, unbiased test of each trained controller.

During training, best.tar keeps the MAXIMUM of many noisy 100-rollout
evaluations, so its reward is optimistically biased (winner's curse).
This script re-evaluates the saved controller on fresh, fixed track seeds
that are the same for every memory model (paired comparison).

    python -m evaluation.eval_controllers --logdir exp_dir --memory original --episodes 100

Appends one row per memory to eval_results/controller_test.csv and saves the
per-episode returns to eval_results/controller_test_<memory>.csv.
"""
import argparse
import csv
import os
import shutil
import tempfile
import time

import numpy as np
import torch

from utils.misc import transform
from utils.misc_memory import MemoryRolloutGenerator   # also applies the font cache

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", required=True)
p.add_argument("--ctrl_name", default=None,
               help="controller folder ctrl_<ctrl_name> (default: the memory name), e.g. original_dream")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--seed0", type=int, default=100000,
               help="track seeds seed0 .. seed0+episodes-1 (never used in training)")
p.add_argument("--time-limit", type=int, default=1000)
p.add_argument("--out", default="eval_results")
args = p.parse_args()
CTRL = args.ctrl_name or args.memory
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Snapshot the controller first: training may still be overwriting best.tar.
src = os.path.join(args.logdir, f"ctrl_{CTRL}", "best.tar")
snap_dir = tempfile.mkdtemp(dir=os.environ.get("SLURM_TMPDIR"))
os.makedirs(os.path.join(snap_dir, f"ctrl_{CTRL}"))
for _ in range(5):
    try:
        shutil.copy(src, os.path.join(snap_dir, f"ctrl_{CTRL}", "best.tar"))
        ctrl_state = torch.load(os.path.join(snap_dir, f"ctrl_{CTRL}", "best.tar"),
                                map_location="cpu", weights_only=False)
        break
    except Exception as e:          # file caught mid-write
        print("retrying snapshot:", e); time.sleep(10)
train_reward, train_epoch = float(ctrl_state["reward"]), int(ctrl_state["epoch"])

with torch.no_grad():
    gen = MemoryRolloutGenerator(args.logdir, device, args.time_limit, args.memory)
    gen.controller.load_state_dict(ctrl_state["state_dict"])   # the snapshot

    returns = []
    for k in range(args.episodes):
        obs, _ = gen.env.reset(seed=args.seed0 + k)
        hidden = gen.mdrnn.initial_state(1, device)
        total, i = 0.0, 0
        while True:
            x = transform(obs).unsqueeze(0).to(device)
            action, hidden = gen.get_action_and_transition(x, hidden)
            obs, reward, terminated, truncated, _ = gen.env.step(action)
            total += reward
            if terminated or truncated or i > args.time_limit:
                break
            i += 1
        returns.append(total)
        print(f"[{CTRL}] episode {k + 1}/{args.episodes}: {total:.1f}", flush=True)

r = np.array(returns)
row = dict(memory=CTRL, episodes=len(r), mean=round(r.mean(), 1),
           std=round(r.std(ddof=1), 1), sem=round(r.std(ddof=1) / np.sqrt(len(r)), 1),
           ci95_low=round(r.mean() - 1.96 * r.std(ddof=1) / np.sqrt(len(r)), 1),
           ci95_high=round(r.mean() + 1.96 * r.std(ddof=1) / np.sqrt(len(r)), 1),
           median=round(float(np.median(r)), 1), frac_ge_900=round((r >= 900).mean(), 3),
           memory_resets=getattr(gen, "n_memory_resets", 0),
           train_best=round(train_reward, 1), train_epoch=train_epoch,
           optimism=round(train_reward - r.mean(), 1), seed0=args.seed0)

summary = os.path.join(args.out, "controller_test.csv")
new = not os.path.exists(summary)
with open(summary, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row))
    if new:
        w.writeheader()
    w.writerow(row)
with open(os.path.join(args.out, f"controller_test_{CTRL}.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "return"])
    w.writerows([(args.seed0 + k, v) for k, v in enumerate(returns)])
print(row)
