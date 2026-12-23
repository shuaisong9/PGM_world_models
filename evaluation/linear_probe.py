""" Linear probe: how much driving-relevant information can a LINEAR map read from each memory's controller input?

The controller is linear, a_t = W [z_t; h_t] + b. A memory can predict frames well and still expose the road only in a
nonlinear form. This test measures, for each memory, the R^2 of a ridge regression from its controller input
x_t = [z_t; h_t] (and from z_t and h_t alone) to ground-truth quantities read from the game's own state:

    offset    signed lateral distance of the car from the centre of the road
    heading   angle between the car and the road direction
    bend      how much the road turns over the next 10 tiles (curvature ahead)
    speed     speed of the car
    expert_*  the original controller's action (steer, gas, brake). BIASED towards the original: that controller is
              itself a linear map of the original's input, so the original gets R^2 = 1 by construction. Shown for reference.

All memories see exactly the same frames and actions: one behaviour policy drives (the original's best controller plus a
little action noise, so the states are on-track but varied), and every memory is stepped with the executed action.
Episodes are split into train / test (fit on train episodes, R^2 on held-out episodes).

    python -m evaluation.linear_probe --episodes 20

-> eval_results/linear_probe/probe_r2.csv and fig_probe_r2.png
"""
import argparse
import csv
import math
import os
from os.path import join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.misc import transform
from utils.misc_memory import MemoryRolloutGenerator

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--test_episodes", type=int, default=5, help="last N episodes are held out for R^2")
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--noise", type=float, default=0.1, help="std of Gaussian noise added to the behaviour policy's actions")
p.add_argument("--ridge", type=float, default=1e-3, help="ridge penalty per sample, on standardised inputs")
p.add_argument("--seed0", type=int, default=200000, help="track seeds (different from the controller test seeds)")
p.add_argument("--out", default="eval_results/linear_probe")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rng = np.random.default_rng(0)

# (label, logdir, memory name) -- same choices as analysis_figures.py
MEMS = [("original MDN-LSTM", "exp_dir", "original"),
        ("latent RSSM", "exp_dir", "rssm_long"),
        ("RSSM", "exp_dir", "pixel_init"),
        ("KVAE", "exp_dir_kvae_joint_k8_long", "kvae_joint_k8_long")]
gens = {}
for label, logdir, mem in MEMS:
    try:
        gens[label] = MemoryRolloutGenerator(logdir, device, args.steps, mem)
    except Exception as e:
        print(f"skipping {label}: {e}")
behaviour = gens["original MDN-LSTM"]          # drives the car; its env is used for everyone
env = behaviour.env


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def geometry(u):
    """ground truth from the game: lateral offset, heading error, curvature ahead, speed"""
    car, track = u.car.hull, u.track                       # track[i] = (alpha, beta, x, y)
    pos = np.array(car.position)
    pts = np.array([[t[2], t[3]] for t in track])
    i = int(np.argmin(((pts - pos) ** 2).sum(1)))
    beta = track[i][1]
    normal = np.array([math.cos(beta), math.sin(beta)])    # CarRacing builds the road edges along (cos b, sin b)
    offset = float((pos - pts[i]) @ normal)
    heading = wrap(car.angle - beta)
    bend = wrap(track[(i + 10) % len(track)][1] - beta)
    speed = float(np.linalg.norm(car.linearVelocity))
    return [offset, heading, bend, speed]


TARGETS = ["offset", "heading", "bend", "speed", "expert_steer", "expert_gas", "expert_brake"]
X = {lab: [] for lab in gens}                # per memory: list over episodes of (T, D) arrays
Z = {lab: [] for lab in gens}                # z part only (to split [z; h])
Y = []
with torch.no_grad():
    for k in range(args.episodes):
        obs, _ = env.reset(seed=args.seed0 + k)
        hid = {lab: g.mdrnn.initial_state(1, device) for lab, g in gens.items()}
        xs, zs, ys = {lab: [] for lab in gens}, {lab: [] for lab in gens}, []
        for t in range(args.steps):
            x = transform(obs).unsqueeze(0).to(device)
            feats = {}
            for lab, g in gens.items():                     # every memory sees the same frame
                _, mu, _ = g.vae(x)
                feats[lab] = mu
                xs[lab].append(torch.cat([mu, hid[lab][0]], 1).squeeze(0).float().cpu().numpy())
                zs[lab].append(mu.shape[1])
            expert = behaviour.controller(feats["original MDN-LSTM"], hid["original MDN-LSTM"][0])
            a = expert + args.noise * torch.randn_like(expert)
            a = torch.stack([a[:, 0].clamp(-1, 1), a[:, 1].clamp(0, 1), a[:, 2].clamp(0, 1)], 1)
            ys.append(geometry(env.unwrapped) + expert.squeeze(0).cpu().tolist())
            for lab, g in gens.items():                     # ... and the same executed action
                nh = g.mdrnn.step(a, feats[lab], hid[lab])
                ok = all(torch.isfinite(v).all() for v in nh if torch.is_tensor(v) and v.is_floating_point())
                hid[lab] = nh if ok else g.mdrnn.initial_state(1, device)
            obs, r, term, trunc, _ = env.step(a.squeeze(0).cpu().numpy())
            if term or trunc:
                break
        for lab in gens:
            X[lab].append(np.array(xs[lab])); Z[lab].append(zs[lab][0])
        Y.append(np.array(ys))
        print(f"episode {k + 1}/{args.episodes}: {len(ys)} steps", flush=True)


def r2_ridge(Xtr, Ytr, Xte, Yte, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = Ytr.mean(0)
    W = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ (Ytr - ym))
    pred = B @ W + ym
    return 1 - ((Yte - pred) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)


ntr = args.episodes - args.test_episodes
Ytr, Yte = np.concatenate(Y[:ntr]), np.concatenate(Y[ntr:])
rows = []
for lab in gens:
    Xtr, Xte, dz = np.concatenate(X[lab][:ntr]), np.concatenate(X[lab][ntr:]), Z[lab][0]
    for part, sl in (("[z; h]", slice(None)), ("z only", slice(0, dz)), ("h only", slice(dz, None))):
        r2 = r2_ridge(Xtr[:, sl], Ytr, Xte[:, sl], Yte, args.ridge)
        rows.append(dict(memory=lab, input=part, **{t: round(float(v), 3) for t, v in zip(TARGETS, r2)}))

with open(join(args.out, "probe_r2.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\nR^2 on {args.test_episodes} held-out episodes (ridge from the controller input; 1 = perfectly linearly readable)")
print(f"{'memory':<20} {'input':<8} " + " ".join(f"{t:>12}" for t in TARGETS))
for r in rows:
    print(f"{r['memory']:<20} {r['input']:<8} " + " ".join(f"{r[t]:12.3f}" for t in TARGETS))

# figure: R^2 of the full controller input, neutral targets only
neutral = TARGETS[:4]
full = [r for r in rows if r["input"] == "[z; h]"]
fig, ax = plt.subplots(figsize=(8, 3.6))
wbar = 0.8 / len(full)
for j, r in enumerate(full):
    ax.bar(np.arange(len(neutral)) + (j - (len(full) - 1) / 2) * wbar, [max(r[t], 0) for t in neutral], wbar,
           label=r["memory"], color=f"C{j}")
ax.set_xticks(range(len(neutral)), ["lateral offset", "heading error", "bend ahead", "speed"], fontsize=11)
ax.set_ylabel("$R^2$ of a linear map\nfrom the controller input", fontsize=11)
ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=10, ncol=2)
ax.set_title("How much road information a linear controller can read", fontsize=12)
fig.tight_layout(); fig.savefig(join(args.out, "fig_probe_r2.png"), dpi=160)
print(f"saved {args.out}/probe_r2.csv and fig_probe_r2.png")
