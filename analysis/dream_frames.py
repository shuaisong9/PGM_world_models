""" Look inside a dream: decode the imagined latents of a few dream episodes into frames, and plot
the reward head's tile probability along the dream.

    python -m analysis.dream_frames --memory original
    python -m analysis.dream_frames --memory rssm --tau 0.3
    python -m analysis.dream_frames --logdir exp_dir_kvae_joint_k8_long --memory kvae_joint_k8_long
-> eval_results/dream/frames_<memory>[_tau..].png  (rows = episodes, columns = dream steps)
   eval_results/dream/tiles_<memory>[_tau..].png   (tile probability per step)

Uses the dream controller ctrl_<memory>_dream if it exists (else a zero controller: a car that does nothing).
"""
import argparse
import os
from os.path import join, exists

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import Controller
from utils.misc import LSIZE, RSIZE, ASIZE
from train.dream_utils import load_any_memory, load_vae, RewardHead, DreamEnv, clip_actions

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", default="original")
p.add_argument("--tau", type=float, default=1.0)
p.add_argument("--ctrl", default=None, help="controller folder name (default <memory>_dream)")
p.add_argument("--episodes", type=int, default=4)
p.add_argument("--steps", type=int, default=300)
p.add_argument("--every", type=int, default=25)
p.add_argument("--data_dir", default="datasets/carracing")
p.add_argument("--out", default="eval_results/dream")
args = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
os.makedirs(args.out, exist_ok=True)

vae = load_vae(args.logdir, dev)
M = load_any_memory(args.logdir, args.memory, dev)
head = RewardHead().to(dev).eval()
head.load_state_dict(torch.load(join(args.logdir, "dream", args.memory, "reward_head.tar"), map_location=dev,
                                weights_only=False)["state_dict"])
env = DreamEnv(M, head, vae, args.data_dir, dev, tau=args.tau)
ctrl = Controller(LSIZE, RSIZE, ASIZE).to(dev)
cname = args.ctrl or f"{args.memory}_dream"
cpath = join(args.logdir, f"ctrl_{cname}", "best.tar")
if exists(cpath):
    ctrl.load_state_dict(torch.load(cpath, map_location=dev, weights_only=False)["state_dict"]); print("controller:", cpath)
else:
    torch.nn.init.zeros_(ctrl.fc.weight); torch.nn.init.zeros_(ctrl.fc.bias); print("no controller found: zero actions")

B = args.episodes
z = env.start_z[torch.arange(B, device=dev) % len(env.start_z)]
state = M.initial_state(B, dev)
frames, probs, acts = [], [], []
with torch.no_grad():
    for t in range(args.steps):
        if t % args.every == 0:
            frames.append(vae.decoder(z).cpu())
        a = clip_actions(ctrl.fc(torch.cat([z, state[0].float()], -1)))
        state = M.step(a, z, state)
        z_next = M.sample_next(state, args.tau).float()
        probs.append(torch.sigmoid(head.logit(state[0].float(), z, z_next)).cpu())
        acts.append(a.cpu())
        z = z_next
tag = args.memory + (f"_tau{args.tau:g}" if args.tau != 1.0 else "")
F_ = torch.stack(frames, 1)                                    # (B, n, 3, 64, 64)
fig, ax = plt.subplots(B, F_.size(1), figsize=(1.1 * F_.size(1), 1.2 * B))
for i in range(B):
    for j in range(F_.size(1)):
        ax[i, j].imshow(F_[i, j].permute(1, 2, 0).clamp(0, 1).numpy()); ax[i, j].axis("off")
        if i == 0:
            ax[i, j].set_title(f"t={j * args.every}", fontsize=7)
fig.suptitle(f"dream of {tag} (decoded latents)", fontsize=9); fig.tight_layout()
fig.savefig(join(args.out, f"frames_{tag}.png"), dpi=120)
P = torch.stack(probs, 1).numpy(); A = torch.stack(acts, 1).numpy()
fig, ax = plt.subplots(2, 1, figsize=(7, 4), sharex=True)
for i in range(B):
    ax[0].plot(P[i], lw=0.8)
ax[0].set_ylabel("tile probability"); ax[0].set_title(f"{tag}: reward head along the dream", fontsize=9)
ax[1].plot(A[0, :, 0], label="steer"); ax[1].plot(A[0, :, 1], label="gas"); ax[1].plot(A[0, :, 2], label="brake")
ax[1].set_xlabel("dream step"); ax[1].set_ylabel("action (episode 0)"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(join(args.out, f"tiles_{tag}.png"), dpi=120)
print(f"mean tile probability {P.mean():.4f} (first 50 steps {P[:, :50].mean():.4f}, last 50 {P[:, -50:].mean():.4f})")
print(f"saved {args.out}/frames_{tag}.png and tiles_{tag}.png")
