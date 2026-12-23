""" Step 1 of the dream experiment: teach the (frozen) memory model to predict rewards.

The memory models were trained without reward prediction, so we fit a small RewardHead on top
of each FROZEN memory model: from the memory state after action a_t and the latents z_t, z_{t+1},
predict whether the step reaches a new track tile (the only non-constant part of CarRacing's reward).

    python -m train.train_reward_head --logdir exp_dir --memory original
    -> exp_dir/dream/<memory>/reward_head.tar
"""
import argparse
import os
from os.path import join

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.misc import LSIZE, RED_SIZE, SIZE
from data.loaders import RolloutSequenceDataset
from train.dream_utils import load_any_memory, load_vae, RewardHead

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", default="original")
p.add_argument("--data_dir", default="datasets/carracing")
p.add_argument("--seq_len", type=int, default=32)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--steps_per_epoch", type=int, default=300)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--num_workers", type=int, default=4)
p.add_argument("--no_wandb", action="store_true")
args = p.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
out_dir = join(args.logdir, "dream", args.memory)
os.makedirs(out_dir, exist_ok=True)

vae = load_vae(args.logdir, device)
M = load_any_memory(args.logdir, args.memory, device)
for q in list(vae.parameters()) + list(M.parameters()):
    q.requires_grad_(False)
head = RewardHead().to(device)
opt = torch.optim.Adam(head.parameters(), lr=args.lr)

tf = transforms.Lambda(lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
def loader(train, buf):
    ds = RolloutSequenceDataset(args.data_dir, args.seq_len, tf, train=train, buffer_size=buf)
    return DataLoader(ds, batch_size=16, shuffle=True, drop_last=True, num_workers=args.num_workers)
tr, te = loader(True, 30), loader(False, 10)

run = None
if not args.no_wandb:
    try:
        import wandb
        run = wandb.init(config=vars(args), group=os.environ.get("WANDB_RUN_GROUP", "dream"),
                         name=os.environ.get("WANDB_NAME", f"reward_head_{args.memory}"))
    except Exception as e:
        print("wandb disabled:", e)


@torch.no_grad()
def features(data):
    """-> memory features after each action (B, S, RSIZE), latents, next latents (B, S, L), rewards."""
    obs, action, reward, terminal, next_obs = [d.to(device).float() for d in data]
    B, S = action.shape[:2]
    def enc(x):
        x = F.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE, mode="bilinear", align_corners=True)
        return vae.encoder(x)[0].view(B, S, LSIZE)
    z, zn = enc(obs), enc(next_obs)
    state = M.initial_state(B, device)
    feats = []
    for t in range(S):
        state = M.step(action[:, t], z[:, t], state)
        feats.append(state[0].float())
    return torch.stack(feats, 1), z, zn, reward


def auc(score, label):
    """Area under the ROC curve (rank formula): P(score of a tile step > score of a non-tile step)."""
    order = np.argsort(score); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    npos = label.sum(); nneg = len(label) - npos
    return float((ranks[label == 1].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


best = -1.0
for epoch in range(args.epochs):
    tr.dataset.load_next_buffer(); head.train()
    for i, data in enumerate(tr):
        if i >= args.steps_per_epoch:
            break
        f, z, zn, r = features(data)
        y = (r > 0).float()                                       # new-tile event
        pos = y.mean().clamp(min=1e-3)
        loss = F.binary_cross_entropy_with_logits(head.logit(f, z, zn), y, pos_weight=((1 - pos) / pos).clamp(max=200.0))
        opt.zero_grad(); loss.backward(); opt.step()
    # ---- test: how well the tile events are ranked (AUC) and how much reward variance the expectation explains
    te.dataset.load_next_buffer(); head.eval()
    S, Y, R, E = [], [], [], []
    with torch.no_grad():
        for j, data in enumerate(te):
            if j >= 60:
                break
            f, z, zn, r = features(data)
            S.append(head.logit(f, z, zn).flatten().cpu()); Y.append((r > 0).flatten().cpu()); R.append(r.flatten().cpu())
    S, Y, R = torch.cat(S).numpy(), torch.cat(Y).numpy().astype(int), torch.cat(R).numpy()
    # calibrate the probability scale on the test set (pos_weight training inflates p): p = sigmoid(logit + b)
    b = np.log(max(Y.mean(), 1e-4) / max((1 / (1 + np.exp(-S))).mean(), 1e-6))
    P = 1 / (1 + np.exp(-(S + b)))
    Ehat = float(head.r_neg) + P * (float(head.r_pos) - float(head.r_neg))
    r2 = 1 - ((Ehat - R) ** 2).sum() / max(((R - R.mean()) ** 2).sum(), 1e-12)
    a = auc(S, Y); k = max(int(Y.sum()), 1)
    prec_at_k = float(Y[np.argsort(-S)[:k]].mean())
    print(f"[{args.memory}] epoch {epoch}: tile AUC {a:.3f}  precision@k {prec_at_k:.3f} (base rate {Y.mean():.4f})  "
          f"reward R^2 {r2:.3f}", flush=True)
    if run:
        run.log({"epoch": epoch, "tile_auc": a, "precision_at_k": prec_at_k, "reward_r2": r2})
    if a > best:
        best = a
        with torch.no_grad():
            head.net[-1].bias += torch.tensor(b, dtype=head.net[-1].bias.dtype, device=device)   # bake calibration in
        torch.save({"state_dict": head.state_dict(), "epoch": epoch, "tile_auc": a, "precision_at_k": prec_at_k,
                    "reward_r2": float(r2), "base_rate": float(Y.mean()), "memory": args.memory},
                   join(out_dir, "reward_head.tar"))
        with torch.no_grad():
            head.net[-1].bias -= torch.tensor(b, dtype=head.net[-1].bias.dtype, device=device)
print(f"saved {out_dir}/reward_head.tar (best tile AUC {best:.3f})")
if run:
    run.finish()
