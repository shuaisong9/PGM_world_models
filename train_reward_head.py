""" Step 1 of the dream experiment: teach the (frozen) memory model to predict rewards.

The memory models were trained without reward prediction, so we fit a small RewardHead on top
of each FROZEN memory model: from the memory state after action a_t and the next latent z_{t+1},
predict the reward r_t and whether the episode ends.

    python train_reward_head.py --logdir exp_dir --memory original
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
from dream_utils import load_any_memory, load_vae, RewardHead

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", default="original")
p.add_argument("--data_dir", default="datasets/carracing")
p.add_argument("--seq_len", type=int, default=32)
p.add_argument("--epochs", type=int, default=20)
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
    """-> memory features after each action (B, S, RSIZE), next latents (B, S, L), rewards, terminals."""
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
    return torch.stack(feats, 1), zn, reward, terminal


best = float("inf")
for epoch in range(args.epochs):
    tr.dataset.load_next_buffer(); head.train()
    for i, data in enumerate(tr):
        if i >= args.steps_per_epoch:
            break
        f, zn, r, d = features(data)
        r_hat, d_logit = head(f, zn)
        pos = d.mean().clamp(min=1e-4)
        loss = F.mse_loss(r_hat, r) + F.binary_cross_entropy_with_logits(
            d_logit, d, pos_weight=((1 - pos) / pos).clamp(max=100.0))
        opt.zero_grad(); loss.backward(); opt.step()
    # ---- test: reward MSE vs a constant baseline, done accuracy
    te.dataset.load_next_buffer(); head.eval()
    se, se0, n, tp, fn, fp = 0.0, 0.0, 0, 0, 0, 0
    with torch.no_grad():
        for j, data in enumerate(te):
            if j >= 40:
                break
            f, zn, r, d = features(data)
            r_hat, d_logit = head(f, zn)
            se += ((r_hat - r) ** 2).sum().item(); se0 += ((r - r.mean()) ** 2).sum().item(); n += r.numel()
            pd = torch.sigmoid(d_logit) > 0.5
            tp += (pd & (d > 0.5)).sum().item(); fn += (~pd & (d > 0.5)).sum().item(); fp += (pd & (d < 0.5)).sum().item()
    mse, r2 = se / n, 1 - se / max(se0, 1e-12)
    print(f"[{args.memory}] epoch {epoch}: reward MSE {mse:.4f}  R^2 {r2:.3f}  "
          f"done recall {tp / max(tp + fn, 1):.2f}  false alarms {fp}", flush=True)
    if run:
        run.log({"epoch": epoch, "reward_mse": mse, "reward_r2": r2, "done_recall": tp / max(tp + fn, 1)})
    if mse < best:
        best = mse
        torch.save({"state_dict": head.state_dict(), "epoch": epoch, "reward_mse": mse, "reward_r2": r2,
                    "memory": args.memory}, join(out_dir, "reward_head.tar"))
print(f"saved {out_dir}/reward_head.tar (best reward MSE {best:.4f})")
if run:
    run.finish()
