"""Open-loop rollout check for the MDN-RNN (ctallec/world-models layout).

Warm up M on the first --context real frames, then let it imagine the next
--horizon steps from its own predictions (using the real actions), decode
the predicted latents with V, and compare them with the real frames.

Usage (from the repo root):
    python -m evaluation.rollout_viz --logdir exp_dir \
        --rollout datasets/carracing/thread_0/rollout_0.npz \
        --context 10 --horizon 30 --temperature 1.0
Outputs (in --out):
    rollout_grid.png   rows: real | M mode | M sample, one column every --every steps
    latent_error.png   latent MSE vs horizon, compared with a "copy last frame" baseline
"""
import argparse
import os
from os.path import join

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from models.vae import VAE
from models.mdrnn import MDRNNCell
from utils.misc import LSIZE, ASIZE, RSIZE, RED_SIZE

parser = argparse.ArgumentParser()
parser.add_argument("--logdir", required=True, help="dir containing vae/ and mdrnn/")
parser.add_argument("--rollout", required=True, help="one .npz rollout (ideally from the test set)")
parser.add_argument("--context", type=int, default=10, help="real frames used to warm up h")
parser.add_argument("--horizon", type=int, default=30, help="imagined steps")
parser.add_argument("--start", type=int, default=50, help="first frame (skip the zoom-in at the start)")
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--every", type=int, default=3, help="column spacing in the grid")
parser.add_argument("--gaussians", type=int, default=5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="rollout_check")
parser.add_argument("--no_wandb", action="store_true", help="skip wandb logging")
args = parser.parse_args()

if not args.no_wandb:
    import wandb
    # entity / project / group come from WANDB_* env vars, like the training scripts
    wandb.init(config=vars(args),
               job_type=os.environ.get("WANDB_JOB_TYPE", "rollout_check"),
               name=os.environ.get("WANDB_NAME", "rollout_check"))

torch.manual_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(args.out, exist_ok=True)

# ---- load V and M --------------------------------------------------------
vae = VAE(3, LSIZE).to(device).eval()
vae.load_state_dict(torch.load(join(args.logdir, "vae", "best.tar"), map_location=device)["state_dict"])

mdrnn = MDRNNCell(LSIZE, ASIZE, RSIZE, args.gaussians).to(device).eval()
rnn_state = torch.load(join(args.logdir, "mdrnn", "best.tar"), map_location=device)["state_dict"]
# the trained MDRNN uses nn.LSTM (keys end in _l0); the cell uses nn.LSTMCell
mdrnn.load_state_dict({k.replace("_l0", ""): v for k, v in rnn_state.items()})

# ---- load one rollout ----------------------------------------------------
data = np.load(args.rollout)
T = args.context + args.horizon
sl = slice(args.start, args.start + T)
obs = torch.tensor(data["observations"][sl], dtype=torch.float32, device=device)  # (T, H, W, 3)
obs = obs.permute(0, 3, 1, 2) / 255.0
obs = F.interpolate(obs, size=RED_SIZE, mode="bilinear", align_corners=True)     # (T, 3, 64, 64)
actions = torch.tensor(data["actions"][sl], dtype=torch.float32, device=device)  # (T, ASIZE)


def sample_gmm(mus, sigmas, logpi, tau, mode=False):
    """mus, sigmas: (1, G, L); logpi: (1, G)."""
    if mode:  # mean of the most likely component
        k = logpi.argmax(dim=-1)
        return mus[0, k]
    logits = logpi / tau
    k = torch.distributions.Categorical(logits=logits).sample()
    return mus[0, k] + sigmas[0, k] * np.sqrt(tau) * torch.randn_like(mus[0, k])


with torch.no_grad():
    mu, logsigma = vae.encoder(obs.contiguous())
    # mu, logsigma = vae.encoder(obs)
    z_real = mu  # use encoder means as "ground truth" latents (no sampling noise)

    def rollout(mode):
        h = (torch.zeros(1, RSIZE, device=device), torch.zeros(1, RSIZE, device=device))
        preds = []
        z = z_real[0:1]
        for t in range(T - 1):
            mus, sigmas, logpi, _, _, h = mdrnn(actions[t:t + 1], z, h)
            z_next = sample_gmm(mus, sigmas, logpi, args.temperature, mode=mode)
            if t + 1 < args.context:
                z = z_real[t + 1:t + 2]          # teacher forcing during warm-up
            else:
                preds.append(z_next)
                z = z_next                       # open loop: feed own prediction
        return torch.cat(preds, dim=0)           # (horizon, L)

    z_mode = rollout(mode=True)
    z_samp = rollout(mode=False)
    z_true = z_real[args.context:]

    # ---- image grid --------------------------------------------------------
    idx = list(range(0, args.horizon, args.every))
    rows = [obs[args.context:][idx], vae.decoder(z_mode[idx]), vae.decoder(z_samp[idx])]
    save_image(torch.cat(rows, dim=0), join(args.out, "rollout_grid.png"), nrow=len(idx), padding=2)

    # ---- latent error vs horizon -------------------------------------------
    err_mode = ((z_mode - z_true) ** 2).mean(-1).cpu().numpy()
    err_samp = ((z_samp - z_true) ** 2).mean(-1).cpu().numpy()
    err_copy = ((z_real[args.context - 1:args.context] - z_true) ** 2).mean(-1).cpu().numpy()

steps = np.arange(1, args.horizon + 1)
plt.figure(figsize=(6, 4))
plt.plot(steps, err_mode, label="M (mode)")
plt.plot(steps, err_samp, label=f"M (sample, τ={args.temperature})")
plt.plot(steps, err_copy, "--", label="copy last frame")
plt.xlabel("imagined steps")
plt.ylabel("latent MSE")
plt.legend()
plt.tight_layout()
plt.savefig(join(args.out, "latent_error.png"), dpi=150)
print(f"saved to {args.out}/  |  mean latent MSE  mode={err_mode.mean():.4f}  "
      f"sample={err_samp.mean():.4f}  copy-last={err_copy.mean():.4f}")

if not args.no_wandb:
    xs = steps.tolist()
    wandb.log({
        "rollout/grid": wandb.Image(join(args.out, "rollout_grid.png"),
                                    caption="rows: real | M mode | M sample"),
        "rollout/latent_error_png": wandb.Image(join(args.out, "latent_error.png")),
        "rollout/latent_error": wandb.plot.line_series(
            xs=xs,
            ys=[err_mode.tolist(), err_samp.tolist(), err_copy.tolist()],
            keys=["M (mode)", f"M (sample, tau={args.temperature})", "copy last frame"],
            title="Latent MSE vs imagined steps", xname="imagined steps"),
    })
    wandb.summary.update({
        "rollout/mse_mode_mean": float(err_mode.mean()),
        "rollout/mse_sample_mean": float(err_samp.mean()),
        "rollout/mse_copy_mean": float(err_copy.mean()),
        "rollout/mse_mode_step1": float(err_mode[0]),
        "rollout/mse_mode_last": float(err_mode[-1]),
        # first imagined step where M is no better than copying the last frame
        "rollout/steps_beating_copy": int(np.argmax(err_mode >= err_copy)) if (err_mode >= err_copy).any()
                                      else int(args.horizon),
    })
    wandb.finish()