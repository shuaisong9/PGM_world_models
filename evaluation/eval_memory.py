""" Evaluate the original MDRNN and the new memory models on identical test data.

    python -m evaluation.eval_memory --logdir exp_dir                  # original + every model in exp_dir/memory/
    python -m evaluation.eval_memory --logdir exp_dir --models original ssm_mdrnn ensemble5_lstm_mdrnn

"original" is exp_dir/mdrnn/best.tar from trainmdrnn.py, converted without
retraining. Any other name is a folder in exp_dir/memory/. Every model sees
the same test batches (encoder-mean latents, computed once) and the same
random seeds, and gets the same metrics as the training scripts' test_metrics:
    energy_score   proper scoring rule from samples, lower is better (all models)
    mse_mean       MSE of the predictive mean (exact for MDN models, unbiased sample estimate otherwise)
    nll_per_dim    exact NLL per latent dim (MDN-based models)
    epistemic_var  variance of member predictive means (ensembles; exact for MDN members,
                   bias-corrected for sample-based members)
Results: printed table, eval_results/memory_metrics.csv, and one wandb run.
"""
import argparse
import csv
import glob
from os import makedirs
from os.path import join, exists, basename, dirname

import numpy as np
import torch
import torch.nn.functional as f
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from utils.misc import LSIZE, RED_SIZE, SIZE
from data.loaders import RolloutSequenceDataset
from models.vae import VAE
from models.load_memory import load_memory, load_original_mdrnn
from models.ensemble_memory import EnsembleMemory
from experiments.exp_utils import epistemic_var, mse_of_mean, predictive_mean

parser = argparse.ArgumentParser("Memory model evaluation")
parser.add_argument('--logdir', type=str, required=True)
parser.add_argument('--models', nargs='*', default=None,
                    help="'original' and/or folder names in <logdir>/memory/ (default: all)")
parser.add_argument('--eval_batches', type=int, default=200, help="test batches (of 16 sequences)")
parser.add_argument('--eval_samples', type=int, default=8)
parser.add_argument('--temperature', type=float, default=1.0)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--data_dir', type=str, default='datasets/carracing')
parser.add_argument('--out', type=str, default='eval_results')
parser.add_argument('--no_wandb', action='store_true')
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BSIZE, SEQ_LEN = 16, 32

# ---- models ----------------------------------------------------------------
names = args.models
if names is None:
    names = ["original"] + sorted(basename(dirname(p)) for p in
                                  glob.glob(join(args.logdir, "memory", "*", "best.tar")))
models = {}
for name in names:
    if name == "original":
        path = join(args.logdir, "mdrnn", "best.tar")
        model, ck = load_original_mdrnn(path, device)
    else:
        path = join(args.logdir, "memory", name, "best.tar")
        model, ck = load_memory(path, device)
    models[name] = model
    print(f"{name:28s} epoch {ck['epoch']:3d}  {sum(p.numel() for p in model.parameters()) / 1e6:5.2f}M params  ({path})")
assert models, "no models found"

# ---- VAE and data ----------------------------------------------------------
vae_state = torch.load(join(args.logdir, 'vae', 'best.tar'), map_location=device)
vae = VAE(3, LSIZE).to(device).eval()
vae.load_state_dict(vae_state['state_dict'])

transform = transforms.Lambda(lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
test_dataset = RolloutSequenceDataset(args.data_dir, SEQ_LEN, transform, train=False, buffer_size=10)
# shuffled with a fixed seed: the evaluated batches cover all rollouts in the buffer,
# and are the same for every model and every run
test_loader = DataLoader(test_dataset, batch_size=BSIZE, num_workers=args.num_workers, drop_last=True,
                         shuffle=True, generator=torch.Generator().manual_seed(args.seed))


@torch.no_grad()
def to_latent_mean(x):
    """(B, S, 3, SIZE, SIZE) -> (S, B, LSIZE) encoder means, time-major."""
    B, S = x.shape[:2]
    x = f.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE, mode='bilinear', align_corners=True)
    mu, _ = vae.encoder(x)
    return mu.view(B, S, LSIZE).transpose(0, 1)


def energy_score(samples, y):
    """samples (n, N, L), y (N, L): mean over N of E||X - y|| - 1/2 E||X - X'||."""
    n = samples.size(0)
    t1 = (samples - y.unsqueeze(0)).norm(dim=-1).mean(0)
    d = (samples.unsqueeze(0) - samples.unsqueeze(1)).norm(dim=-1)
    return (t1 - 0.5 * d.sum((0, 1)) / (n * (n - 1))).mean()


# ---- evaluation: every model on the same batches ---------------------------
totals = {name: {} for name in models}
n_batches = 0
test_dataset.load_next_buffer()
with torch.no_grad():
    for b, data in enumerate(tqdm(test_loader, total=min(args.eval_batches, len(test_loader)))):
        if b >= args.eval_batches:
            break
        obs, action, _, _, next_obs = [arr.to(device).float() for arr in data]
        action = action.transpose(0, 1)
        z, z_next = to_latent_mean(obs), to_latent_mean(next_obs)
        y = z_next.reshape(-1, LSIZE)
        for name, model in models.items():
            torch.manual_seed(args.seed * 100003 + b)   # same randomness for every model
            m = {}
            s = model.sample_seq(action, z, args.eval_samples, args.temperature)
            if isinstance(model, EnsembleMemory):
                # corrected estimator (exact MDN means; no sampling-noise bias)
                m["epistemic_var"] = epistemic_var(model, action, z, args.eval_samples)
            m["energy_score"] = energy_score(s, y).item()
            mean = predictive_mean(model, action, z) if args.temperature == 1.0 else None
            m["mse_mean"] = ((mean - y).pow(2).mean() if mean is not None else mse_of_mean(s, y)).item()
            lp = model.log_prob_seq(action, z, z_next)
            if lp is not None:
                m["nll_per_dim"] = (-lp.mean() / LSIZE).item()
            for k, v in m.items():
                totals[name][k] = totals[name].get(k, 0.0) + v
        n_batches += 1

results = {name: {k: v / n_batches for k, v in t.items()} for name, t in totals.items()}
metrics = ["energy_score", "mse_mean", "nll_per_dim", "epistemic_var"]

# ---- report ----------------------------------------------------------------
print(f"\nEvaluated on {n_batches} test batches ({n_batches * BSIZE} sequences x {SEQ_LEN} steps), "
      f"{args.eval_samples} samples, tau={args.temperature}. Lower is better.\n")
print(f"{'model':28s}" + "".join(f"{m:>15s}" for m in metrics))
for name, r in results.items():
    print(f"{name:28s}" + "".join(f"{r[m]:15.4f}" if m in r else f"{'-':>15s}" for m in metrics))

makedirs(args.out, exist_ok=True)
csv_path = join(args.out, "memory_metrics.csv")
with open(csv_path, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["model"] + metrics)
    for name, r in results.items():
        w.writerow([name] + [r.get(m, "") for m in metrics])
print(f"\nSaved {csv_path}")

if not args.no_wandb:
    import os
    import wandb
    wandb.init(config=vars(args),
               job_type=os.environ.get("WANDB_JOB_TYPE", "eval_memory"),
               name=os.environ.get("WANDB_NAME", "eval_memory"))
    table = wandb.Table(columns=["model"] + metrics,
                        data=[[name] + [r.get(m) for m in metrics] for name, r in results.items()])
    log = {"memory_metrics": table}
    for m in ["energy_score", "mse_mean", "nll_per_dim"]:
        log[f"bar/{m}"] = wandb.plot.bar(table, "model", m, title=f"{m} (lower is better)")
    wandb.log(log)
    for name, r in results.items():
        wandb.summary.update({f"{name}/{k}": v for k, v in r.items()})
    wandb.finish()
