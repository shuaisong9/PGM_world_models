""" Shared helpers for the experiment scripts (exp1_*.py ... exp7_*.py).

Loading models and data, the test-batch loop, metrics (energy score, MSE,
NLL, epistemic variance), and saving results (CSV, PNG, wandb).
"""
import argparse
import csv
import os
from os import makedirs
from os.path import join, exists, dirname

import numpy as np
import torch
import torch.nn.functional as f
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.misc import LSIZE, RED_SIZE, SIZE
from data.loaders import RolloutSequenceDataset
from models.vae import VAE
from models import load_memory as _lm
from models.load_memory import load_memory, load_original_mdrnn
from models.ensemble_memory import EnsembleMemory
from models.memory_blocks import WorldMemory, MDNHead
from models.mlp_mdn import MLPMDN

_lm.MEMORY_CLASSES.setdefault("mlp_mdn", MLPMDN)   # so load_memory() can rebuild it

BSIZE = 16


# ---------------------------------------------------------------------------
# arguments, device, wandb
# ---------------------------------------------------------------------------
def base_parser(description, default_models=None):
    p = argparse.ArgumentParser(description)
    p.add_argument('--logdir', type=str, default='exp_dir')
    p.add_argument('--data_dir', type=str, default='datasets/carracing')
    p.add_argument('--models', nargs='*', default=default_models,
                   help="'original' or folder names in <logdir>/memory/")
    p.add_argument('--eval_batches', type=int, default=200, help="test batches of 16 sequences")
    p.add_argument('--eval_samples', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--out', type=str, default='eval_results')
    p.add_argument('--no_wandb', action='store_true')
    return p


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def init_wandb(args, name, job_type="eval"):
    """Start a wandb run (None if --no_wandb). Entity/project/group come from WANDB_* env vars."""
    if args.no_wandb:
        return None
    import wandb
    return wandb.init(config=vars(args),
                      job_type=os.environ.get("WANDB_JOB_TYPE", job_type),
                      name=os.environ.get("WANDB_NAME", name))


def log_wandb(run, rows, table_name, images=()):
    """Log a list of dicts as a wandb table, plus PNG files."""
    if run is None:
        return
    import wandb
    cols = list(dict.fromkeys(k for r in rows for k in r))
    table = wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rows])
    log = {table_name: table}
    for path in images:
        log[os.path.splitext(os.path.basename(path))[0]] = wandb.Image(path)
    run.log(log)


def finish_wandb(run):
    if run is not None:
        run.finish()


# ---------------------------------------------------------------------------
# models and data
# ---------------------------------------------------------------------------
def load_model(logdir, name, device):
    """'original' = exp_dir/mdrnn (converted); anything else = exp_dir/memory/<name>."""
    if name == "original":
        model, ck = load_original_mdrnn(join(logdir, "mdrnn", "best.tar"), device)
    else:
        model, ck = load_memory(join(logdir, "memory", name, "best.tar"), device)
    return model, ck


def load_models(logdir, names, device, required=False):
    """Load every model that exists; skip (with a message) the ones that don't."""
    models = {}
    for name in names:
        path = join(logdir, "mdrnn" if name == "original" else join("memory", name), "best.tar")
        if not exists(path):
            msg = f"missing {path}"
            if required:
                raise FileNotFoundError(msg)
            print(f"[skip] {name}: {msg}")
            continue
        models[name], ck = load_model(logdir, name, device)
        print(f"loaded {name:30s} epoch {ck['epoch']}")
    return models


def load_vae(logdir, device):
    state = torch.load(join(logdir, 'vae', 'best.tar'), map_location=device)
    vae = VAE(3, LSIZE).to(device).eval()
    vae.load_state_dict(state['state_dict'])
    return vae


def make_loader(data_dir, seq_len, num_workers, train=False, buffer_size=10, seed=0):
    """Sequences are shuffled with a fixed seed, so the first N batches are spread over all
    rollouts in the buffer (not just the first few files) and are identical across scripts."""
    transform = transforms.Lambda(lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
    ds = RolloutSequenceDataset(data_dir, seq_len, transform, train=train, buffer_size=buffer_size)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=BSIZE, num_workers=num_workers, shuffle=True, generator=gen,
                      drop_last=True)


@torch.no_grad()
def encode(vae, x, sample=False):
    """(B, S, 3, SIZE, SIZE) -> (S, B, LSIZE), time-major. Encoder mean unless sample=True."""
    B, S = x.shape[:2]
    x = f.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE, mode='bilinear', align_corners=True)
    mu, logsigma = vae.encoder(x)
    z = mu + logsigma.exp() * torch.randn_like(mu) if sample else mu
    return z.view(B, S, LSIZE).transpose(0, 1)


def batches(loader, vae, device, max_batches, sample=False):
    """Yield (b, action (S,B,A), z (S,B,L), z_next (S,B,L)) for the first max_batches batches."""
    loader.dataset.load_next_buffer()
    for b, data in enumerate(loader):
        if b >= max_batches:
            break
        obs, action, _, _, next_obs = [arr.to(device).float() for arr in data]
        yield b, action.transpose(0, 1), encode(vae, obs, sample), encode(vae, next_obs, sample)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def energy_score(samples, y):
    """samples (n, N, L), y (N, L): mean over N of E||X - y|| - 1/2 E||X - X'||. Lower is better."""
    n = samples.size(0)
    t1 = (samples - y.unsqueeze(0)).norm(dim=-1).mean(0)
    d = (samples.unsqueeze(0) - samples.unsqueeze(1)).norm(dim=-1)
    return (t1 - 0.5 * d.sum((0, 1)) / (n * (n - 1))).mean()


def is_mdn(model):
    return isinstance(model, WorldMemory) and isinstance(model.head, MDNHead)


@torch.no_grad()
def mdn_mean(model, feats):
    """Exact predictive mean sum_k pi_k mu_k of an MDN head. feats (N, H) -> (N, L)."""
    mus, _, logpi = model.head.params(feats)
    return (logpi.exp().unsqueeze(-1) * mus).sum(1)


@torch.no_grad()
def seq_features(model, action, z):
    """Backbone features for every position. (S,B,.) -> (S*B, H)."""
    feats = model.backbone(torch.cat([action, z], dim=-1))
    return feats.reshape(-1, feats.size(-1))


@torch.no_grad()
def epistemic_var(ens, action, z, n_samples):
    """Variance across ensemble members of their predictive means, averaged over dims and positions.

    MDN members: exact means sum_k pi_k mu_k, no sampling noise.
    Other members: means from n samples, with the unbiased correction
    Var_k(mean_k) - E_k[within-member sample variance] / n, since each
    n-sample mean carries aleatoric noise of variance sigma^2 / n.
    """
    if all(is_mdn(m) for m in ens.members):
        means = torch.stack([mdn_mean(m, seq_features(m, action, z)) for m in ens.members])  # (K, N, L)
        return means.var(0).mean().item()
    per = torch.stack([m.sample_seq(action, z, n_samples) for m in ens.members])  # (K, n, N, L)
    naive = per.mean(1).var(0)                       # (N, L)
    within = per.var(1).mean(0) / n_samples          # (N, L)
    return (naive - within).mean().item()


def mse_of_mean(samples, y):
    """Unbiased MSE of the predictive mean from n samples.

    E||mean(samples) - y||^2 = ||mu - y||^2 + tr(Sigma)/n, so the within-sample
    variance / n is subtracted. Without this, a model with wider predictions
    gets a worse 'MSE' just from sampling noise. samples (n, N, L), y (N, L)."""
    n = samples.size(0)
    return ((samples.mean(0) - y).pow(2) - samples.var(0) / n).mean()


@torch.no_grad()
def predictive_mean(model, action, z):
    """Exact predictive mean for MDN models and ensembles of MDNs, else None. (S*B, L)"""
    if is_mdn(model):
        return mdn_mean(model, seq_features(model, action, z))
    if isinstance(model, EnsembleMemory) and all(is_mdn(m) for m in model.members):
        return torch.stack([mdn_mean(m, seq_features(m, action, z)) for m in model.members]).mean(0)
    return None


@torch.no_grad()
def standard_metrics(model, action, z, z_next, n_samples, tau=1.0):
    """energy_score, mse_mean (exact mean for MDNs, unbiased sample estimate otherwise),
    nll_per_dim (if a density exists), epistemic_var (ensembles)."""
    y = z_next.reshape(-1, LSIZE)
    m = {}
    s = model.sample_seq(action, z, n_samples, tau)
    m["energy_score"] = energy_score(s, y).item()
    mean = predictive_mean(model, action, z) if tau == 1.0 else None
    m["mse_mean"] = ((mean - y).pow(2).mean() if mean is not None else mse_of_mean(s, y)).item()
    lp = model.log_prob_seq(action, z, z_next)
    if lp is not None:
        m["nll_per_dim"] = (-lp.mean() / LSIZE).item()
    if isinstance(model, EnsembleMemory):
        m["epistemic_var"] = epistemic_var(model, action, z, n_samples)
    return m


def evaluate(models, batch_iter, n_samples, seed=0, tau=1.0, extra_fn=None):
    """Score every model on the same batches with the same seeds.

    extra_fn(name, model, action, z, z_next) -> dict of additional metrics.
    Returns {name: {metric: mean over batches}}.
    """
    totals = {name: {} for name in models}
    nb = 0
    for b, action, z, z_next in batch_iter:
        for name, model in models.items():
            torch.manual_seed(seed * 100003 + b)
            m = standard_metrics(model, action, z, z_next, n_samples, tau)
            if extra_fn is not None:
                m.update(extra_fn(name, model, action, z, z_next))
            for k, v in m.items():
                totals[name][k] = totals[name].get(k, 0.0) + v
        nb += 1
    return {name: {k: v / max(nb, 1) for k, v in t.items()} for name, t in totals.items()}


# ---------------------------------------------------------------------------
# saving
# ---------------------------------------------------------------------------
def write_csv(rows, path):
    makedirs(dirname(path) or ".", exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


def print_table(rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    print("".join(f"{c:>18s}" for c in cols))
    for r in rows:
        print("".join(f"{r[c]:18.4f}" if isinstance(r.get(c), float) else f"{str(r.get(c, '-')):>18s}"
                      for c in cols))


def new_figure(ncols=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 3.8))
    return fig, (axes if ncols > 1 else [axes])


def save_figure(fig, path):
    makedirs(dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")
    return path
