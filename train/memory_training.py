""" Shared training loop for the memory models (used by the train_*.py scripts).

Same pipeline as trainmdrnn.py (VAE latents, RolloutSequenceDataset, RMSprop,
ReduceLROnPlateau, EarlyStopping, best.tar checkpoints, wandb logging), with
metrics that are comparable across all models, computed on test sequences
with encoder-mean latents:
    test_metrics/energy_score   proper scoring rule, from samples (lower is better)
    test_metrics/mse_mean       MSE of the predictive mean (exact for MDNs, unbiased otherwise)
    test_metrics/nll_per_dim    exact NLL per latent dim (MDN heads only)
    test_metrics/epistemic_var  variance of member predictive means (ensembles only)
Checkpoints go to <logdir>/memory/<run_name>/, never to <logdir>/mdrnn/.
This file does not modify or import trainmdrnn.py.
"""
import argparse
import json
from os import makedirs
from os.path import join, exists

import numpy as np
import torch
import torch.nn.functional as f
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from utils.misc import save_checkpoint
from utils.misc import ASIZE, LSIZE, RSIZE, RED_SIZE, SIZE
from utils.learning import EarlyStopping
from utils.learning import ReduceLROnPlateau
from data.loaders import RolloutSequenceDataset
from data.latent_cache import LatentSequenceDataset
from models.vae import VAE

BSIZE = 16
SEQ_LEN = 32


def common_parser(description):
    """Arguments shared by every train_*.py script."""
    parser = argparse.ArgumentParser(description)
    parser.add_argument('--logdir', type=str, required=True)
    parser.add_argument('--include_reward', action='store_true')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--optim', type=str, default='rmsprop', choices=['rmsprop', 'adam'])
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--clip', type=float, default=0.0, help="grad-norm clipping, 0 = off (as original)")
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--eval_batches', type=int, default=100, help="test batches for sample metrics")
    parser.add_argument('--eval_samples', type=int, default=8)
    parser.add_argument('--data_dir', type=str, default='datasets/carracing')
    parser.add_argument('--noreload', action='store_true')
    # used by the experiments (defaults leave training unchanged)
    parser.add_argument('--data_fraction', type=float, default=1.0,
                        help="train on this fraction of the training rollout files (fixed random subset)")
    parser.add_argument('--match_steps', action='store_true',
                        help="with --data_fraction, scale epochs so the number of gradient steps matches full data")
    parser.add_argument('--tag', type=str, default='',
                        help="suffix added to the run/checkpoint name, e.g. _frac0.1")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=0,
                        help="total gradient steps (overrides --epochs); same budget for every memory model")
    parser.add_argument('--buffer_size', type=int, default=None,
                        help="files per buffer, train and val (default: 30 train / 10 val, as the original); "
                             ">= #train files makes one epoch one full pass")
    parser.add_argument('--latent_cache', type=str, default='',
                        help="dir from data.latent_cache: train on cached VAE posteriors instead of frames")
    return parser


def run(model_cls, model_name, model_kwargs, run_name, args):
    """Train model_cls(LSIZE, ASIZE, RSIZE, **model_kwargs) and save to <logdir>/memory/<run_name>/."""
    import wandb
    from utils.runlog import log_run, seed_everything
    run_name = run_name + args.tag
    seed_everything(args.seed)
    wandb.init(config={**vars(args), **model_kwargs, "model": model_name, "run_name": run_name})

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ---- VAE -------------------------------------------------------------------
    vae_file = join(args.logdir, 'vae', 'best.tar')
    assert exists(vae_file), "No trained VAE in the logdir..."
    state = torch.load(vae_file, map_location=device)
    print("Loading VAE at epoch {} with test error {}".format(state['epoch'], state['precision']))
    vae = VAE(3, LSIZE).to(device).eval()
    vae.load_state_dict(state['state_dict'])

    # ---- memory model ----------------------------------------------------------
    model = model_cls(LSIZE, ASIZE, RSIZE, **model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {run_name}: {n_params / 1e6:.2f}M parameters")
    wandb.summary["n_params"] = n_params

    if args.optim == 'rmsprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, alpha=.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)
    earlystopping = EarlyStopping('min', patience=30)

    mem_dir = join(args.logdir, 'memory', run_name)
    makedirs(mem_dir, exist_ok=True)
    log_run(mem_dir, {**vars(args), **model_kwargs, "model": model_name, "run_name": run_name}, args.seed)
    mem_file = join(mem_dir, 'best.tar')
    if exists(mem_file) and not args.noreload:
        ck = torch.load(mem_file, map_location=device)
        print("Loading {} at epoch {} with test error {}".format(run_name, ck["epoch"], ck["precision"]))
        model.load_state_dict(ck["state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck['scheduler'])
        earlystopping.load_state_dict(ck['earlystopping'])

    # ---- data ------------------------------------------------------------------
    transform = transforms.Lambda(lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)

    def dataset(split):
        buffer_size = args.buffer_size or {"train": 30, "val": 10}[split]
        if args.latent_cache:
            return LatentSequenceDataset(args.latent_cache, SEQ_LEN, buffer_size=buffer_size, split=split)
        return RolloutSequenceDataset(args.data_dir, SEQ_LEN, transform, buffer_size=buffer_size, split=split)

    if args.latent_cache:
        with open(join(args.latent_cache, 'meta.json')) as fh:
            meta = json.load(fh)
        assert (meta['epoch'], meta['precision']) == (state['epoch'], float(state['precision'])), \
            f"latent cache was built with another VAE: {meta}"
    # "test" in this file is the validation split (selection and LR schedule never see test)
    train_loader = DataLoader(dataset("train"), batch_size=BSIZE, num_workers=args.num_workers, shuffle=True,
                              drop_last=True, generator=torch.Generator().manual_seed(args.seed))
    test_loader = DataLoader(dataset("val"), batch_size=BSIZE, num_workers=args.num_workers, drop_last=True)

    epochs = args.epochs
    if args.data_fraction < 1.0:
        ds = train_loader.dataset
        assert hasattr(ds, '_files'), "data/loaders.py has no _files list; cannot subsample"
        files = list(ds._files)
        n_sub = max(1, int(round(args.data_fraction * len(files))))
        keep = sorted(np.random.RandomState(0).permutation(len(files))[:n_sub])
        ds._files = [files[i] for i in keep]
        ds._buffer_index, ds._cum_size = 0, None   # the loader may already have loaded a buffer
        print(f"Data fraction {args.data_fraction}: {n_sub} of {len(files)} training rollout files")
        if args.match_steps:
            # one epoch = one buffer of min(buffer_size, n_files) files
            buf = ds._buffer_size
            epochs = int(np.ceil(args.epochs * min(buf, len(files)) / min(buf, n_sub)))
            print(f"match_steps: {args.epochs} -> {epochs} epochs")
        wandb.summary["n_train_files"] = n_sub

    if args.steps > 0:
        steps_per_epoch = len(train_loader)
        epochs = int(np.ceil(args.steps / steps_per_epoch))
        print(f"steps={args.steps}: {steps_per_epoch} steps per pass over the train split -> {epochs} epochs")
    step_count = [0]

    def to_latent(obs, next_obs, sample=True):
        """(B, S, 3, SIZE, SIZE) x2 -> (S, B, LSIZE) x2, time-major.
        sample=True draws z from q(z|x) like the original; False uses the mean.
        With --latent_cache the inputs are (B, S, 2 * LSIZE) posterior stats [mu, logsigma]."""
        with torch.no_grad():
            if args.latent_cache:
                outs = []
                for x in (obs, next_obs):
                    mu, logsigma = x.transpose(0, 1).chunk(2, dim=-1)
                    outs.append(mu + logsigma.exp() * torch.randn_like(mu) if sample else mu.contiguous())
                return outs
            B, S = obs.shape[:2]
            outs = []
            for x in (obs, next_obs):
                x = f.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE,
                                  mode='bilinear', align_corners=True)
                mu, logsigma = vae.encoder(x)
                z = mu + logsigma.exp() * torch.randn_like(mu) if sample else mu
                outs.append(z.view(B, S, LSIZE).transpose(0, 1))
        return outs


    def batch_to_device(data):
        obs, action, reward, terminal, next_obs = [arr.to(device).float() for arr in data]
        return obs, action.transpose(0, 1), reward.transpose(0, 1), terminal.transpose(0, 1), next_obs


    def data_pass(epoch, train):
        model.train(train)
        loader = train_loader if train else test_loader
        loader.dataset.load_next_buffer()
        cum = {}
        n = 0
        pbar = tqdm(total=len(loader.dataset), desc="Epoch {} {}".format(epoch, "train" if train else "test"))
        for data in loader:
            if train and args.steps > 0 and step_count[0] >= args.steps:
                break
            obs, action, reward, terminal, next_obs = batch_to_device(data)
            z, z_next = to_latent(obs, next_obs)
            with torch.set_grad_enabled(train):
                losses = model.losses(action, z, reward, terminal, z_next, args.include_reward)
            if train:
                optimizer.zero_grad()
                losses['loss'].backward()
                if args.clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                optimizer.step()
                step_count[0] += 1
            n += 1
            for k, v in losses.items():
                cum[k] = cum.get(k, 0.0) + float(v.detach())
            avg = {k: v / n for k, v in cum.items()}
            if model.head.is_likelihood:      # show gmm per latent dim, like the original
                avg['head'] = avg['head'] / LSIZE
            pbar.set_postfix_str(" ".join(f"{k}={v:9.6f}" for k, v in avg.items()))
            pbar.update(BSIZE)
        pbar.close()
        return avg


    def energy_score(samples, y):
        """samples (n, N, L), y (N, L) -> mean energy score over N.
        ES = E||X - y|| - 1/2 E||X - X'||, a proper scoring rule for distributions."""
        n = samples.size(0)
        t1 = (samples - y.unsqueeze(0)).norm(dim=-1).mean(0)
        d = (samples.unsqueeze(0) - samples.unsqueeze(1)).norm(dim=-1)  # (n, n, N)
        t2 = d.sum((0, 1)) / (n * (n - 1))
        return (t1 - 0.5 * t2).mean()


    @torch.no_grad()
    def sample_metrics():
        model.eval()
        is_ens = model_name == 'ensemble'
        tot = {}
        nb = 0
        for i, data in enumerate(test_loader):
            if i >= args.eval_batches:
                break
            obs, action, reward, terminal, next_obs = batch_to_device(data)
            z, z_next = to_latent(obs, next_obs, sample=False)
            y = z_next.reshape(-1, LSIZE)
            s = model.sample_seq(action, z, args.eval_samples)
            m = {}
            if is_ens:   # corrected estimator, see exp_utils.epistemic_var
                from experiments.exp_utils import epistemic_var
                m["epistemic_var"] = epistemic_var(model, action, z, args.eval_samples)
            m["energy_score"] = energy_score(s, y).item()
            from experiments.exp_utils import mse_of_mean, predictive_mean
            mean = predictive_mean(model, action, z)
            m["mse_mean"] = ((mean - y).pow(2).mean() if mean is not None else mse_of_mean(s, y)).item()
            lp = model.log_prob_seq(action, z, z_next)
            if lp is not None:
                m["nll_per_dim"] = (-lp.mean() / LSIZE).item()
            for k, v in m.items():
                tot[k] = tot.get(k, 0.0) + v
            nb += 1
        return {k: v / max(nb, 1) for k, v in tot.items()}


    cur_best = None
    for e in range(epochs):
        tr = data_pass(e, train=True)
        te = data_pass(e, train=False)
        tm = sample_metrics()
        test_loss = te["loss"]
        print("Epoch {} test metrics: {}".format(e, " ".join(f"{k}={v:.4f}" for k, v in tm.items())))
        wandb.log({"epoch": e,
                   **{f"train/{k}": v for k, v in tr.items()},
                   **{f"test/{k}": v for k, v in te.items()},
                   **{f"test_metrics/{k}": v for k, v in tm.items()},
                   "lr": optimizer.param_groups[0]["lr"]}, step=e)
        scheduler.step(test_loss)
        earlystopping.step(test_loss)

        is_best = cur_best is None or test_loss < cur_best
        if is_best:
            cur_best = test_loss
            wandb.summary.update({f"best/{k}": v for k, v in tm.items()})
            wandb.summary["best/epoch"] = e
        save_checkpoint({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "earlystopping": earlystopping.state_dict(),
            "precision": test_loss,
            "metrics": tm,
            "model": model_name,
            "model_kwargs": {"latents": LSIZE, "actions": ASIZE, "hiddens": RSIZE, **model_kwargs},
            "seed": args.seed, "steps": step_count[0],
            "epoch": e}, is_best, join(mem_dir, 'checkpoint.tar'), mem_file)

        if earlystopping.stop:
            print("End of Training because of early stopping at epoch {}".format(e))
            break

    wandb.finish()
