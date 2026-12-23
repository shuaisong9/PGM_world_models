""" Experiment 8: Kalman VAE (Fraccaro et al., 2017) — a linear-Gaussian
state-space prior on the VAE latents, with Kalman filtering/smoothing and
joint training.

Course link: LGSSM / Kalman filter / RTS smoother (exact inference on a chain),
variational inference and the ELBO, latent-variable models; "switching"
(mixture) dynamics as in switching state-space models.

Variants (--variant), all starting from the trained World Models VAE:
    frozen_k1   VAE frozen, one linear SSM          (E5's LGSSM, but fit on sampled latents by gradient)
    frozen_k8   VAE frozen, 8 switching linear SSMs (locally linear, globally nonlinear)
    joint_k1    VAE fine-tuned jointly with one linear SSM
    joint_k8    VAE fine-tuned jointly with 8 switching SSMs  (= KVAE)

Train one variant:
    python -m experiments.exp8_kvae --variant joint_k8 --train
Evaluate every trained variant plus baselines on the same test sequences:
    python -m experiments.exp8_kvae --eval

Metrics (pixels are comparable across ALL models, latent NLL only for frozen ones):
    elbo_per_frame   E_q[log p(x|a)] + H[q] + log p(a|prior), per frame, nats (higher better;
                     log p(x|a) is -sum (x - x_hat)^2 as in trainvae.py, the same constant for all)
                     baseline 'vae' uses the N(0, I) prior of the original World Models
    nll_per_dim      one-step latent NLL on encoder means (frozen variants, original, lstm_mdrnn)
    recon_mse        pixel MSE of decode(encoder mean)
    pred1_mse        pixel MSE of decode(predicted mean of a_t | frames < t)
    h-step curve     pixel MSE after a context of --context frames, open loop
    impute_mse       frames --gap are hidden: Kalman *smoothing* (uses past and future)
                     vs filtering / MDN-RNN / copy-last (past only)
"""
import argparse
import os
from os.path import join, exists

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.misc import LSIZE, ASIZE, RED_SIZE, SIZE
from data.loaders import RolloutSequenceDataset
from models.vae import VAE
from models.kvae import KalmanDynamics
from utils.runlog import log_run, seed_everything
from experiments.exp_utils import (get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       predictive_mean, write_csv, print_table, new_figure, save_figure, BSIZE)

VARIANTS = {"frozen_k1": (False, 1), "frozen_k8": (False, 8), "joint_k1": (True, 1), "joint_k8": (True, 8)}

p = argparse.ArgumentParser("Experiment 8: Kalman VAE")
p.add_argument('--logdir', default='exp_dir')
p.add_argument('--data_dir', default='datasets/carracing')
p.add_argument('--variant', choices=list(VARIANTS))
p.add_argument('--train', action='store_true')
p.add_argument('--eval', action='store_true')
p.add_argument('--state_dim', type=int, default=16)
p.add_argument('--seq_len', type=int, default=32)
p.add_argument('--epochs', type=int, default=30)
p.add_argument('--steps_per_epoch', type=int, default=300)
p.add_argument('--warmup_epochs', type=int, default=3, help="joint variants: dynamics only at first")
p.add_argument('--lr_dyn', type=float, default=3e-3)
p.add_argument('--lr_vae', type=float, default=1e-4)
p.add_argument('--eval_batches', type=int, default=100)
p.add_argument('--context', type=int, default=8)
p.add_argument('--gap', type=int, nargs=2, default=[12, 20], help="hidden frames [start, end)")
p.add_argument('--baselines', nargs='*', default=['original', 'lstm_mdrnn', 'rssm'])
p.add_argument('--num_workers', type=int, default=4)
p.add_argument('--tag', default='', help="suffix for the checkpoint folder, e.g. _long (eval reads the same tag)")
p.add_argument('--resume_from', default='', help="continue from <logdir>/kvae/<folder>/checkpoint.tar, e.g. joint_k8")
p.add_argument('--val_batches', type=int, default=20, help="fixed validation batches, the same every epoch")
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', default='eval_results')
p.add_argument('--no_wandb', action='store_true')
args = p.parse_args()
device = get_device()
seed_everything(args.seed)
KDIR = join(args.logdir, "kvae")


# ---------------------------------------------------------------------------
# data: raw frames, so pixel metrics are possible
# ---------------------------------------------------------------------------
def loader(train, buffer_size, shuffle_seed=None):
    tf = transforms.Lambda(lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
    ds = RolloutSequenceDataset(args.data_dir, args.seq_len, tf, train=train, buffer_size=buffer_size)
    g = torch.Generator().manual_seed(shuffle_seed if shuffle_seed is not None else args.seed)
    return DataLoader(ds, batch_size=BSIZE, shuffle=True, generator=g, drop_last=True,
                      num_workers=args.num_workers)


def frames_actions(data):
    """-> x (B, T, 3, R, R) with T = seq_len + 1, u (B, T-1, A)."""
    obs, action, _, _, next_obs = [d.to(device).float() for d in data]
    x = torch.cat([obs, next_obs[:, -1:]], 1)
    B, T = x.shape[:2]
    x = F.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE, mode='bilinear',
                      align_corners=True).view(B, T, 3, RED_SIZE, RED_SIZE)
    return x, action


def enc(vae, x):
    B, T = x.shape[:2]
    mu, logsigma = vae.encoder(x.reshape(B * T, 3, RED_SIZE, RED_SIZE))
    return mu.view(B, T, -1), logsigma.view(B, T, -1)


def dec(vae, a):
    B, T = a.shape[:2]
    return vae.decoder(a.reshape(B * T, -1)).view(B, T, 3, RED_SIZE, RED_SIZE)


def load_base_vae():
    vae = VAE(3, LSIZE).to(device)
    vae.load_state_dict(torch.load(join(args.logdir, 'vae', 'best.tar'), map_location=device)['state_dict'])
    return vae


def elbo_terms(vae, dyn, x, u, sample=True):
    """Per-sequence ELBO pieces, each (B,). dyn=None -> N(0, I) prior (the plain VAE)."""
    mu, logsigma = enc(vae, x)
    a = mu + logsigma.exp() * torch.randn_like(mu) if sample else mu
    recon = -((dec(vae, a) - x) ** 2).flatten(1).sum(1)                       # as in trainvae.py
    entropy = (logsigma + 0.5 * (1 + np.log(2 * np.pi))).flatten(1).sum(1)
    if dyn is None:
        prior = (-0.5 * (a ** 2 + np.log(2 * np.pi))).flatten(1).sum(1)
    else:
        prior = dyn.filter(a, u)["ll"].float()
    return recon, entropy, prior


# ---------------------------------------------------------------------------
# training one variant
# ---------------------------------------------------------------------------
def train():
    joint, K = VARIANTS[args.variant]
    out_dir = join(KDIR, args.variant + args.tag); os.makedirs(out_dir, exist_ok=True)
    log_run(out_dir, vars(args), args.seed)
    run = init_wandb(args, f"exp8_kvae_{args.variant}{args.tag}", job_type="train")
    vae = load_base_vae()
    dyn = KalmanDynamics(LSIZE, ASIZE, args.state_dim, K).to(device)
    start, warmup = 0, args.warmup_epochs
    if args.resume_from:
        ck = torch.load(join(KDIR, args.resume_from, "checkpoint.tar"), map_location=device, weights_only=False)
        assert ck["K"] == K and ck["joint"] == joint, "resume_from must be the same variant"
        dyn.load_state_dict(ck["dyn"])
        if joint:
            vae.load_state_dict(ck["vae"])
        start, warmup = ck["epoch"] + 1, 0          # VAE already adapted: no warm-up again
        print(f"resuming {args.resume_from} from epoch {ck['epoch']} (val elbo/frame {ck['elbo']:.2f}); "
              f"fresh optimiser{'' if 'opt_dyn' in ck else ' (old checkpoint has no optimiser state)'}")
    opt_dyn = torch.optim.Adam(dyn.parameters(), lr=args.lr_dyn)
    opt_vae = torch.optim.Adam(vae.parameters(), lr=args.lr_vae) if joint else None
    if args.resume_from and "opt_dyn" in ck:
        opt_dyn.load_state_dict(ck["opt_dyn"])
        if joint and ck.get("opt_vae"):
            opt_vae.load_state_dict(ck["opt_vae"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dyn, args.epochs)
    tr, te = loader(True, 30), loader(False, 10)
    te.dataset.load_next_buffer()
    val_set = []                                  # cached once: every epoch is scored on the same sequences
    for j, data in enumerate(te):
        if j >= args.val_batches:
            break
        x, u = frames_actions(data)
        val_set.append((x.half().cpu(), u.cpu()))
    best = -float("inf")
    for e in range(start, start + args.epochs):
        train_vae = joint and e - start >= warmup
        vae.train(train_vae); dyn.train()
        tr.dataset.load_next_buffer()
        tot, n = 0.0, 0
        for i, data in enumerate(tr):
            if i >= args.steps_per_epoch:
                break
            x, u = frames_actions(data)
            with torch.set_grad_enabled(train_vae):
                mu, logsigma = enc(vae, x)
                a = mu + logsigma.exp() * torch.randn_like(mu)
                if not train_vae:
                    a = a.detach()
            ll = dyn.filter(a, u)["ll"].float()
            if train_vae:
                recon = -((dec(vae, a) - x) ** 2).flatten(1).sum(1)
                entropy = (logsigma + 0.5 * (1 + np.log(2 * np.pi))).flatten(1).sum(1)
                loss = -(recon + entropy + ll).mean() / x.size(1)
                opt_vae.zero_grad()
            else:
                loss = -ll.mean() / x.size(1)
            opt_dyn.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(dyn.parameters()) + (list(vae.parameters()) if train_vae else []), 10.0)
            opt_dyn.step()
            if train_vae:
                opt_vae.step()
            tot += loss.item(); n += 1
        sched.step()
        # validation: full ELBO per frame on fixed test sequences
        vae.eval(); dyn.eval()
        val, m = 0.0, 0
        with torch.no_grad():
            for j, (xh, uc) in enumerate(val_set):
                x, u = xh.to(device).float(), uc.to(device)
                torch.manual_seed(j)
                r, h, pr = elbo_terms(vae, dyn, x, u)
                val += ((r + h + pr) / x.size(1)).mean().item(); m += 1
        val /= max(m, 1)
        print(f"[{args.variant}] epoch {e} train_loss {tot / max(n, 1):.3f} test_elbo/frame {val:.2f}"
              f"{'  (vae frozen)' if not train_vae else ''}", flush=True)
        if run:
            run.log({"epoch": e, "train/loss": tot / max(n, 1), "test/elbo_per_frame": val}, step=e)
        state = {"epoch": e, "elbo": val, "dyn": dyn.state_dict(), "K": K, "state_dim": args.state_dim,
                 "joint": joint, "vae": vae.state_dict() if joint else None,
                 "opt_dyn": opt_dyn.state_dict(), "opt_vae": opt_vae.state_dict() if joint else None}
        torch.save(state, join(out_dir, "checkpoint.tar"))
        if val > best:
            best = val
            torch.save(state, join(out_dir, "best.tar"))
    finish_wandb(run)


# ---------------------------------------------------------------------------
# evaluation of all variants + baselines on identical test sequences
# ---------------------------------------------------------------------------
def pix(a_hat, x):          # mean squared error per pixel, (B, T) -> scalar over chosen frames later
    return ((a_hat - x) ** 2).flatten(2).mean(-1)


@torch.no_grad()
def mdn_open_loop(model, u, z, n_obs, T):
    """Deterministic MDN-RNN prediction: observe z_{<n_obs}, then feed back its own predictive means.
    u (B, T-1, A), z (B, T, L) -> predicted latents for frames n_obs..T-1, (B, T-n_obs, L)."""
    seq = [z[:, t] for t in range(n_obs)]
    preds = []
    for t in range(n_obs, T):
        zz = torch.stack(seq, 0)                              # (t, B, L) time-major
        uu = u[:, :t].transpose(0, 1)                         # (t, B, A)
        nxt = predictive_mean(model, uu, zz).view(t, -1, LSIZE)[-1]
        preds.append(nxt); seq.append(nxt)
    return torch.stack(preds, 1)


@torch.no_grad()
def step_preds(model, u, z, n_obs, T):
    """Point predictions from a step-by-step memory (e.g. RSSM): real latents for frames < n_obs,
    then its own predictions fed back. Returns predicted latents for frames 1..T-1, (B, T-1, L)."""
    st = model.initial_state(z.size(0), device)
    preds, prev = [], z[:, 0]
    for t in range(T - 1):
        st = model.step(u[:, t], prev, st)
        nxt = model.mean_next(st)
        preds.append(nxt)
        prev = z[:, t + 1] if t + 1 < n_obs else nxt
    return torch.stack(preds, 1)


@torch.no_grad()
def evaluate():
    run = init_wandb(args, "exp8_kvae_eval")
    out = join(args.out, "exp8_kvae"); os.makedirs(out, exist_ok=True)
    base_vae = load_base_vae().eval()
    models = {}
    for v0 in VARIANTS:
        v = v0 + args.tag if exists(join(KDIR, v0 + args.tag, "best.tar")) else v0   # tagged run if any
        path = join(KDIR, v, "best.tar")
        if not exists(path):
            print(f"[skip] {v}: no {path}"); continue
        ck = torch.load(path, map_location=device, weights_only=False)
        dyn = KalmanDynamics(LSIZE, ASIZE, ck["state_dim"], ck["K"]).to(device).eval()
        dyn.load_state_dict(ck["dyn"])
        vae = base_vae
        if ck["joint"]:
            vae = VAE(3, LSIZE).to(device).eval(); vae.load_state_dict(ck["vae"])
        models[v] = (vae, dyn, ck["joint"])
        print(f"loaded {v} (epoch {ck['epoch']}, val elbo/frame {ck['elbo']:.2f})")
    mdns = load_models(args.logdir, args.baselines, device)

    T = args.seq_len + 1
    k, (g0, g1) = args.context, args.gap
    H = T - k
    rows = {name: {} for name in ["vae"] + list(models) + list(mdns) + ["copy_last"]}
    curves = {name: np.zeros(H) for name in list(models) + list(mdns) + ["copy_last"]}
    nb = 0

    def acc(name, key, val):
        rows[name][key] = rows[name].get(key, 0.0) + float(val)

    te = loader(False, 10, shuffle_seed=args.seed)
    te.dataset.load_next_buffer()
    for b, data in enumerate(te):
        if b >= args.eval_batches:
            break
        x, u = frames_actions(data)
        Bsz = x.size(0)
        torch.manual_seed(b)
        r, h, pr = elbo_terms(base_vae, None, x, u)
        acc("vae", "elbo_per_frame", ((r + h + pr) / T).mean())
        mu0, _ = enc(base_vae, x)
        acc("vae", "recon_mse", pix(dec(base_vae, mu0), x).mean())

        # ---- KVAE variants
        for name, (vae, dyn, joint) in models.items():
            torch.manual_seed(b)
            r, h, pr = elbo_terms(vae, dyn, x, u)
            acc(name, "elbo_per_frame", ((r + h + pr) / T).mean())
            mu, _ = enc(vae, x)
            acc(name, "recon_mse", pix(dec(vae, mu), x).mean())
            f = dyn.filter(mu, u)
            if not joint:   # same latent space as the MDN models -> comparable NLL
                acc(name, "nll_per_dim", (-f["ll_t"][:, 1:].mean() / LSIZE))
            acc(name, "pred1_mse", pix(dec(vae, f["pred_mean"][:, 1:].float()), x[:, 1:]).mean())
            # open loop after k context frames
            mask = torch.zeros(Bsz, T, dtype=torch.bool, device=device); mask[:, :k] = True
            fo = dyn.filter(mu, u, mask)
            curves[name] += pix(dec(vae, fo["pred_mean"][:, k:].float()), x[:, k:]).mean(0).cpu().numpy()
            # imputation: hide frames g0..g1-1
            mask = torch.ones(Bsz, T, dtype=torch.bool, device=device); mask[:, g0:g1] = False
            fi = dyn.filter(mu, u, mask)
            _, a_s = dyn.smooth(fi)
            acc(name, "impute_mse_smooth", pix(dec(vae, a_s[:, g0:g1].float()), x[:, g0:g1]).mean())
            acc(name, "impute_mse_filter", pix(dec(vae, fi["pred_mean"][:, g0:g1].float()), x[:, g0:g1]).mean())

        # ---- MDN-RNN baselines (encoder means of the base VAE)
        for name, model in mdns.items():
            uu, zz = u.transpose(0, 1), mu0[:, :-1].transpose(0, 1)
            lp = model.log_prob_seq(uu, zz, mu0[:, 1:].transpose(0, 1))
            if lp is not None:
                acc(name, "nll_per_dim", (-lp.mean() / LSIZE))
            if hasattr(model, "mean_next"):          # step-based memory (RSSM): no closed-form mean
                acc(name, "pred1_mse", pix(dec(base_vae, step_preds(model, u, mu0, T, T)), x[:, 1:]).mean())
                ol = step_preds(model, u, mu0, k, T)[:, k - 1:]
                curves[name] += pix(dec(base_vae, ol), x[:, k:]).mean(0).cpu().numpy()
                imp = step_preds(model, u, mu0, g0, T)[:, g0 - 1:g1 - 1]
                acc(name, "impute_mse_filter", pix(dec(base_vae, imp), x[:, g0:g1]).mean())
                continue
            pm = predictive_mean(model, uu, zz).view(T - 1, Bsz, LSIZE).transpose(0, 1)
            acc(name, "pred1_mse", pix(dec(base_vae, pm), x[:, 1:]).mean())
            ol = mdn_open_loop(model, u, mu0, k, T)
            curves[name] += pix(dec(base_vae, ol), x[:, k:]).mean(0).cpu().numpy()
            imp = mdn_open_loop(model, u, mu0, g0, g1)
            acc(name, "impute_mse_filter", pix(dec(base_vae, imp), x[:, g0:g1]).mean())

        # ---- copy last observed frame
        curves["copy_last"] += pix(x[:, k - 1:k].expand(-1, H, -1, -1, -1), x[:, k:]).mean(0).cpu().numpy()
        acc("copy_last", "pred1_mse", pix(x[:, :-1], x[:, 1:]).mean())
        acc("copy_last", "impute_mse_filter", pix(x[:, g0 - 1:g0].expand(-1, g1 - g0, -1, -1, -1), x[:, g0:g1]).mean())
        nb += 1

    table = []
    for name, d in rows.items():
        row = {"model": name}
        row.update({k2: v / nb for k2, v in d.items()})
        table.append(row)
    for name in curves:
        curves[name] /= nb
    cols = ["model", "elbo_per_frame", "nll_per_dim", "recon_mse", "pred1_mse",
            "impute_mse_smooth", "impute_mse_filter"]
    print_table(table, cols)
    write_csv(table, join(out, "metrics.csv"))
    write_csv([{"model": n, **{f"h{i + 1}": float(c[i]) for i in range(H)}} for n, c in curves.items()],
              join(out, "horizon.csv"))

    fig, ax = new_figure(2)
    for n, c in curves.items():
        ax[0].plot(np.arange(1, H + 1), c, ":" if n == "copy_last" else "-", label=n)
    ax[0].set_xlabel("frames predicted after context"); ax[0].set_ylabel("pixel MSE")
    ax[0].set_title("open-loop prediction"); ax[0].legend(fontsize=7)
    names = [r["model"] for r in table if "impute_mse_filter" in r]
    xs = np.arange(len(names))
    ax[1].bar(xs - 0.2, [next(r for r in table if r["model"] == n).get("impute_mse_filter", np.nan) for n in names],
              0.4, label="past only (filter / MDN / copy)")
    ax[1].bar(xs + 0.2, [next(r for r in table if r["model"] == n).get("impute_mse_smooth", np.nan) for n in names],
              0.4, label="past + future (Kalman smoother)")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    ax[1].set_ylabel("pixel MSE on hidden frames"); ax[1].set_title(f"imputation of frames {g0}-{g1 - 1}")
    ax[1].legend(fontsize=7)
    png = save_figure(fig, join(out, "exp8_kvae.png"))
    log_wandb(run, table, "exp8_kvae", images=[png])
    finish_wandb(run)


if args.train:
    assert args.variant, "--train needs --variant"
    train()
if args.eval:
    evaluate()
