""" Experiment 9: the RSSM as in PlaNet / Dreamer, compared on the same footing as Experiment 8.

Our earlier RSSM (models/rssm.py) observes the frozen World Models VAE latent z. PlaNet and Dreamer
observe the FRAMES, with the encoder and decoder trained together with the dynamics on one ELBO.
This experiment trains that version, with longer sequences (50 frames, as PlaNet/Dreamer) and longer
training (100 epochs x 500 steps, as the E8 long runs), and evaluates it with E8's pixel metrics.

Course link: state-space models, variational inference with an amortised filtering posterior q(s_t|h_t,x_t),
the sequence ELBO (reconstruction - KL), exact vs approximate inference (compare with the KVAE in E8).

Variants (--variant):
    pixel_scratch  pixel RSSM, encoder/decoder from scratch          (PlaNet / Dreamer as published)
    pixel_init     pixel RSSM, encoder/decoder from the World Models VAE weights
    latent_long    our latent RSSM on the frozen VAE, retrained with 50-frame sequences for as long
                   (saved as a memory model: exp_dir/memory/rssm_long, usable by every other script)

Train one variant (resumes automatically from its own checkpoint after a preemption):
    python -m experiments.exp9_rssm --variant pixel_scratch --train
Evaluate every trained variant plus baselines on the same 51-frame test sequences:
    python -m experiments.exp9_rssm --eval

Metrics (pixel MSE is comparable across all models):
    elbo_per_frame   lower bound on log p(x_{1:T} | a) per frame (pixel RSSMs, KVAE, plain VAE), same
                     squared-error decoder convention as E8, so the numbers are comparable
    recon_mse        decode the filtering posterior mean
    pred1_mse        one-step prediction: decode the prior mean before seeing each frame
    h-step curve     open loop after --context frames (prior means fed forward)
    impute_mse_*     hidden frames --gap: filter (past only) for every model, smoother for the KVAE
    tile_auc         pixel RSSMs: how well the reward head ranks new-tile steps (0.5 = chance)
"""
import argparse
import os
from os.path import join, exists

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from utils.misc import LSIZE, ASIZE, RSIZE, RED_SIZE, SIZE
from data.loaders import RolloutSequenceDataset
from models.vae import VAE
from models.kvae import KalmanDynamics
from models.rssm import RSSM
from models.pixel_rssm import PixelRSSM
from experiments.exp_utils import (get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       predictive_mean, write_csv, print_table, new_figure, save_figure, BSIZE)

VARIANTS = ("pixel_scratch", "pixel_init", "latent_long")

p = argparse.ArgumentParser("Experiment 9: PlaNet / Dreamer RSSM")
p.add_argument('--logdir', default='exp_dir')
p.add_argument('--data_dir', default='datasets/carracing')
p.add_argument('--variant', choices=VARIANTS)
p.add_argument('--train', action='store_true')
p.add_argument('--eval', action='store_true')
p.add_argument('--seq_len', type=int, default=50)
p.add_argument('--epochs', type=int, default=100)
p.add_argument('--steps_per_epoch', type=int, default=500)
p.add_argument('--lr', type=float, default=6e-4, help="Dreamer's world-model learning rate")
p.add_argument('--lr_latent', type=float, default=3e-4, help="latent_long, as train_rssm.py")
p.add_argument('--clip', type=float, default=100.0)
p.add_argument('--free_nats', type=float, default=1.0)
p.add_argument('--kl_balance', type=float, default=0.8)
p.add_argument('--no_reward', action='store_true', help="pixel variants: drop the reward term")
p.add_argument('--val_batches', type=int, default=20)
p.add_argument('--eval_batches', type=int, default=60)
p.add_argument('--context', type=int, default=8)
p.add_argument('--rolling', action='store_true',
               help="k-step-ahead errors with every frame up to t observed, averaged over many starting times t")
p.add_argument('--horizon_max', type=int, default=20, help="--rolling: predict up to this many frames ahead")
p.add_argument('--gap', type=int, nargs=2, default=[20, 30], help="hidden frames [start, end)")
p.add_argument('--baselines', nargs='*', default=['original', 'lstm_mdrnn', 'rssm', 'rssm_long'])
p.add_argument('--kvae', default='joint_k8_long', help="E8 KVAE run in exp_dir/kvae/ to compare with ('' = none)")
p.add_argument('--num_workers', type=int, default=4)
p.add_argument('--fresh', action='store_true', help="ignore an existing checkpoint and start over")
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', default='eval_results')
p.add_argument('--no_wandb', action='store_true')
args = p.parse_args()
device = get_device()
torch.manual_seed(args.seed)
RDIR = join(args.logdir, "rssm_pixel")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def loader(train, buffer_size, shuffle_seed=None):
    tf = transforms.Lambda(lambda x: np.transpose(x, (0, 3, 1, 2)) / 255)
    ds = RolloutSequenceDataset(args.data_dir, args.seq_len, tf, train=train, buffer_size=buffer_size)
    g = torch.Generator().manual_seed(shuffle_seed if shuffle_seed is not None else args.seed)
    return DataLoader(ds, batch_size=BSIZE, shuffle=True, generator=g, drop_last=True,
                      num_workers=args.num_workers)


def batch(data):
    """-> x (B, T, 3, 64, 64) with T = seq_len + 1, u (B, T-1, A), r (B, T-1), d (B, T-1)."""
    obs, action, reward, terminal, next_obs = [d.to(device).float() for d in data]
    x = torch.cat([obs, next_obs[:, -1:]], 1)
    B, T = x.shape[:2]
    x = F.interpolate(x.reshape(-1, 3, SIZE, SIZE), size=RED_SIZE, mode='bilinear',
                      align_corners=True).view(B, T, 3, RED_SIZE, RED_SIZE)
    return x, action, reward, terminal


def load_base_vae():
    vae = VAE(3, LSIZE).to(device)
    vae.load_state_dict(torch.load(join(args.logdir, 'vae', 'best.tar'), map_location=device)['state_dict'])
    return vae


def enc(vae, x, sample=False):
    B, T = x.shape[:2]
    mu, logsigma = vae.encoder(x.reshape(B * T, 3, RED_SIZE, RED_SIZE))
    z = mu + logsigma.exp() * torch.randn_like(mu) if sample else mu
    return z.view(B, T, -1), logsigma.view(B, T, -1)


def dec(vae, z):
    B, T = z.shape[:2]
    return vae.decoder(z.reshape(B * T, -1)).view(B, T, 3, RED_SIZE, RED_SIZE)


def pix(x_hat, x):
    return ((x_hat - x) ** 2).flatten(2).mean(-1)


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def make_model(variant):
    if variant == "latent_long":
        return RSSM(LSIZE, ASIZE, RSIZE, free_nats=args.free_nats, kl_balance=args.kl_balance).to(device)
    return PixelRSSM(ASIZE, free_nats=args.free_nats, kl_balance=args.kl_balance, reward=not args.no_reward).to(device)


def latent_loss(model, vae, x, u, r, d, sample=True):
    """latent_long: the memory-training loss of models/rssm.py on (sampled) frozen-VAE latents."""
    with torch.no_grad():
        z, _ = enc(vae, x, sample=sample)
    tm = lambda t: t.transpose(0, 1)
    return model.losses(tm(u), tm(z[:, :-1]), tm(r), tm(d), tm(z[:, 1:]), False)["loss"]


def train():
    v = args.variant
    out_dir = join(RDIR, v); os.makedirs(out_dir, exist_ok=True)
    run = init_wandb(args, f"exp9_rssm_{v}", job_type="train")
    vae = load_base_vae().eval()
    model = make_model(v)
    if v == "pixel_init":
        print(f"copied {model.init_from_vae(vae)} conv layers from the World Models VAE")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr_latent if v == "latent_long" else args.lr)
    start, best = 0, -float("inf")
    ck_path = join(out_dir, "checkpoint.tar")
    if exists(ck_path) and not args.fresh:
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optimizer"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resuming {v} from epoch {ck['epoch']} (best val {best:.3f})")
    tr, te = loader(True, 30), loader(False, 10)
    te.dataset.load_next_buffer()
    val_set = []
    for j, data in enumerate(te):
        if j >= args.val_batches:
            break
        x, u, r, d = batch(data)
        val_set.append((x.half().cpu(), u.cpu(), r.cpu(), d.cpu()))

    for e in range(start, args.epochs):
        model.train(); tr.dataset.load_next_buffer()
        tot, n, parts = 0.0, 0, {"recon": 0.0, "kl": 0.0, "reward": 0.0}
        for i, data in enumerate(tr):
            if i >= args.steps_per_epoch:
                break
            x, u, r, d = batch(data)
            if v == "latent_long":
                loss = latent_loss(model, vae, x, u, r, d)
            else:
                t = model.loss_terms(x, u, r, train=True)
                loss = -(t["recon"] - t["kl"] + t["reward"]).mean() / x.size(1)
                for k in parts:
                    parts[k] += t[k].mean().item() / x.size(1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            tot += loss.item(); n += 1
        # validation on fixed sequences: pixel variants = ELBO per frame (plain KL); latent = -loss
        model.eval(); val, m = 0.0, 0
        with torch.no_grad():
            for j, (xh, uc, rc, dc) in enumerate(val_set):
                x, u, r, d = xh.to(device).float(), uc.to(device), rc.to(device), dc.to(device)
                torch.manual_seed(j)
                if v == "latent_long":
                    val += -latent_loss(model, vae, x, u, r, d, sample=False).item()
                else:
                    val += (model.loss_terms(x, u, train=False)["elbo"] / x.size(1)).mean().item()
                m += 1
        val /= max(m, 1)
        extra = "" if v == "latent_long" else "  " + "  ".join(f"{k} {parts[k] / max(n, 1):.2f}" for k in parts)
        print(f"[{v}] epoch {e} train_loss {tot / max(n, 1):.3f} val {val:.3f}{extra}", flush=True)
        if run:
            run.log({"epoch": e, "train/loss": tot / max(n, 1), "test/val": val,
                     **({} if v == "latent_long" else {f"train/{k}": parts[k] / max(n, 1) for k in parts})}, step=e)
        is_best = val > best
        best = max(best, val)
        state = {"epoch": e, "val": val, "best": best, "state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                 "variant": v, "seq_len": args.seq_len, "free_nats": args.free_nats, "kl_balance": args.kl_balance}
        torch.save(state, ck_path)
        if is_best:
            torch.save(state, join(out_dir, "best.tar"))
            if v == "latent_long":       # also as a regular memory model: exp_dir/memory/rssm_long/best.tar
                mdir = join(args.logdir, "memory", "rssm_long"); os.makedirs(mdir, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "model": "rssm", "epoch": e, "precision": -val,
                            "model_kwargs": {"latents": LSIZE, "actions": ASIZE, "hiddens": RSIZE,
                                             "free_nats": args.free_nats, "kl_balance": args.kl_balance}},
                           join(mdir, "best.tar"))
    finish_wandb(run)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def pixel_rollout(model, x, u, observed):
    """Pixel RSSM with posterior MEANS at observed frames and prior MEANS elsewhere.
    Returns the decoded prediction made BEFORE each frame (prior mean), (B, T, 3, 64, 64)."""
    f = model.observe(model.embed(x), u, observed=observed, sample=False)
    return model.decode(f["h"], f["mp"]), f


@torch.no_grad()
def mdn_open_loop(model, u, z, n_obs, T):
    seq = [z[:, t] for t in range(n_obs)]
    preds = []
    for t in range(n_obs, T):
        zz = torch.stack(seq, 0)
        uu = u[:, :t].transpose(0, 1)
        nxt = predictive_mean(model, uu, zz).view(t, -1, LSIZE)[-1]
        preds.append(nxt); seq.append(nxt)
    return torch.stack(preds, 1)


@torch.no_grad()
def step_preds(model, u, z, n_obs, T):
    st = model.initial_state(z.size(0), device)
    preds, prev = [], z[:, 0]
    for t in range(T - 1):
        st = model.step(u[:, t], prev, st)
        nxt = model.mean_next(st)
        preds.append(nxt)
        prev = z[:, t + 1] if t + 1 < n_obs else nxt
    return torch.stack(preds, 1)


@torch.no_grad()
def evaluate_rolling():
    """k-step-ahead prediction with EVERY frame up to t observed, for k = 1..horizon_max, averaged over all starting
    times t = context .. T - horizon_max (same t for every k, so the horizons are comparable). k = 1 is the usual
    one-step error. Writes rolling.csv (mean per k) and rolling_per_sequence.csv (per sequence, k = 1, 10, 20)."""
    out = join(args.out, "exp9_rssm"); os.makedirs(out, exist_ok=True)
    base_vae = load_base_vae().eval()
    pixel = {}
    for v in ("pixel_scratch", "pixel_init"):
        path = join(RDIR, v, "best.tar")
        if exists(path):
            ck = torch.load(path, map_location=device, weights_only=False)
            mdl = PixelRSSM(ASIZE, free_nats=ck["free_nats"], kl_balance=ck["kl_balance"]).to(device).eval()
            mdl.load_state_dict(ck["state_dict"]); pixel[v] = mdl
    kv = None
    path = join(args.logdir, "kvae", args.kvae, "best.tar") if args.kvae else ""
    if path and exists(path):
        ck = torch.load(path, map_location=device, weights_only=False)
        dyn = KalmanDynamics(LSIZE, ASIZE, ck["state_dim"], ck["K"]).to(device).eval(); dyn.load_state_dict(ck["dyn"])
        kvae_vae = base_vae
        if ck["joint"]:
            kvae_vae = VAE(3, LSIZE).to(device).eval(); kvae_vae.load_state_dict(ck["vae"])
        kv = (f"kvae_{args.kvae}", kvae_vae, dyn)
    mdns = load_models(args.logdir, args.baselines, device)

    T, Hm = args.seq_len + 1, args.horizon_max
    starts = list(range(args.context, T - Hm + 1))
    assert starts, f"--seq_len {args.seq_len} too short for --context {args.context} and --horizon_max {Hm}"
    names = list(pixel) + ([kv[0]] if kv else []) + list(mdns) + ["copy_last"]
    tot = {n: np.zeros(Hm) for n in names}
    per_seq = {n: {h: [] for h in (1, 10, 20) if h <= Hm} for n in names}
    nb = 0
    te = loader(False, 10, shuffle_seed=args.seed)
    te.dataset.load_next_buffer()
    for b, data in enumerate(te):
        if b >= args.eval_batches:
            break
        x, u, r, d = batch(data)
        Bsz = x.size(0)
        mu0, _ = enc(base_vae, x)
        if kv:
            mu_k, _ = enc(kv[1], x)
        acc_b = {n: torch.zeros(Bsz, Hm, device=device) for n in names}
        for c in starts:                                   # frames 0 .. c-1 observed, predict frames c .. c+Hm-1
            obs = torch.zeros(Bsz, T, dtype=torch.bool, device=device); obs[:, :c] = True
            tgt = x[:, c:c + Hm]
            for v, mdl in pixel.items():
                pred, _ = pixel_rollout(mdl, x, u, obs)
                acc_b[v] += pix(pred[:, c:c + Hm], tgt)
            if kv:
                name, kvae_vae, dyn = kv
                f = dyn.filter(mu_k, u, obs)
                acc_b[name] += pix(dec(kvae_vae, f["pred_mean"][:, c:c + Hm].float()), tgt)
            for name, model in mdns.items():
                if hasattr(model, "mean_next"):
                    ol = step_preds(model, u, mu0, c, T)[:, c - 1:c - 1 + Hm]
                else:
                    ol = mdn_open_loop(model, u, mu0, c, c + Hm)
                acc_b[name] += pix(dec(base_vae, ol), tgt)
            acc_b["copy_last"] += pix(x[:, c - 1:c].expand(-1, Hm, -1, -1, -1), tgt)
        for n in names:
            e = (acc_b[n] / len(starts)).cpu().numpy()     # (B, Hm): per sequence, averaged over starting times
            tot[n] += e.mean(0)
            for h in per_seq[n]:
                per_seq[n][h].extend(e[:, h - 1].tolist())
        nb += 1
        print(f"batch {nb}/{args.eval_batches}", flush=True)
    write_csv([{"model": n, **{f"h{i + 1}": float(tot[n][i] / nb) for i in range(Hm)}} for n in names],
              join(out, "rolling.csv"))
    write_csv([{"model": n, "seq": i, **{f"h{h}": per_seq[n][h][i] for h in per_seq[n]}}
               for n in names for i in range(len(per_seq[n][1]))], join(out, "rolling_per_sequence.csv"))
    for n in names:
        print(f"{n:<26} " + "  ".join(f"h{h}={tot[n][h - 1] / nb:.5f}" for h in (1, 10, 20) if h <= Hm))
    print(f"saved {out}/rolling.csv and rolling_per_sequence.csv ({len(starts)} starting times per sequence)")


def auc(score, label):
    order = np.argsort(score); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    npos = label.sum(); nneg = len(label) - npos
    return float((ranks[label == 1].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


@torch.no_grad()
def evaluate():
    run = init_wandb(args, "exp9_rssm_eval")
    out = join(args.out, "exp9_rssm"); os.makedirs(out, exist_ok=True)
    base_vae = load_base_vae().eval()
    pixel = {}
    for v in ("pixel_scratch", "pixel_init"):
        path = join(RDIR, v, "best.tar")
        if not exists(path):
            print(f"[skip] {v}: no {path}"); continue
        ck = torch.load(path, map_location=device, weights_only=False)
        mdl = PixelRSSM(ASIZE, free_nats=ck["free_nats"], kl_balance=ck["kl_balance"]).to(device).eval()
        mdl.load_state_dict(ck["state_dict"]); pixel[v] = mdl
        print(f"loaded {v} (epoch {ck['epoch']}, val elbo/frame {ck['val']:.2f})")
    kv = None
    if args.kvae:
        path = join(args.logdir, "kvae", args.kvae, "best.tar")
        if exists(path):
            ck = torch.load(path, map_location=device, weights_only=False)
            dyn = KalmanDynamics(LSIZE, ASIZE, ck["state_dim"], ck["K"]).to(device).eval(); dyn.load_state_dict(ck["dyn"])
            kvae_vae = base_vae
            if ck["joint"]:
                kvae_vae = VAE(3, LSIZE).to(device).eval(); kvae_vae.load_state_dict(ck["vae"])
            kv = (f"kvae_{args.kvae}", kvae_vae, dyn)
            print(f"loaded KVAE {args.kvae} (epoch {ck['epoch']})")
        else:
            print(f"[skip] KVAE: no {path}")
    mdns = load_models(args.logdir, args.baselines, device)

    T = args.seq_len + 1
    k, (g0, g1) = args.context, args.gap
    H = T - k
    names = ["vae"] + list(pixel) + ([kv[0]] if kv else []) + list(mdns) + ["copy_last"]
    rows = {n: {} for n in names}
    curves = {n: np.zeros(H) for n in names if n != "vae"}
    scores = {v: ([], []) for v in pixel}
    nb = 0

    def acc(name, key, val):
        rows[name][key] = rows[name].get(key, 0.0) + float(val)

    per_seq = {n: [] for n in names}       # one-step error of every test sequence (mean over its frames), for scatter plots

    def acc1(name, err):                   # err: (B, T-1) per-frame pixel MSE of the one-step prediction
        acc(name, "pred1_mse", err.mean())
        per_seq[name].extend(err.mean(1).detach().cpu().tolist())

    te = loader(False, 10, shuffle_seed=args.seed)
    te.dataset.load_next_buffer()
    for b, data in enumerate(te):
        if b >= args.eval_batches:
            break
        x, u, r, d = batch(data)
        Bsz = x.size(0)
        ones = torch.ones(Bsz, T, dtype=torch.bool, device=device)
        ctx = torch.zeros_like(ones); ctx[:, :k] = True
        gap = ones.clone(); gap[:, g0:g1] = False

        # ---- plain VAE: ELBO with the N(0, I) prior (as E8)
        torch.manual_seed(b)
        mu0, ls0 = enc(base_vae, x)
        zs = mu0 + ls0.exp() * torch.randn_like(mu0)
        rec = -((dec(base_vae, zs) - x) ** 2).flatten(1).sum(1)
        ent = (ls0 + 0.5 * (1 + np.log(2 * np.pi))).flatten(1).sum(1)
        pri = (-0.5 * (zs ** 2 + np.log(2 * np.pi))).flatten(1).sum(1)
        acc("vae", "elbo_per_frame", ((rec + ent + pri) / T).mean())
        acc("vae", "recon_mse", pix(dec(base_vae, mu0), x).mean())

        # ---- pixel RSSMs
        for v, mdl in pixel.items():
            torch.manual_seed(b)
            t = mdl.loss_terms(x, u, r, train=False)
            acc(v, "elbo_per_frame", (t["elbo"] / T).mean())
            f = t["f"]
            pred, fm = pixel_rollout(mdl, x, u, ones)
            acc(v, "recon_mse", pix(mdl.decode(fm["h"], fm["mq"]), x).mean())
            acc1(v, pix(pred[:, 1:], x[:, 1:]))
            pred_ol, _ = pixel_rollout(mdl, x, u, ctx)
            curves[v] += pix(pred_ol[:, k:], x[:, k:]).mean(0).cpu().numpy()
            pred_g, _ = pixel_rollout(mdl, x, u, gap)
            acc(v, "impute_mse_filter", pix(pred_g[:, g0:g1], x[:, g0:g1]).mean())
            if mdl.use_reward:
                r_hat = mdl.rew(torch.cat([fm["h"][:, 1:], fm["mq"][:, 1:]], -1)).squeeze(-1)
                scores[v][0].append(r_hat.flatten().cpu()); scores[v][1].append((r > 0).flatten().cpu())

        # ---- KVAE (E8), its own VAE
        if kv:
            name, kvae_vae, dyn = kv
            torch.manual_seed(b)
            mu, ls = enc(kvae_vae, x)
            a = mu + ls.exp() * torch.randn_like(mu)
            rec = -((dec(kvae_vae, a) - x) ** 2).flatten(1).sum(1)
            ent = (ls + 0.5 * (1 + np.log(2 * np.pi))).flatten(1).sum(1)
            acc(name, "elbo_per_frame", ((rec + ent + dyn.filter(a, u)["ll"].float()) / T).mean())
            acc(name, "recon_mse", pix(dec(kvae_vae, mu), x).mean())
            fk = dyn.filter(mu, u)
            acc1(name, pix(dec(kvae_vae, fk["pred_mean"][:, 1:].float()), x[:, 1:]))
            fo = dyn.filter(mu, u, ctx)
            curves[name] += pix(dec(kvae_vae, fo["pred_mean"][:, k:].float()), x[:, k:]).mean(0).cpu().numpy()
            fi = dyn.filter(mu, u, gap)
            _, a_s = dyn.smooth(fi)
            acc(name, "impute_mse_smooth", pix(dec(kvae_vae, a_s[:, g0:g1].float()), x[:, g0:g1]).mean())
            acc(name, "impute_mse_filter", pix(dec(kvae_vae, fi["pred_mean"][:, g0:g1].float()), x[:, g0:g1]).mean())

        # ---- memory models on the frozen VAE (original, lstm_mdrnn, rssm, rssm_long)
        for name, model in mdns.items():
            uu, zz = u.transpose(0, 1), mu0[:, :-1].transpose(0, 1)
            acc(name, "recon_mse", pix(dec(base_vae, mu0), x).mean())
            if hasattr(model, "mean_next"):
                acc1(name, pix(dec(base_vae, step_preds(model, u, mu0, T, T)), x[:, 1:]))
                ol = step_preds(model, u, mu0, k, T)[:, k - 1:]
                curves[name] += pix(dec(base_vae, ol), x[:, k:]).mean(0).cpu().numpy()
                imp = step_preds(model, u, mu0, g0, T)[:, g0 - 1:g1 - 1]
                acc(name, "impute_mse_filter", pix(dec(base_vae, imp), x[:, g0:g1]).mean())
                continue
            pm = predictive_mean(model, uu, zz).view(T - 1, Bsz, LSIZE).transpose(0, 1)
            acc1(name, pix(dec(base_vae, pm), x[:, 1:]))
            ol = mdn_open_loop(model, u, mu0, k, T)
            curves[name] += pix(dec(base_vae, ol), x[:, k:]).mean(0).cpu().numpy()
            imp = mdn_open_loop(model, u, mu0, g0, g1)
            acc(name, "impute_mse_filter", pix(dec(base_vae, imp), x[:, g0:g1]).mean())

        # ---- copy last observed frame
        curves["copy_last"] += pix(x[:, k - 1:k].expand(-1, H, -1, -1, -1), x[:, k:]).mean(0).cpu().numpy()
        acc1("copy_last", pix(x[:, :-1], x[:, 1:]))
        acc("copy_last", "impute_mse_filter", pix(x[:, g0 - 1:g0].expand(-1, g1 - g0, -1, -1, -1), x[:, g0:g1]).mean())
        nb += 1

    table = []
    for name, dct in rows.items():
        row = {"model": name}
        row.update({k2: val / nb for k2, val in dct.items()})
        if name in scores and scores[name][0]:
            s_, y_ = torch.cat(scores[name][0]).numpy(), torch.cat(scores[name][1]).numpy().astype(int)
            row["tile_auc"] = auc(s_, y_)
        for hh in (1, 10, 25, H):
            if name in curves and hh <= H:
                row[f"open_loop_h{hh}"] = float(curves[name][hh - 1] / nb)
        table.append(row)
    for name in curves:
        curves[name] /= nb
    cols = ["model", "elbo_per_frame", "recon_mse", "pred1_mse", "open_loop_h10", "open_loop_h25",
            f"open_loop_h{H}", "impute_mse_smooth", "impute_mse_filter", "tile_auc"]
    print_table(table, cols)
    write_csv(table, join(out, "metrics.csv"))
    write_csv([{"model": n, "seq": i, "pred1_mse": v} for n, vals in per_seq.items() for i, v in enumerate(vals)],
              join(out, "pred1_per_sequence.csv"))
    write_csv([{"model": n, **{f"h{i + 1}": float(c[i]) for i in range(H)}} for n, c in curves.items()],
              join(out, "horizon.csv"))

    fig, ax = new_figure(2)
    for n, c in curves.items():
        ax[0].plot(np.arange(1, H + 1), c, ":" if n == "copy_last" else ("--" if n.startswith("pixel") else "-"), label=n)
    ax[0].set_xlabel("frames predicted after context"); ax[0].set_ylabel("pixel MSE")
    ax[0].set_title(f"open-loop prediction (context {k})"); ax[0].legend(fontsize=7)
    names_i = [r["model"] for r in table if "impute_mse_filter" in r]
    xs = np.arange(len(names_i))
    get = lambda n, key: next(r for r in table if r["model"] == n).get(key, np.nan)
    ax[1].bar(xs - 0.2, [get(n, "impute_mse_filter") for n in names_i], 0.4, label="past only (filter)")
    ax[1].bar(xs + 0.2, [get(n, "impute_mse_smooth") for n in names_i], 0.4, label="past + future (KVAE smoother)")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(names_i, rotation=40, ha="right", fontsize=7)
    ax[1].set_ylabel("pixel MSE on hidden frames"); ax[1].set_title(f"imputation of frames {g0}-{g1 - 1}")
    ax[1].legend(fontsize=7)
    png = save_figure(fig, join(out, "exp9_rssm.png"))
    log_wandb(run, table, "exp9_rssm", images=[png])
    finish_wandb(run)


if args.train:
    assert args.variant, "--train needs --variant"
    train()
if args.eval and args.rolling:
    evaluate_rolling()
elif args.eval:
    evaluate()
