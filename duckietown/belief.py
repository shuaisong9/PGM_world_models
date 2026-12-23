"""Lane-pose belief from V, V+M and an LGSSM Kalman filter, with and without camera frame drops.

Subcommands (each writes run.json with git SHA, config, seed):
    encode    encoder mean/log-sigma of every frame, cached per split
    killtest  ridge z -> (d, phi): fit on train, alpha on val, R^2/RMSE on test
    lgssm     EM-fit LGSSMs (state dims, on sampled train latents), pick the dim on val log-lik
    evaluate  belief RMSE under drops + 90% coverage of the 1-step z prediction

Latents are cached as <logdir>/latents/<prefix><split>.npz: prefix '' for the base VAE on the main data,
'fresh/' for the fresh test episodes, 'kvae_joint_k8_s<seed>/' for the VAE fine-tuned inside a joint KVAE.

Indexing (repo convention, see duckietown/convert.py): frame t is the result of actions[t];
M and the LGSSM predict z_{t+1} from (z_t, actions[t+1]).
"""
import argparse
import itertools
import json
from os import makedirs
from os.path import join, dirname

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from data.split import split_files, SPLITS
from models.kvae import KalmanDynamics
from models.lgssm import DT, init_lgssm, em_step, kalman_filter, kalman_filter_masked
from models.load_memory import load_memory
from models.vae import VAE
from utils.misc import ASIZE, LSIZE
from utils.runlog import log_run, seed_everything

TARGETS = ("d", "phi")
BELIEFS = ("V_hold", "V+M", "LGSSM_KF", "RSSM", "KVAE_frozen", "KVAE_joint")
ALPHAS = np.logspace(-4, 4, 17)
N_BOOT = 2000
Z90 = 1.6448536269514722


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def latents_path(logdir: str, split: str) -> str:
    """split may carry a prefix, e.g. 'fresh/test' or 'kvae_joint_k8_s0/train'."""
    return join(logdir, "latents", f"{split}.npz")


@torch.no_grad()
def encode(args) -> None:
    """Encode every non-empty split of --data_dir with the base VAE, or with the VAE of a joint KVAE
    checkpoint (--vae_ckpt), into latents/<prefix><split>.npz."""
    device = torch.device("cuda")
    state = torch.load(args.vae_ckpt or join(args.logdir, "vae", "best.tar"), map_location=device,
                       weights_only=False)
    vae = VAE(3, LSIZE).to(device).eval()
    vae.load_state_dict(state["state_dict"] if "state_dict" in state else state["vae"])
    out_dir = dirname(latents_path(args.logdir, args.prefix + "train"))
    makedirs(out_dir, exist_ok=True)
    log_run(out_dir, {**vars(args), "vae_epoch": state["epoch"]}, 0)
    for split in SPLITS:
        out = {k: [] for k in ("mu", "logsigma", "actions", "d", "phi", "sigma")}
        files = split_files(args.data_dir, split)
        if not files:
            continue
        for f in files:
            with np.load(f) as z:
                x = torch.from_numpy(z["observations"]).to(device).permute(0, 3, 1, 2).contiguous().float() / 255
                mu, ls = vae.encoder(x)
                out["mu"].append(mu.cpu().numpy())
                out["logsigma"].append(ls.cpu().numpy())
                for k in ("actions", "d", "phi", "sigma"):
                    out[k].append(z[k])
        np.savez(latents_path(args.logdir, args.prefix + split), files=np.array(files),
                 **{k: np.stack(v) for k, v in out.items()})
        print(split, len(files), "episodes", np.stack(out["mu"]).shape)


@torch.no_grad()
def recon(args) -> None:
    """Grid of val frames (top) and decoder(encoder mean) reconstructions (bottom), plus val MSE per pixel."""
    from torchvision.utils import save_image
    device = torch.device("cuda")
    state = torch.load(join(args.logdir, "vae", "best.tar"), map_location=device)
    vae = VAE(3, LSIZE).to(device).eval()
    vae.load_state_dict(state["state_dict"])
    rng = np.random.RandomState(args.seed)
    xs, mse = [], []
    for f in split_files(args.data_dir, "val"):
        with np.load(f) as z:
            x = torch.from_numpy(z["observations"]).to(device).permute(0, 3, 1, 2).contiguous().float() / 255
        r = vae.decoder(vae.encoder(x)[0])
        mse.append(((r - x) ** 2).mean().item())
        xs.append(x[rng.randint(len(x))])
    x = torch.stack(xs[:12])
    grid = torch.cat([x, vae.decoder(vae.encoder(x)[0])])
    makedirs(args.out, exist_ok=True)
    save_image(grid, join(args.out, "vae_recon_val.png"), nrow=12)
    print(f"VAE epoch {state['epoch']}, val loss {state['precision']:.3f}, val per-pixel MSE {np.mean(mse):.5f}")


def load_split(logdir: str, split: str) -> dict:
    with np.load(latents_path(logdir, split)) as z:
        return {k: z[k] for k in z.files}


def targets(D: dict) -> np.ndarray:
    return np.stack([D["d"], D["phi"]], -1)                      # (N, T, 2)


# ---------------------------------------------------------------------------
# readout: ridge per target, standardised inputs, alpha picked on val
# ---------------------------------------------------------------------------
class Readout:
    def __init__(self, X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray):
        self.scaler = StandardScaler().fit(X_tr)
        Xt, Xv = self.scaler.transform(X_tr), self.scaler.transform(X_va)
        self.models, self.alphas = [], []
        for j in range(Y_tr.shape[1]):
            scores = [r2_score(Y_va[:, j], Ridge(alpha=a).fit(Xt, Y_tr[:, j]).predict(Xv)) for a in ALPHAS]
            a = float(ALPHAS[int(np.argmax(scores))])
            self.alphas.append(a)
            self.models.append(Ridge(alpha=a).fit(Xt, Y_tr[:, j]))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        shape = X.shape[:-1]
        Xs = self.scaler.transform(X.reshape(-1, X.shape[-1]))
        return np.stack([m.predict(Xs) for m in self.models], -1).reshape(*shape, len(self.models))


class MLPReadout:
    """Secondary readout: MLP (duckietown/probe.py settings) on standardised inputs, epoch chosen on val."""
    def __init__(self, X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray, seed: int = 0):
        from duckietown.probe import MLP, fit
        self.device = torch.device("cuda")
        self.scaler = StandardScaler().fit(X_tr)
        X = {k: torch.from_numpy(self.scaler.transform(v)).float().to(self.device)
             for k, v in (("train", X_tr), ("val", X_va))}
        seed_everything(seed)
        self.model, _ = fit(MLP(X_tr.shape[1]).to(self.device), X, {"train": Y_tr, "val": Y_va}, self.device, seed)
        self.alphas = [np.nan, np.nan]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        shape = X.shape[:-1]
        Xs = torch.from_numpy(self.scaler.transform(X.reshape(-1, X.shape[-1]))).float().to(self.device)
        return self.model.predict(Xs).reshape(*shape, 2)


READOUTS = {"ridge": Readout, "mlp": MLPReadout}


def flat(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, x.shape[-1])


def active_dims(logdir: str, mode: str = "all", prefix: str = "") -> np.ndarray:
    """'all', or 'active': active units of the VAE, Var_x(E_q[z_u]) >= 0.01 on train frames (Burda et al., 2016)."""
    mu = flat(load_split(logdir, prefix + "train")["mu"])
    return np.arange(mu.shape[1]) if mode == "all" else np.flatnonzero(mu.var(0) >= 0.01)


class DimReadout:
    """Readout on a fixed subset of latent dims."""
    def __init__(self, inner, dims: np.ndarray):
        self.inner, self.dims, self.alphas = inner, dims, inner.alphas

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.inner(X[..., self.dims])


def z_readout(logdir: str, kind: str = "ridge", dims_mode: str = "all", prefix: str = "") -> DimReadout:
    tr, va = load_split(logdir, prefix + "train"), load_split(logdir, prefix + "val")
    dims = active_dims(logdir, dims_mode, prefix)
    return DimReadout(READOUTS[kind](flat(tr["mu"][..., dims]), flat(targets(tr)),
                                     flat(va["mu"][..., dims]), flat(targets(va))), dims)


def boot_idx(n: int, seed: int = 0) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, n, size=(N_BOOT, n))


def ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def killtest(args) -> None:
    out = join(args.out, "killtest" if args.dims == "all" else f"killtest_{args.dims}", args.prefix)
    log_run(out, vars(args), 0)
    ro = z_readout(args.logdir, "ridge", args.dims, args.prefix)
    print("latent dims used:", ro.dims.tolist(), "of", LSIZE, "| active units:",
          len(active_dims(args.logdir, "active", args.prefix)))
    te = load_split(args.logdir, args.prefix + args.test_split)
    Y, P = targets(te), ro(te["mu"])                             # (N, T, 2)
    idx = boot_idx(Y.shape[0])
    rows = []
    for j, name in enumerate(TARGETS):
        y, p = Y[..., j], P[..., j]
        r2 = r2_score(y.ravel(), p.ravel())
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        r2_b = [r2_score(y[i].ravel(), p[i].ravel()) for i in idx]
        rmse_b = [np.sqrt(np.mean((y[i] - p[i]) ** 2)) for i in idx]
        rows.append({"target": name, "r2": r2, "r2_lo": ci(r2_b)[0], "r2_hi": ci(r2_b)[1],
                     "rmse": rmse, "rmse_lo": ci(rmse_b)[0], "rmse_hi": ci(rmse_b)[1],
                     "target_std": float(y.std()), "alpha": ro.alphas[j],
                     "pass_r2_0.8": bool(r2 >= 0.8)})
        # per-sigma breakdown (sigma = per-episode action noise)
        for s in np.unique(te["sigma"]):
            m = te["sigma"] == s
            rows.append({"target": f"{name}@sigma={s:.1f}", "r2": r2_score(y[m].ravel(), p[m].ravel()),
                         "rmse": float(np.sqrt(np.mean((y[m] - p[m]) ** 2))), "target_std": float(y[m].std())})
    write_csv(rows, join(out, "killtest.csv"))
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------------------
# LGSSM fit
# ---------------------------------------------------------------------------
def tens(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(DT)


def lgssm(args) -> None:
    out = join(args.logdir, "lgssm", f"seed{args.seed}")
    log_run(out, vars(args), args.seed)
    seed_everything(args.seed)
    tr, va = load_split(args.logdir, "train"), load_split(args.logdir, "val")
    rng = np.random.RandomState(args.seed)
    Z = tr["mu"] + np.exp(tr["logsigma"]) * rng.randn(*tr["mu"].shape)   # sampled latents, as for M
    Ztr, Utr = tens(Z), tens(tr["actions"][:, 1:])
    Zva, Uva = tens(va["mu"]), tens(va["actions"][:, 1:])
    res = {}
    for d in args.state_dims:
        p = init_lgssm(Ztr, Utr, d)
        curve = []
        for it in range(args.em_iters):
            p, ll = em_step(p, Ztr, Utr)
            curve.append(ll / Ztr.size(0))
        val_ll = kalman_filter(p, Zva, Uva)[4].sum().item() / Zva.size(0)
        drops = [i for i in range(1, len(curve)) if curve[i] < curve[i - 1] - 1e-6 * abs(curve[i - 1])]
        print(f"seed {args.seed} d={d}: train ll/seq {curve[-1]:.1f}  val ll/seq {val_ll:.1f}  EM drops {drops[:5]}")
        res[d] = {"params": p, "curve": curve, "val_ll_per_seq": val_ll, "em_decreases": drops}
    best = max(res, key=lambda d: res[d]["val_ll_per_seq"])
    torch.save({"best_dim": best, "fits": res}, join(out, "lgssm.pt"))
    write_csv([{"seed": args.seed, "state_dim": d, "train_ll_per_seq": r["curve"][-1],
                "val_ll_per_seq": r["val_ll_per_seq"], "chosen": d == best, "em_decreases": len(r["em_decreases"])}
               for d, r in res.items()], join(out, "selection.csv"))
    print("chosen state dim", best)


# ---------------------------------------------------------------------------
# beliefs under frame drops
# ---------------------------------------------------------------------------
def drop_mask(shape: tuple[int, int], p: float, seed: int, burst_len: int = 1) -> np.ndarray:
    """True = frame observed. burst_len 1: i.i.d. drops with rate p. burst_len B > 1: two-state Markov
    chain with mean outage length B frames and stationary drop fraction p. Frame 0 is always observed."""
    rng = np.random.RandomState(seed)
    if burst_len <= 1:
        m = rng.rand(*shape) >= p
    else:
        stay, start = 1 - 1 / burst_len, p / (burst_len * (1 - p))
        u = rng.rand(*shape)
        m = np.ones(shape, bool)
        for t in range(1, shape[1]):
            m[:, t] = np.where(m[:, t - 1], u[:, t] >= start, u[:, t] >= stay)
    m[:, 0] = True
    return m


def belief_hold(Z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = Z.copy()
    for t in range(1, Z.shape[1]):
        out[~mask[:, t], t] = out[~mask[:, t], t - 1]
    return out


def norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1 + torch.erf(x / np.sqrt(2)))


@torch.no_grad()
def belief_m(model, Z: np.ndarray, A: np.ndarray, mask: np.ndarray, device, Zs: np.ndarray):
    """Belief z_hat (N,T,L) and per-(n,t,dim) 90% coverage of z_{t+1} (N,T-1,L), against the encoder
    mean Z and against a sample Zs ~ q(z|x) (the quantity M was trained to predict)."""
    N, T, _ = Z.shape
    Zt, At = torch.from_numpy(Z).float().to(device), torch.from_numpy(A).float().to(device)
    Zst = torch.from_numpy(Zs).float().to(device)
    cover_s = []
    Mt = torch.from_numpy(mask).to(device)
    state = model.initial_state(N, device)
    zhat, cover, pred = [], [], None
    for t in range(T):
        zt = Zt[:, t] if t == 0 else torch.where(Mt[:, t, None], Zt[:, t], pred)
        zhat.append(zt)
        if t == T - 1:
            break
        state = model.step(At[:, t + 1], zt, state)
        mus, sig, logpi = model.head.params(state[0])          # (N,G,L), (N,G,L), (N,G)
        pi = logpi.exp().unsqueeze(-1)
        pred = (pi * mus).sum(1)                                 # exact mixture mean
        for target, acc in ((Zt, cover), (Zst, cover_s)):
            F = (pi * norm_cdf((target[:, t + 1, None] - mus) / sig)).sum(1)   # mixture CDF at the truth
            acc.append((F >= 0.05) & (F <= 0.95))
    return (torch.stack(zhat, 1).cpu().numpy(), torch.stack(cover, 1).cpu().numpy(),
            torch.stack(cover_s, 1).cpu().numpy())


def belief_kf(p: dict, Z: np.ndarray, A: np.ndarray, mask: np.ndarray, Zs: np.ndarray):
    """Filtered state means (N,T,d) and 90% coverage of z_{t+1} (N,T-1,L) against Z and Zs (see belief_m)."""
    mf, _, mp, Pp = kalman_filter_masked(p, tens(Z), tens(A[:, 1:]), torch.from_numpy(mask))
    mean = mp[:, 1:] @ p["C"].T + p["c"]
    var = torch.einsum("ld,ntde,le->ntl", p["C"], Pp[:, 1:], p["C"]) + p["R"]
    half = Z90 * var.sqrt()
    return (mf.numpy(), ((tens(Z[:, 1:]) - mean).abs() <= half).numpy(),
            ((tens(Zs[:, 1:]) - mean).abs() <= half).numpy())


@torch.no_grad()
def belief_rssm(model, Z: np.ndarray, A: np.ndarray, mask: np.ndarray, device, Zs: np.ndarray, n_samples: int = 64):
    """RSSM features [h_t, s_t] (N,T,H+S): s_t is the posterior mean given z_t on observed frames and the
    prior mean on dropped ones. 90% coverage of z_{t+1} under the prior predictive, a mixture over
    n_samples draws of s_{t+1} (targets as in belief_m)."""
    from models.rssm import _gauss
    N, T, _ = Z.shape
    Zt, At, Zst = (torch.from_numpy(x).float().to(device) for x in (Z, A, Zs))
    Mt = torch.from_numpy(mask).to(device)
    h = Zt.new_zeros(N, model.H)
    feats, cover, cover_s = [], [], []
    for t in range(T):
        mp, _ = _gauss(model.prior(h))
        mq, _ = _gauss(model.post(torch.cat([h, Zt[:, t]], -1)))
        s = torch.where(Mt[:, t, None], mq, mp)
        feats.append(torch.cat([h, s], -1))
        if t == T - 1:
            break
        h = model.gru(model.inp(torch.cat([s, At[:, t + 1]], -1)), h)
        mp, sp = _gauss(model.prior(h))
        draws = mp + sp * torch.randn(n_samples, *mp.shape, device=device)
        mu, sd = model._emit(h.expand(n_samples, -1, -1), draws)
        for target, acc in ((Zt, cover), (Zst, cover_s)):
            F = norm_cdf((target[:, t + 1] - mu) / sd).mean(0)
            acc.append((F >= 0.05) & (F <= 0.95))
    return (torch.stack(feats, 1).cpu().numpy(), torch.stack(cover, 1).cpu().numpy(),
            torch.stack(cover_s, 1).cpu().numpy())


@torch.no_grad()
def belief_kvae(dyn, Z: np.ndarray, A: np.ndarray, mask: np.ndarray, device, Zs: np.ndarray):
    """KVAE filtered state means (N,T,d), predict-only on dropped frames, and 90% coverage of z_{t+1}
    under the one-step predictive N(C_t m_{t|t-1}, S_t) (targets as in belief_m)."""
    Zt, Zst = (torch.from_numpy(x).float().to(device) for x in (Z, Zs))
    f = dyn.filter(Zt, torch.from_numpy(A[:, 1:]).float().to(device), torch.from_numpy(mask).to(device))
    mean = f["pred_mean"][:, 1:]
    half = Z90 * torch.diagonal(f["pred_cov"][:, 1:], dim1=-2, dim2=-1).sqrt()
    cover, cover_s = (((tgt[:, 1:].double() - mean).abs() <= half).cpu().numpy() for tgt in (Zt, Zst))
    return torch.stack(f["m_f"], 1).float().cpu().numpy(), cover, cover_s


def with_sample(D: dict) -> dict:
    """D plus 'zs', one fixed draw z ~ q(z|x) per frame (the quantity the memory models are trained on)."""
    return {**D, "zs": D["mu"] + np.exp(D["logsigma"]) * np.random.RandomState(0).randn(*D["mu"].shape)}


def state_readout(fn, tr: dict, va: dict, kind: str = "ridge"):
    """Readout from a belief state (filtered on train with no drops) to (d, phi); selection on val."""
    def full(D):
        return fn(D, np.ones(D["mu"].shape[:2], bool))[0]
    return READOUTS[kind](flat(full(tr)), flat(targets(tr)), flat(full(va)), flat(targets(va)))


def state_beliefs(args, device) -> list[tuple]:
    """(name, model seed, fn(D, mask) -> (states, cover, cover_s), readout, test data, coverage dims) for
    every state-space belief requested in --beliefs."""
    base = {s: with_sample(load_split(args.logdir, s)) for s in ("train", "val")}
    base_te = with_sample(load_split(args.logdir, args.test_split))
    base_dims = active_dims(args.logdir, args.dims)
    out = []

    def add(name, seed, fn, D, te, dims):
        out.append((name, seed, fn, state_readout(fn, D["train"], D["val"], args.readout), te, dims))

    for s in args.model_seeds:
        if "LGSSM_KF" in args.beliefs:
            ck = torch.load(join(args.logdir, "lgssm", f"seed{s}", "lgssm.pt"), weights_only=False)
            p = ck["fits"][ck["best_dim"]]["params"]
            add("LGSSM_KF", s, lambda D, m, p=p: belief_kf(p, D["mu"], D["actions"], m, D["zs"]), base, base_te,
                base_dims)
        if "RSSM" in args.beliefs:
            model = load_memory(join(args.logdir, "memory", f"rssm_s{s}", "best.tar"), device)[0]
            add("RSSM", s, lambda D, m, model=model: belief_rssm(model, D["mu"], D["actions"], m, device, D["zs"]),
                base, base_te, base_dims)
        for variant, name in (("frozen_k8", "KVAE_frozen"), ("joint_k8", "KVAE_joint")):
            if name not in args.beliefs:
                continue
            ck = torch.load(join(args.logdir, "kvae", f"{variant}_s{s}", "best.tar"), map_location=device,
                            weights_only=False)
            dyn = KalmanDynamics(LSIZE, ASIZE, ck["state_dim"], ck["K"]).to(device).eval()
            dyn.load_state_dict(ck["dyn"])
            fn = lambda D, m, dyn=dyn: belief_kvae(dyn, D["mu"], D["actions"], m, device, D["zs"])
            if ck["joint"]:
                pre = f"kvae_{variant}_s{s}/"
                D = {k: with_sample(load_split(args.logdir, pre + k)) for k in ("train", "val")}
                add(name, s, fn, D, with_sample(load_split(args.logdir, pre + args.test_split)),
                    active_dims(args.logdir, args.dims, pre))
            else:
                add(name, s, fn, base, base_te, base_dims)
    return out


def evaluate(args) -> None:
    out = args.out
    log_run(join(out, "belief"), vars(args), 0)
    device = torch.device("cuda")
    te = load_split(args.logdir, args.test_split)
    Z, A, Y = te["mu"], te["actions"], targets(te)
    N = Z.shape[0]
    zro = z_readout(args.logdir, args.readout, args.dims)
    dims = zro.dims
    print("latent dims for readout and mean-target coverage:", dims.tolist())
    Zs = with_sample(te)["zs"]
    mems = {s: load_memory(join(args.logdir, "memory", f"lstm_mdrnn_s{s}", "best.tar"), device)[0]
            for s in args.model_seeds} if "V+M" in args.beliefs else {}
    states = state_beliefs(args, device)

    rows, per_ep = [], []

    def record(belief, rate, mseed, kseed, pred, mask, covers, cov_dims=dims):
        cover, cover_s = (None, None) if covers is None else (covers[0][..., cov_dims], covers[1])
        err2 = (pred - Y) ** 2                                   # (N, T, 2)
        drop = ~mask
        row = {"belief": belief, "p": rate, "model_seed": mseed, "mask_seed": kseed}
        for j, name in enumerate(TARGETS):
            row[f"rmse_{name}"] = float(np.sqrt(err2[..., j].mean()))
            row[f"rmse_{name}_dropped"] = float(np.sqrt(err2[..., j][drop].mean())) if drop.any() else np.nan
        row["coverage90"] = float(cover.mean()) if cover is not None else np.nan
        row["coverage90_sampled"] = float(cover_s.mean()) if cover is not None else np.nan
        rows.append(row)
        for n in range(N):
            per_ep.append({**{k: row[k] for k in ("belief", "p", "model_seed", "mask_seed")}, "episode": n,
                           "mse_d": float(err2[n, :, 0].mean()), "mse_phi": float(err2[n, :, 1].mean()),
                           "cov_sum": float(cover[n].sum()) if cover is not None else np.nan,
                           "cov_n": int(cover[n].size) if cover is not None else 0,
                           "covs_sum": float(cover_s[n].sum()) if cover is not None else np.nan,
                           "covs_n": int(cover_s[n].size) if cover is not None else 0})

    for rate in args.drop_rates:
        for kseed in args.mask_seeds:
            mask = drop_mask(Z.shape[:2], rate, 1000 + kseed, args.burst_len)
            if "V_hold" in args.beliefs:
                record("V_hold", rate, -1, kseed, zro(belief_hold(Z, mask)), mask, None)
            for s, model in mems.items():
                zhat, cm, cs = belief_m(model, Z, A, mask, device, Zs)
                record("V+M", rate, s, kseed, zro(zhat), mask, (cm, cs))
            for name, s, fn, ro, D, cov_dims in states:
                sf, cm, cs = fn(D, mask)
                record(name, rate, s, kseed, ro(sf), mask, (cm, cs), cov_dims)
            print(f"p={rate} burst_len={args.burst_len} mask_seed={kseed}: dropped {1 - mask.mean():.3f}")

    write_csv(rows, join(out, "belief_runs.csv"))
    write_csv(per_ep, join(out, "belief_per_episode.csv"))
    summary, diffs = summarize(per_ep, rows, N)
    write_csv(summary, join(out, "belief_summary.csv"))
    write_csv(diffs, join(out, "belief_paired_diffs.csv"))
    write_csv([{"belief": name, "model_seed": s, "alpha_d": ro.alphas[0], "alpha_phi": ro.alphas[1],
                "coverage_dims": len(cd)} for name, s, _, ro, _, cd in states] +
              [{"belief": "z_readout", "alpha_d": zro.alphas[0], "alpha_phi": zro.alphas[1],
                "coverage_dims": len(dims)}],
              join(out, "belief_config.csv"))
    plot(summary, join(out, "rmse_vs_drop.png"))


def summarize(per_ep: list[dict], rows: list[dict], N: int) -> tuple[list[dict], list[dict]]:
    """Per-episode MSE averaged over (model seed, mask seed) runs; 95% CI by bootstrap over test episodes."""
    import pandas as pd
    df = pd.DataFrame(per_ep)
    ep = df.groupby(["belief", "p", "episode"]).agg(mse_d=("mse_d", "mean"), mse_phi=("mse_phi", "mean"),
                                                   cov_sum=("cov_sum", "sum"), cov_n=("cov_n", "sum"),
                                                   covs_sum=("covs_sum", "sum"), covs_n=("covs_n", "sum")).reset_index()
    runs = pd.DataFrame(rows)
    idx = boot_idx(N)
    summary, diffs = [], []
    for (b, rate), g in ep.groupby(["belief", "p"]):
        g = g.sort_values("episode")
        r = runs[(runs.belief == b) & (runs.p == rate)]
        row = {"belief": b, "p": rate, "n_runs": len(r)}
        for name in TARGETS:
            v = g[f"mse_{name}"].to_numpy()
            row[f"rmse_{name}"] = float(np.sqrt(v.mean()))
            row[f"rmse_{name}_lo"], row[f"rmse_{name}_hi"] = ci(np.sqrt(v[idx].mean(1)))
            row[f"rmse_{name}_seed_sd"] = float(r[f"rmse_{name}"].std(ddof=1)) if len(r) > 1 else np.nan
            row[f"rmse_{name}_dropped"] = float(r[f"rmse_{name}_dropped"].mean())
        if g.cov_n.sum() > 0:
            cs, cn = g.cov_sum.to_numpy(), g.cov_n.to_numpy()
            row["coverage90"] = float(cs.sum() / cn.sum())
            row["coverage90_lo"], row["coverage90_hi"] = ci(cs[idx].sum(1) / cn[idx].sum(1))
            cs, cn = g.covs_sum.to_numpy(), g.covs_n.to_numpy()
            row["coverage90_sampled"] = float(cs.sum() / cn.sum())
            row["coverage90_sampled_lo"], row["coverage90_sampled_hi"] = ci(cs[idx].sum(1) / cn[idx].sum(1))
        summary.append(row)
    present = [b for b in BELIEFS if b in set(ep.belief)]
    for rate in sorted(ep.p.unique()):
        for b2, b1 in itertools.combinations(present, 2):
            g1 = ep[(ep.belief == b1) & (ep.p == rate)].sort_values("episode")
            g2 = ep[(ep.belief == b2) & (ep.p == rate)].sort_values("episode")
            row = {"comparison": f"{b1} - {b2}", "p": rate}
            for name in TARGETS:
                v1, v2 = g1[f"mse_{name}"].to_numpy(), g2[f"mse_{name}"].to_numpy()
                row[f"d_rmse_{name}"] = float(np.sqrt(v1.mean()) - np.sqrt(v2.mean()))
                row[f"d_rmse_{name}_lo"], row[f"d_rmse_{name}_hi"] = ci(np.sqrt(v1[idx].mean(1)) - np.sqrt(v2[idx].mean(1)))
            diffs.append(row)
    return summary, diffs


def plot(summary: list[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    styles = {"V_hold": ("#888888", "o"), "V+M": ("#1f77b4", "s"), "LGSSM_KF": ("#d62728", "^"),
              "RSSM": ("#2ca02c", "D"), "KVAE_frozen": ("#9467bd", "v"), "KVAE_joint": ("#ff7f0e", "P")}
    for ax, name, unit, scale in zip(axes, TARGETS, ("mm", "deg"), (1000.0, 180 / np.pi)):
        for b, (c, mk) in styles.items():
            rs = sorted((r for r in summary if r["belief"] == b), key=lambda r: r["p"])
            x = np.array([r["p"] for r in rs])
            y = np.array([r[f"rmse_{name}"] for r in rs]) * scale
            lo = y - np.array([r[f"rmse_{name}_lo"] for r in rs]) * scale
            hi = np.array([r[f"rmse_{name}_hi"] for r in rs]) * scale - y
            ax.errorbar(x, y, yerr=[lo, hi], color=c, marker=mk, capsize=3, label=b)
        ax.set_xlabel("frame drop rate p")
        ax.set_ylabel(f"RMSE of {name} ({unit})")
        ax.set_xticks([0, 0.25, 0.5])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Lane-pose belief under camera frame drops (test episodes, 95% CI over episodes)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("saved", path)


def write_csv(rows: list[dict], path: str) -> None:
    import pandas as pd
    makedirs(dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "recon", "killtest", "lgssm", "evaluate"])
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--state_dims", type=int, nargs="*", default=[8, 16, 32])
    ap.add_argument("--em_iters", type=int, default=50)
    ap.add_argument("--model_seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--mask_seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--drop_rates", type=float, nargs="*", default=[0.0, 0.25, 0.5])
    ap.add_argument("--readout", choices=list(READOUTS), default="ridge", help="ridge = primary (spec); mlp = secondary")
    ap.add_argument("--dims", choices=["all", "active"], default="all",
                    help="latent dims for the z readout and mean-target coverage; active = VAE active units")
    ap.add_argument("--burst_len", type=int, default=1, help="mean outage length in frames; 1 = i.i.d. drops")
    ap.add_argument("--beliefs", nargs="*", default=list(BELIEFS), choices=BELIEFS)
    ap.add_argument("--test_split", default="test", help="'test', or 'fresh/test' for the fresh episodes")
    ap.add_argument("--prefix", default="", help="encode/killtest: latents prefix, e.g. kvae_joint_k8_s0/")
    ap.add_argument("--vae_ckpt", default="", help="encode: VAE checkpoint (default <logdir>/vae/best.tar)")
    args = ap.parse_args()
    {"encode": encode, "recon": recon, "killtest": killtest, "lgssm": lgssm, "evaluate": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
