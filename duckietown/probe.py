"""Diagnostic for the kill test: is lane pose recoverable from 64x64 frames at all, and is it in z non-linearly?

    cnn  supervised CNN (VAE encoder architecture, 2 outputs) on pixels -> (d, phi)
    mlp  MLP on the encoder mean z -> (d, phi)
Hyperparameters fixed in advance; epoch selected on val mean R^2; test evaluated once.

    python -m duckietown.probe --logdir ../pgm-runs/v1 --data_dir DATA --out OUT --seed 0
"""
import argparse
from os.path import join

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

from data.split import split_files
from duckietown.belief import load_split, targets, flat, write_csv, boot_idx, ci
from models.vae import Encoder
from utils.runlog import log_run, seed_everything

EPOCHS, BATCH, LR = 30, 256, 1e-3


def load_frames(data_dir: str, split: str, device) -> torch.Tensor:
    xs = []
    for f in split_files(data_dir, split):
        with np.load(f) as z:
            xs.append(z["observations"])
    return torch.from_numpy(np.concatenate(xs)).to(device).permute(0, 3, 1, 2).contiguous()   # uint8


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder(3, 2)

    def forward(self, x):
        return self.enc(x.float() / 255)[0]


class MLP(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, x):
        return self.net(x)


def fit(model, X: dict, Y: dict, device, seed: int) -> tuple[nn.Module, list[dict]]:
    mu, sd = Y["train"].mean(0), Y["train"].std(0)
    norm = {k: torch.from_numpy((v - mu) / sd).float().to(device) for k, v in Y.items()}
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator(device=device).manual_seed(seed)
    best, best_state, curve = -np.inf, None, []

    def predict(x):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)]).cpu().numpy() * sd + mu

    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X["train"]), device=device, generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            loss = ((model(X["train"][b]) - norm["train"][b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        pv = predict(X["val"])
        r2v = [r2_score(Y["val"][:, j], pv[:, j]) for j in range(2)]
        curve.append({"epoch": ep, "val_r2_d": r2v[0], "val_r2_phi": r2v[1]})
        if np.mean(r2v) > best:
            best, best_state = np.mean(r2v), {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.predict = predict
    return model, curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = join(args.out, "probe")
    log_run(out, {**vars(args), "epochs": EPOCHS, "batch": BATCH, "lr": LR}, args.seed)
    device = torch.device("cuda")
    D = {s: load_split(args.logdir, s) for s in ("train", "val", "test")}
    Y = {s: flat(targets(D[s])) for s in D}
    n_ep, T = D["test"]["mu"].shape[:2]
    rows = []
    for name in ("mlp_on_z", "cnn_on_pixels"):
        seed_everything(args.seed)
        if name == "cnn_on_pixels":
            X = {s: load_frames(args.data_dir, s, device) for s in D}
            model = CNN().to(device)
        else:
            X = {s: torch.from_numpy(flat(D[s]["mu"])).float().to(device) for s in D}
            model = MLP(X["train"].shape[1]).to(device)
        model, curve = fit(model, X, Y, device, args.seed)
        write_csv(curve, join(out, f"{name}_val_curve_seed{args.seed}.csv"))
        P = model.predict(X["test"]).reshape(n_ep, T, 2)
        Yt = Y["test"].reshape(n_ep, T, 2)
        idx = boot_idx(n_ep)
        for j, t in enumerate(("d", "phi")):
            y, p = Yt[..., j], P[..., j]
            r2b = [r2_score(y[i].ravel(), p[i].ravel()) for i in idx]
            rows.append({"probe": name, "seed": args.seed, "target": t, "r2": r2_score(y.ravel(), p.ravel()),
                         "r2_lo": ci(r2b)[0], "r2_hi": ci(r2b)[1],
                         "rmse": float(np.sqrt(((y - p) ** 2).mean())),
                         "best_epoch": int(np.argmax([c["val_r2_d"] + c["val_r2_phi"] for c in curve]))})
        del X
        print(rows[-2:])
    write_csv(rows, join(out, f"probe_seed{args.seed}.csv"))


if __name__ == "__main__":
    main()
