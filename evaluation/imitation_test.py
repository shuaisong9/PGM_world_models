""" Imitation test: does a good LINEAR controller exist on each memory?

1. The original World Models controller (839 on the test tracks) drives; a little action noise is added so the data
   also contains slightly-off states and how the expert recovers from them. At every step every memory sees the same
   frame and the same executed action, and we record its controller input x_t = [z_t; h_t] and the expert's action.
2. For each memory, fit a ridge regression x_t -> expert action (on standardised inputs, folded back into plain weights).
3. Save it as an ordinary controller, ctrl_<memory>_imit/best.tar, so eval_controllers.py tests it unchanged.

If the imitating controller of a memory drives far above that memory's CMA-ES controller, a good linear controller
existed on its representation and the search did not find it. The original's own row is a sanity check (it should
recover close to 839, since its expert is exactly a linear map of its input).

    python -m evaluation.imitation_test --episodes 30
    python -m evaluation.eval_controllers --memory rssm_long --ctrl_name rssm_long_imit      (and the others, see the end of the log)
"""
import argparse
import os
from os.path import join

import numpy as np
import torch

from models import Controller
from utils.misc import transform, LSIZE, RSIZE, ASIZE
from utils.misc_memory import MemoryRolloutGenerator

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=30)
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--noise", type=float, default=0.1, help="std of the Gaussian noise added to the expert's actions")
p.add_argument("--ridge", type=float, default=1e-3, help="ridge penalty per sample, on standardised inputs")
p.add_argument("--seed0", type=int, default=400000, help="track seeds (not the controller test seeds 100000-100099)")
args = p.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)

MEMS = [("original", "exp_dir"), ("rssm_long", "exp_dir"), ("pixel_init", "exp_dir"),
        ("kvae_joint_k8_long", "exp_dir_kvae_joint_k8_long")]
gens = {}
for mem, logdir in MEMS:
    try:
        gens[mem] = (logdir, MemoryRolloutGenerator(logdir, device, args.steps, mem))
    except Exception as e:
        print(f"skipping {mem}: {e}")
expert = gens["original"][1]
env = expert.env

X = {m: [] for m in gens}
Y = []
with torch.no_grad():
    for k in range(args.episodes):
        obs, _ = env.reset(seed=args.seed0 + k)
        hid = {m: g.mdrnn.initial_state(1, device) for m, (_, g) in gens.items()}
        n = 0
        for t in range(args.steps):
            x = transform(obs).unsqueeze(0).to(device)
            feats = {}
            for m, (_, g) in gens.items():
                _, mu, _ = g.vae(x)
                feats[m] = mu
                X[m].append(torch.cat([mu, hid[m][0]], 1).squeeze(0).double().cpu().numpy())
            a_exp = expert.controller(feats["original"], hid["original"][0])
            Y.append(a_exp.squeeze(0).double().cpu().numpy())
            a = a_exp + args.noise * torch.randn_like(a_exp)
            a = torch.stack([a[:, 0].clamp(-1, 1), a[:, 1].clamp(0, 1), a[:, 2].clamp(0, 1)], 1)
            for m, (_, g) in gens.items():
                nh = g.mdrnn.step(a, feats[m], hid[m])
                ok = all(torch.isfinite(v).all() for v in nh if torch.is_tensor(v) and v.is_floating_point())
                hid[m] = nh if ok else g.mdrnn.initial_state(1, device)
            obs, r, term, trunc, _ = env.step(a.squeeze(0).cpu().numpy())
            n += 1
            if term or trunc:
                break
        print(f"episode {k + 1}/{args.episodes}: {n} steps", flush=True)

Y = np.array(Y)
for m, (logdir, g) in gens.items():
    A = np.array(X[m])
    ok = np.isfinite(A).all(1)
    A, Ym = A[ok], Y[ok]
    mu, sd = A.mean(0), A.std(0) + 1e-6
    S = (A - mu) / sd
    ym = Ym.mean(0)
    Wn = np.linalg.solve(S.T @ S + args.ridge * len(S) * np.eye(S.shape[1]), S.T @ (Ym - ym))   # (D, 3)
    W = (Wn / sd[:, None]).T                                                                    # plain weights (3, D)
    b = ym - W @ mu
    pred = A @ W.T + b
    r2 = 1 - ((Ym - pred) ** 2).sum(0) / ((Ym - Ym.mean(0)) ** 2).sum(0)
    ctrl = Controller(LSIZE, RSIZE, ASIZE)
    ctrl.fc.weight.data = torch.tensor(W, dtype=torch.float32)
    ctrl.fc.bias.data = torch.tensor(b, dtype=torch.float32)
    out = join(logdir, f"ctrl_{m}_imit")
    os.makedirs(out, exist_ok=True)
    torch.save({"epoch": 0, "reward": float("nan"), "trained_in": "imitation of the original controller",
                "fit_r2": r2.tolist(), "state_dict": ctrl.state_dict()}, join(out, "best.tar"))
    print(f"{m:<20} fit R^2 (steer, gas, brake) = {np.round(r2, 3)}   -> {out}/best.tar")

print("\ntest them on the 100 tracks:")
for m, (logdir, _) in gens.items():
    print(f"  python -m evaluation.eval_controllers --logdir {logdir} --memory {m} --ctrl_name {m}_imit")
