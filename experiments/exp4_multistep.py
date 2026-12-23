""" Experiment 4: multi-step (open-loop) prediction and compounding error.

Course link: ancestral sampling in a directed chain (L19 §19.2). A dream is an
ancestral sample z_{C}, z_{C+1}, ... from p(z_{t+1} | z_{<=t}, a_{<=t}), each
step conditioned on the model's own previous samples, so errors compound.
One-step metrics hide this; the controller trained in a dream depends on it.

Method: warm up on C real frames, then roll out H steps with the real actions,
feeding back sampled latents. n rollouts per sequence give a predictive
distribution at each horizon h, scored by energy score and MSE of the mean.
Ensembles use one fixed member per rollout (trajectory sampling, as in PETS).
"copy_last" (repeat the last real frame) is the trivial baseline.

Hypothesis: the variants that tie at h = 1 separate at longer horizons.

    python -m experiments.exp4_multistep --logdir exp_dir --context 10 --horizon 30
"""
from os.path import join

import torch

from utils.misc import LSIZE
from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, energy_score, mse_of_mean, write_csv, new_figure, save_figure)
from models.ensemble_memory import EnsembleMemory

parser = base_parser("Experiment 4: multi-step prediction",
                     default_models=["lstm_mdrnn", "ssm_mdrnn", "lstm_diffusion", "ssm_diffusion",
                                     "ensemble5_lstm_mdrnn"])
parser.add_argument('--context', type=int, default=10)
parser.add_argument('--horizon', type=int, default=30)
parser.add_argument('--temperature', type=float, default=1.0)
parser.set_defaults(eval_batches=50)
args = parser.parse_args()
out = join(args.out, "exp4_multistep")
device = get_device()
C, H, n = args.context, args.horizon, args.eval_samples

models = load_models(args.logdir, args.models, device)
vae = load_vae(args.logdir, device)
loader = make_loader(args.data_dir, C + H, args.num_workers)


@torch.no_grad()
def rollout(model, action, z, B):
    """action, z: (C+H, B*n, .) with the batch repeated n times. Returns (H, B*n, L) samples."""
    st = model.initial_state(action.size(1), device)
    for t in range(C):                                   # warm-up on real frames
        st = model.step(action[t], z[t], st)
    preds = []
    if isinstance(model, EnsembleMemory):
        K = len(model.members)
        member = (torch.arange(action.size(1), device=device) // B) % K   # fixed member per rollout
    for h in range(H):
        if isinstance(model, EnsembleMemory):
            zs = torch.stack([m.sample_next(s, args.temperature) for m, s in zip(model.members, st[1])])
            zhat = zs[member, torch.arange(zs.size(1), device=device)]
        else:
            zhat = model.sample_next(st, args.temperature)
        preds.append(zhat)
        st = model.step(action[C + h], zhat, st)         # feed back the model's own sample
    return torch.stack(preds)


totals, nb = {}, 0
for b, action, z, z_next in batches(loader, vae, device, args.eval_batches):
    B = action.size(1)
    targets = z_next[C - 1:C - 1 + H]                    # frames C .. C+H-1, (H, B, L)
    a_rep, z_rep = action.repeat(1, n, 1), z.repeat(1, n, 1)
    scores = {}
    for name, model in models.items():
        torch.manual_seed(args.seed * 100003 + b)
        preds = rollout(model, a_rep, z_rep, B).view(H, n, B, LSIZE)
        scores[name] = preds
    scores["copy_last"] = z[C - 1].unsqueeze(0).expand(H, B, LSIZE).unsqueeze(1).repeat(1, 2, 1, 1)
    for name, preds in scores.items():
        for h in range(H):
            s, y = preds[h], targets[h]
            es = (s[0] - y).norm(dim=-1).mean().item() if name == "copy_last" else energy_score(s, y).item()
            acc = totals.setdefault((name, h + 1), {"energy_score": 0.0, "mse_mean": 0.0})
            acc["energy_score"] += es
            acc["mse_mean"] += ((s[0] - y).pow(2).mean() if name == "copy_last" else mse_of_mean(s, y)).item()
    nb += 1

rows = [{"model": nm, "horizon": h, **{k: v / nb for k, v in t.items()}} for (nm, h), t in totals.items()]
write_csv(rows, join(out, "results.csv"))
for h in sorted({1, 5, 10, 20, H} & set(range(1, H + 1))):
    print(f"h={h:2d}  " + "  ".join(f"{r['model']}={r['energy_score']:.3f}" for r in rows if r["horizon"] == h))

fig, axes = new_figure(2)
for ax, metric in zip(axes, ["energy_score", "mse_mean"]):
    for name in list(models) + ["copy_last"]:
        pts = sorted((r["horizon"], r[metric]) for r in rows if r["model"] == name)
        ax.plot(*zip(*pts), ":" if name == "copy_last" else "-", label=name)
    ax.set_xlabel("imagined steps h")
    ax.set_title(metric + " vs horizon (lower is better)")
    ax.legend(fontsize=8)
png = save_figure(fig, join(out, "multistep.png"))

run = init_wandb(args, "exp4_multistep")
log_wandb(run, rows, "exp4_multistep", [png])
finish_wandb(run)
