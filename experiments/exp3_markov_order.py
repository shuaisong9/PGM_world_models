""" Experiment 3: Markov order - how much history does prediction need?

Course link: conditional independence and d-separation (L11 §11.10), Markov
chains / HMMs (L15). If z_{t+1} is independent of z_{<t} given (z_t, a_t),
the latent process is first-order Markov and a longer memory cannot help,
which would explain why Mamba ties the LSTM.

Method: every model predicts z_{t+1} from a context of exactly the last k
frames (and actions), starting from a fresh state, for k = 1, 2, 4, ..., 32.
Sequences of length 64 are loaded and the last 32 positions are scored, so
every k uses the same targets. The memoryless MLP-MDN (exp3_train.sh) is the
proper k = 1 model; recurrent models at small k see shorter contexts than in
training, so read their small-k points as an upper bound.

Hypothesis: if NLL is flat for k >= 1-2, the process is effectively Markov.

    python -m experiments.exp3_markov_order --logdir exp_dir --ks 1 2 4 8 16 32
"""
from os.path import join

import torch

from utils.misc import LSIZE
from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, energy_score, mse_of_mean, write_csv, print_table,
                       new_figure, save_figure, is_mdn)
from models.ensemble_memory import EnsembleMemory

parser = base_parser("Experiment 3: Markov order",
                     default_models=["lstm_mdrnn", "ssm_mdrnn", "lstm_diffusion", "ssm_diffusion", "mlp_mdn"])
parser.add_argument('--ks', nargs='*', type=int, default=[1, 2, 4, 8, 16, 32])
args = parser.parse_args()
args.eval_batches = min(args.eval_batches, 100)
out = join(args.out, "exp3_markov_order")
device = get_device()
assert max(args.ks) <= 32

models = {n: m for n, m in load_models(args.logdir, args.models, device).items()
          if not isinstance(m, EnsembleMemory)}   # ensembles share the LSTM backbone; skip
vae = load_vae(args.logdir, device)
loader = make_loader(args.data_dir, 64, args.num_workers)
SCORE = 32   # score the last 32 positions of each 64-step sequence


@torch.no_grad()
def windowed_features(model, x, k):
    """x (64, B, in). Features for positions t = 32..63, each from exactly frames t-k+1..t."""
    S, B, D = x.shape
    wins = torch.stack([x[t - k + 1:t + 1] for t in range(S - SCORE, S)], dim=1)   # (k, SCORE, B, D)
    feats = model.backbone(wins.reshape(k, SCORE * B, D))[-1]                     # (SCORE*B, H)
    return feats


totals, nb = {}, 0
for b, action, z, z_next in batches(loader, vae, device, args.eval_batches):
    x = torch.cat([action, z], dim=-1)
    y = z_next[-SCORE:].reshape(-1, LSIZE)            # positions in the same (t, b) order
    for name, model in models.items():
        for k in args.ks:
            torch.manual_seed(args.seed * 100003 + b)
            feats = windowed_features(model, x, k)
            s = model.head.sample(feats, args.eval_samples)
            m = {"energy_score": energy_score(s, y).item(), "mse_mean": mse_of_mean(s, y).item()}
            if is_mdn(model):
                m["nll_per_dim"] = (-model.head.log_prob(feats, y).mean() / LSIZE).item()
            acc = totals.setdefault((name, k), {})
            for key, v in m.items():
                acc[key] = acc.get(key, 0.0) + v
    nb += 1

rows = [{"model": n, "k": k, **{key: v / nb for key, v in t.items()}} for (n, k), t in totals.items()]
print_table(rows, ["model", "k", "nll_per_dim", "energy_score", "mse_mean"])
write_csv(rows, join(out, "results.csv"))

fig, axes = new_figure(2)
for ax, metric in zip(axes, ["nll_per_dim", "energy_score"]):
    for name in models:
        pts = [(r["k"], r[metric]) for r in rows if r["model"] == name and metric in r]
        if pts:
            ax.plot(*zip(*sorted(pts)), "o-", label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(args.ks)
    ax.set_xticklabels(args.ks)
    ax.set_xlabel("context length k (frames)")
    ax.set_title(metric + " (lower is better)")
    ax.legend(fontsize=8)
png = save_figure(fig, join(out, "markov_order.png"))

run = init_wandb(args, "exp3_markov_order")
log_wandb(run, rows, "exp3_markov_order", [png])
finish_wandb(run)
