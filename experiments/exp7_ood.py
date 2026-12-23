""" Experiment 7, step 2: evaluate the memory models in- and out-of-distribution.

Course link: the Bayesian posterior predictive (L3 §3.2) under covariate
shift. In-distribution the posterior is concentrated and the ensemble ties a
single model (see eval_memory.py). On states the random data-collection policy
rarely visited, the members should disagree more (higher epistemic_var) and
model averaging should degrade less than a single model.

Needs datasets/carracing_ood from exp7_collect_ood.py.

    python -m experiments.exp7_ood --logdir exp_dir --ood_dir datasets/carracing_ood
"""
from os.path import join

from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, evaluate, write_csv, print_table,
                       new_figure, save_figure)

parser = base_parser("Experiment 7: out-of-distribution evaluation",
                     default_models=["original", "lstm_mdrnn", "ssm_mdrnn", "lstm_diffusion",
                                     "ssm_diffusion", "ensemble5_lstm_mdrnn"])
parser.add_argument('--ood_dir', type=str, default='datasets/carracing_ood')
parser.add_argument('--ood_buffer', type=int, default=30, help="OOD rollout files loaded")
parser.set_defaults(eval_batches=100)
args = parser.parse_args()
out = join(args.out, "exp7_ood")
device = get_device()

models = load_models(args.logdir, args.models, device)
vae = load_vae(args.logdir, device)
datasets = {"in_distribution": make_loader(args.data_dir, 32, args.num_workers),
            # fewer than 600 files -> the loader's test split is all of them
            "ood_controller": make_loader(args.ood_dir, 32, args.num_workers, buffer_size=args.ood_buffer)}

rows = []
for dname, loader in datasets.items():
    res = evaluate(models, batches(loader, vae, device, args.eval_batches), args.eval_samples, args.seed)
    rows += [{"dataset": dname, "model": n, **r} for n, r in res.items()]
print_table(rows, ["dataset", "model", "nll_per_dim", "energy_score", "mse_mean", "epistemic_var"])
write_csv(rows, join(out, "results.csv"))

# ---- grouped bars: in-distribution vs OOD per model ------------------------
import numpy as np
metrics = [m for m in ["nll_per_dim", "energy_score", "epistemic_var"] if any(m in r for r in rows)]
fig, axes = new_figure(len(metrics))
names = list(models)
x = np.arange(len(names))
for ax, metric in zip(axes, metrics):
    for j, dname in enumerate(datasets):
        vals = [next((r.get(metric, np.nan) for r in rows if r["model"] == n and r["dataset"] == dname), np.nan)
                for n in names]
        ax.bar(x + (j - 0.5) * 0.4, vals, width=0.4, label=dname)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_title(metric)
    ax.legend(fontsize=7)
png = save_figure(fig, join(out, "ood.png"))

run = init_wandb(args, "exp7_ood")
log_wandb(run, rows, "exp7_ood", [png])
finish_wandb(run)
