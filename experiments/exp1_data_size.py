""" Experiment 1: data size and the value of Bayesian model averaging.

Course link: frequentist vs Bayesian (L3 §3.2), posterior predictive. As the
amount of data N grows, p(theta | D) concentrates, so the posterior predictive
(approximated by the ensemble) approaches the plug-in MLE prediction.

Hypothesis: with little data the ensemble beats a single LSTM-MDN and the
epistemic variance is large; both gaps shrink as N grows.

Needs the models trained by exp1_train.sh:
    lstm_mdrnn_frac<f>, ensemble5_lstm_mdrnn_frac<f>  for each fraction f < 1,
    plus lstm_mdrnn and ensemble5_lstm_mdrnn (full data).

    python -m experiments.exp1_data_size --logdir exp_dir --fractions 0.01 0.03 0.1 0.3 1.0
"""
from os.path import join

from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, evaluate, write_csv, print_table,
                       new_figure, save_figure)

parser = base_parser("Experiment 1: data size")
parser.add_argument('--fractions', nargs='*', type=float, default=[0.01, 0.03, 0.1, 0.3, 1.0])
parser.add_argument('--single', type=str, default='lstm_mdrnn')
parser.add_argument('--ensemble', type=str, default='ensemble5_lstm_mdrnn')
args = parser.parse_args()
out = join(args.out, "exp1_data_size")
device = get_device()


def tag(frac):
    return "" if frac >= 1.0 else f"_frac{frac:g}"


names = {}
for frac in args.fractions:
    names[f"{args.single}{tag(frac)}"] = ("single", frac)
    names[f"{args.ensemble}{tag(frac)}"] = ("ensemble", frac)

models = load_models(args.logdir, list(names), device)
vae = load_vae(args.logdir, device)
loader = make_loader(args.data_dir, 32, args.num_workers)
results = evaluate(models, batches(loader, vae, device, args.eval_batches), args.eval_samples, args.seed)

rows = []
for name, r in results.items():
    kind, frac = names[name]
    rows.append({"model": name, "type": kind, "fraction": frac, **r})
rows.sort(key=lambda r: (r["type"], r["fraction"]))
print_table(rows, ["model", "fraction", "nll_per_dim", "energy_score", "mse_mean", "epistemic_var"])
write_csv(rows, join(out, "results.csv"))

# ---- plots: metric vs fraction, single vs ensemble ---------------------------
fig, axes = new_figure(3)
for ax, metric in zip(axes, ["nll_per_dim", "energy_score", "epistemic_var"]):
    for kind, style in (("single", "o-"), ("ensemble", "s--")):
        pts = sorted((r["fraction"], r[metric]) for r in rows if r["type"] == kind and metric in r)
        if pts:
            ax.plot(*zip(*pts), style, label=kind)
    ax.set_xscale("log")
    ax.set_xlabel("fraction of training data")
    ax.set_title(metric + (" (lower is better)" if metric != "epistemic_var" else ""))
    ax.legend()
png = save_figure(fig, join(out, "data_size.png"))

run = init_wandb(args, "exp1_data_size")
log_wandb(run, rows, "exp1_data_size", [png])
finish_wandb(run)
