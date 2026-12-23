""" Experiment 2: number of mixture components K.

Course link: Gaussian mixtures and EM (L12-2020 §12.1.2), exponential families
(K = 1 is a single conditional Gaussian), model selection.

Hypothesis: if NLL barely improves beyond K = 1-2 and one component carries
most of the weight, p(z' | h) is close to unimodal, which would also explain
why the more expressive diffusion head does not help.

Besides NLL / energy / MSE, it reports how the mixture weights pi(h) are used:
    pi_entropy      mean entropy H(pi) in nats (0 = one component)
    eff_components  mean exp(H(pi)), the effective number of components
    max_pi          mean largest weight
    frac_dominant   fraction of predictions with max pi > 0.9

Needs lstm_mdrnn_K<k> from exp2_train.sh (K = 5 is the existing lstm_mdrnn).
    python -m experiments.exp2_mixture_components --logdir exp_dir --ks 1 2 5 10
"""
from os.path import join

import torch

from experiments.exp_utils import (base_parser, get_device, init_wandb, log_wandb, finish_wandb, load_models,
                       load_vae, make_loader, batches, evaluate, write_csv, print_table,
                       new_figure, save_figure, seq_features)

parser = base_parser("Experiment 2: mixture components")
parser.add_argument('--ks', nargs='*', type=int, default=[1, 2, 5, 10])
parser.add_argument('--base', type=str, default='lstm_mdrnn')
parser.add_argument('--default_k', type=int, default=5, help="K of the untagged base model")
args = parser.parse_args()
out = join(args.out, "exp2_mixture_components")
device = get_device()

names = {(args.base if k == args.default_k else f"{args.base}_K{k}"): k for k in args.ks}
models = load_models(args.logdir, list(names), device)
vae = load_vae(args.logdir, device)
loader = make_loader(args.data_dir, 32, args.num_workers)


@torch.no_grad()
def pi_stats(name, model, action, z, z_next):
    _, _, logpi = model.head.params(seq_features(model, action, z))
    pi = logpi.exp()
    H = -(pi * logpi).sum(-1)
    mx = pi.max(-1).values
    return {"pi_entropy": H.mean().item(), "eff_components": H.exp().mean().item(),
            "max_pi": mx.mean().item(), "frac_dominant": (mx > 0.9).float().mean().item()}


results = evaluate(models, batches(loader, vae, device, args.eval_batches), args.eval_samples,
                   args.seed, extra_fn=pi_stats)
rows = sorted(({"model": n, "K": names[n], **r} for n, r in results.items()), key=lambda r: r["K"])
print_table(rows, ["model", "K", "nll_per_dim", "energy_score", "mse_mean", "eff_components", "frac_dominant"])
write_csv(rows, join(out, "results.csv"))

fig, axes = new_figure(3)
ks = [r["K"] for r in rows]
for ax, metric, title in [(axes[0], "nll_per_dim", "NLL per dim (lower is better)"),
                          (axes[1], "eff_components", "effective components exp(H(pi))"),
                          (axes[2], "frac_dominant", "fraction with max pi > 0.9")]:
    ax.plot(ks, [r[metric] for r in rows], "o-")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.set_xlabel("K (mixture components)")
    ax.set_title(title)
axes[1].plot(ks, ks, ":", color="gray", label="all K used")
axes[1].legend()
png = save_figure(fig, join(out, "mixture_components.png"))

run = init_wandb(args, "exp2_mixture_components")
log_wandb(run, rows, "exp2_mixture_components", [png])
finish_wandb(run)
