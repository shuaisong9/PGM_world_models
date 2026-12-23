""" Variant 4: Bayesian (deep) ensemble of K memory models.
    python -m train.train_ensemble --logdir exp_dir                          # 5 x LSTM+MDN
    python -m train.train_ensemble --logdir exp_dir --base ssm_diffusion     # 5 x Mamba+diffusion
"""
from train.memory_training import common_parser, run
from models.ensemble_memory import EnsembleMemory, BASES

parser = common_parser("Ensemble training")
parser.add_argument('--base', type=str, default='lstm_mdrnn', choices=list(BASES))
parser.add_argument('--ensemble_size', type=int, default=5)
parser.add_argument('--no_bootstrap', action='store_true', help="members see identical data")
parser.add_argument('--gaussians', type=int, default=5)
parser.add_argument('--ssm_layers', type=int, default=2)
parser.add_argument('--d_state', type=int, default=16)
parser.add_argument('--diff_width', type=int, default=256)
parser.add_argument('--diff_blocks', type=int, default=4)
parser.add_argument('--diff_T', type=int, default=100)
parser.add_argument('--diff_sample_steps', type=int, default=20)
args = parser.parse_args()

# only pass the hyperparameters the chosen base model accepts
mdn = dict(gaussians=args.gaussians)
ssm = dict(ssm_layers=args.ssm_layers, d_state=args.d_state)
diff = dict(diff_width=args.diff_width, diff_blocks=args.diff_blocks,
            diff_T=args.diff_T, diff_sample_steps=args.diff_sample_steps)
base_kwargs = {"lstm_mdrnn": mdn, "ssm_mdrnn": {**mdn, **ssm},
               "lstm_diffusion": diff, "ssm_diffusion": {**ssm, **diff}}[args.base]

run(EnsembleMemory, "ensemble",
    dict(base=args.base, ensemble_size=args.ensemble_size, bootstrap=not args.no_bootstrap, **base_kwargs),
    f"ensemble{args.ensemble_size}_{args.base}", args)
