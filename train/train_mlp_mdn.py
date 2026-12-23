""" Experiment 3 baseline: memoryless MLP + MDN (first-order Markov in z).
    python -m train.train_mlp_mdn --logdir exp_dir
"""
from train.memory_training import common_parser, run
from models.mlp_mdn import MLPMDN

parser = common_parser("MLP + MDN (memoryless) training")
parser.add_argument('--gaussians', type=int, default=5)
parser.add_argument('--mlp_layers', type=int, default=2)
args = parser.parse_args()
run(MLPMDN, "mlp_mdn", dict(gaussians=args.gaussians, mlp_layers=args.mlp_layers), "mlp_mdn", args)
