""" Variant 1: Mamba (structured SSM) backbone + MDN head.
    python -m train.train_ssm_mdrnn --logdir exp_dir
"""
from train.memory_training import common_parser, run
from models.ssm_mdrnn import SSMMDRNN

parser = common_parser("SSM + MDN training")
parser.add_argument('--gaussians', type=int, default=5)
parser.add_argument('--ssm_layers', type=int, default=2)
parser.add_argument('--d_state', type=int, default=16)
args = parser.parse_args()
run(SSMMDRNN, "ssm_mdrnn",
    dict(gaussians=args.gaussians, ssm_layers=args.ssm_layers, d_state=args.d_state),
    "ssm_mdrnn", args)
