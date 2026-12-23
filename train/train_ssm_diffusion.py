""" Variant 3: Mamba (structured SSM) backbone + diffusion head.
    python -m train.train_ssm_diffusion --logdir exp_dir
"""
from train.memory_training import common_parser, run
from models.ssm_diffusion import SSMDiffusion

parser = common_parser("SSM + diffusion training")
parser.add_argument('--ssm_layers', type=int, default=2)
parser.add_argument('--d_state', type=int, default=16)
parser.add_argument('--diff_width', type=int, default=256)
parser.add_argument('--diff_blocks', type=int, default=4)
parser.add_argument('--diff_T', type=int, default=100)
parser.add_argument('--diff_sample_steps', type=int, default=20)
args = parser.parse_args()
run(SSMDiffusion, "ssm_diffusion",
    dict(ssm_layers=args.ssm_layers, d_state=args.d_state, diff_width=args.diff_width,
         diff_blocks=args.diff_blocks, diff_T=args.diff_T, diff_sample_steps=args.diff_sample_steps),
    "ssm_diffusion", args)
