""" Variant 2: LSTM backbone + diffusion head.
    python -m train.train_lstm_diffusion --logdir exp_dir
"""
from train.memory_training import common_parser, run
from models.lstm_diffusion import LSTMDiffusion

parser = common_parser("LSTM + diffusion training")
parser.add_argument('--diff_width', type=int, default=256)
parser.add_argument('--diff_blocks', type=int, default=4)
parser.add_argument('--diff_T', type=int, default=100)
parser.add_argument('--diff_sample_steps', type=int, default=20)
args = parser.parse_args()
run(LSTMDiffusion, "lstm_diffusion",
    dict(diff_width=args.diff_width, diff_blocks=args.diff_blocks,
         diff_T=args.diff_T, diff_sample_steps=args.diff_sample_steps),
    "lstm_diffusion", args)
