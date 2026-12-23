""" Baseline: LSTM + MDN re-implemented on the shared blocks (same code path as the variants).
    python -m train.train_lstm_mdrnn --logdir exp_dir
"""
from train.memory_training import common_parser, run
from models.lstm_mdrnn import LSTMMDRNN

parser = common_parser("LSTM + MDN (baseline) training")
parser.add_argument('--gaussians', type=int, default=5)
args = parser.parse_args()
run(LSTMMDRNN, "lstm_mdrnn", dict(gaussians=args.gaussians), "lstm_mdrnn", args)
