""" Stochastic-state memory (RSSM): the hidden state is a belief, trained with a sequence ELBO.
    python -m train.train_rssm --logdir exp_dir
Same data, VAE latents, optimiser and checkpoints as the other train_*.py scripts;
saved to <logdir>/memory/rssm/.
"""
from train.memory_training import common_parser, run
from models.rssm import RSSM

parser = common_parser("RSSM (stochastic hidden state) training")
parser.add_argument('--stoch', type=int, default=32, help="size of the stochastic state s_t")
parser.add_argument('--free_nats', type=float, default=1.0)
parser.add_argument('--kl_balance', type=float, default=0.8)
args = parser.parse_args()
run(RSSM, "rssm", dict(stoch=args.stoch, free_nats=args.free_nats, kl_balance=args.kl_balance), "rssm", args)
