""" Turn the CMA-ES state of a real-game controller run into a testable "last" controller.

ctrl_<memory>/cma_state.pkl holds the full CMA-ES state of the latest saved generation; its mean es.mean is the
controller the search is currently centred on. This writes it to ctrl_<memory>_last/best.tar, so the usual test runs:

    python -m analysis.extract_last_ctrl --memory pixel_init
    python -m evaluation.eval_controllers --memory pixel_init --ctrl_name pixel_init_last
"""
import argparse
import os
import pickle
from os.path import join

import torch

from models import Controller
from utils.misc import load_parameters, LSIZE, RSIZE, ASIZE

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", required=True)
args = p.parse_args()

with open(join(args.logdir, f"ctrl_{args.memory}", "cma_state.pkl"), "rb") as fh:
    st = pickle.load(fh)
es = st["es"]
ctrl = Controller(LSIZE, RSIZE, ASIZE)
load_parameters(es.mean, ctrl)
best = torch.load(join(args.logdir, f"ctrl_{args.memory}", "best.tar"), map_location="cpu", weights_only=False)

out = join(args.logdir, f"ctrl_{args.memory}_last")
os.makedirs(out, exist_ok=True)
torch.save({"epoch": st["generation"], "reward": float("nan"), "trained_in": "real", "memory": args.memory,
            "sigma": float(es.sigma), "state_dict": ctrl.state_dict()}, join(out, "best.tar"))
print(f"{args.memory}: last = CMA-ES mean at generation {st['generation']} (sigma {es.sigma:.2e}); "
      f"best.tar is from generation {best['epoch']} with training evaluation {best['reward']:.1f}")
print(f"saved {out}/best.tar   test it with:  python -m evaluation.eval_controllers --memory {args.memory} --ctrl_name {args.memory}_last")
