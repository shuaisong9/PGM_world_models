"""Write git SHA, resolved config and seed of a run to <dir>/run.json."""
import json
import random
import socket
import subprocess
import sys
import time
from os import makedirs
from os.path import dirname, abspath, join

import numpy as np
import torch

REPO = dirname(dirname(abspath(__file__)))


def git_sha() -> str:
    sha = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_run(out_dir: str, config: dict, seed: int) -> dict:
    makedirs(out_dir, exist_ok=True)
    rec = {"git_sha": git_sha(), "seed": seed, "config": config, "argv": sys.argv,
           "host": socket.gethostname(), "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "torch": torch.__version__}
    with open(join(out_dir, "run.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    return rec
