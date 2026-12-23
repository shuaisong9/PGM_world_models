"""Convert Duckiematrix rollouts (pgm-sim-v1) to the repo's rollout format.

Source convention (duckietown/collect.py): obs[t], d[t], phi[t] are recorded, then a[t] is executed,
giving rewards[t], terminals[t] and obs[t+1].
Repo convention (data/carracing.py, data/loaders.py): observations[t] is the result of
actions[t]; the loader pairs (observations[t], actions[t+1]) -> observations[t+1].
So the converted episode of length T-1 is
    observations[k] = obs[k+1], d[k] = d[k+1], phi[k] = phi[k+1]   (pose seen in that frame)
    actions[k] = a[k], rewards[k] = rewards[k], terminals[k] = terminals[k].

    python -m duckietown.convert --src ~/duckietown/data/pgm-sim-v1 --dst ~/duckietown/data/pgm-sim-v1-64
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from os.path import join, basename

import numpy as np
from PIL import Image

from data.split import make_split
from utils.misc import SIZE

SUBDIR = "rollouts"


def resize(frames: np.ndarray, size: int = SIZE) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(f).resize((size, size), Image.Resampling.BOX)) for f in frames])


def convert_episode(src: dict) -> dict:
    return {
        "observations": resize(src["observations"][1:]),
        "actions": src["actions"][:-1].astype(np.float32),
        "rewards": src["rewards"][:-1].astype(np.float32),
        "terminals": src["terminals"][:-1].astype(bool),
        "d": src["d"][1:].astype(np.float32),
        "phi": src["phi"][1:].astype(np.float32),
        "sigma": np.float32(src["sigma"]),
    }


def _job(paths: tuple[str, str]) -> float:
    src_path, dst_path = paths
    with np.load(src_path) as z:
        out = convert_episode({k: z[k] for k in z.files})
    np.savez(dst_path, **out)
    return float(out["sigma"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--all_test", action="store_true", help="put every episode in test (held-out fresh episodes)")
    args = ap.parse_args()
    os.makedirs(join(args.dst, SUBDIR), exist_ok=True)
    srcs = sorted(f for f in os.listdir(args.src) if f.startswith("rollout_") and f.endswith(".npz"))
    names = [f"{SUBDIR}/rollout_{int(f[8:-4]):04d}.npz" for f in srcs]
    jobs = [(join(args.src, s), join(args.dst, n)) for s, n in zip(srcs, names)]
    with ProcessPoolExecutor(args.workers) as ex:
        sigmas = list(ex.map(_job, jobs))
    split = {"train": [], "val": [], "test": names} if args.all_test else make_split(names, sigmas, seed=args.split_seed)
    split["meta"] = {"split_seed": args.split_seed, "src": os.path.abspath(args.src),
                     "sigma": {n: s for n, s in zip(names, sigmas)}}
    with open(join(args.dst, "split.json"), "w") as fh:
        json.dump(split, fh, indent=1)
    print({k: len(split[k]) for k in ("train", "val", "test")})


if __name__ == "__main__":
    main()
