"""Seeded train/val/test split by episode (replaces the listdir-order files[-600:] split).

The split is written once by the conversion script to <root>/split.json and read by every
loader, so all models see exactly the same episodes.
"""
import argparse
import glob
import json
from os.path import join, relpath

import numpy as np

SPLITS = ("train", "val", "test")


def make_split(names: list[str], strata: list[float], seed: int = 0,
               fracs: tuple[float, float, float] = (0.8, 0.1, 0.1)) -> dict[str, list[str]]:
    """Split sorted episode names, stratified by `strata` (e.g. noise sigma), with a seeded permutation."""
    rng = np.random.RandomState(seed)
    out: dict[str, list[str]] = {k: [] for k in SPLITS}
    order = sorted(range(len(names)), key=lambda i: names[i])
    for s in sorted(set(strata)):
        group = [names[i] for i in order if strata[i] == s]
        group = [group[i] for i in rng.permutation(len(group))]
        n_val = int(round(fracs[1] * len(group)))
        n_test = int(round(fracs[2] * len(group)))
        out["test"] += group[:n_test]
        out["val"] += group[n_test:n_test + n_val]
        out["train"] += group[n_test + n_val:]
    return {k: sorted(v) for k, v in out.items()}


def split_files(root: str, split: str) -> list[str]:
    """Absolute paths of the episodes in `split`, sorted."""
    assert split in SPLITS, split
    with open(join(root, "split.json")) as fh:
        return [join(root, rel) for rel in json.load(fh)[split]]


def main() -> None:
    """Write <root>/split.json for rollouts stored as <root>/**/rollout_*.npz (CarRacing thread_k/ dirs)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    names = sorted(relpath(f, args.root) for f in glob.glob(join(args.root, "**", "rollout_*.npz"), recursive=True))
    split = make_split(names, [0.0] * len(names), seed=args.seed)
    split["meta"] = {"split_seed": args.seed}
    with open(join(args.root, "split.json"), "w") as fh:
        json.dump(split, fh, indent=1)
    print({k: len(split[k]) for k in SPLITS})


if __name__ == "__main__":
    main()
