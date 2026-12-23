"""Collect Duckiematrix lane-following rollouts for pgm-world-models.

Teacher: PD on ground-truth lane pose (d, phi) from the env's own lane calculator.
Signs and gain scale are not known, so the script first calibrates: it tries every
(sign_d, sign_phi, gain) without noise and keeps the one that drives longest.
Executed action = teacher + N(0, sigma^2), sigma drawn per episode (DART-style).

Inputs: engine + renderer in gym mode (dts matrix run --standalone --gym -t 0.1).
Outputs: <out>/rollout_<i>.npz with observations (T,120,160,3) uint8 RGB (4x block mean
of 480x640), actions (T,2) executed, teacher_actions (T,2), rewards, terminals,
d, phi, x, y, yaw, session, wall_time; <out>/meta.json with calibration and settings.
Commands (run with -I, so this repo's duckietown/ folder does not shadow the Duckietown SDK):
    python -I duckietown/collect.py --out ~/duckietown/data/pgm-sim-v1 --frames 120000              # 240 episodes
    python -I duckietown/collect.py --out ~/duckietown/data/pgm-sim-fresh --frames 12000 --seed 1   # 24 fresh test episodes
"""

import argparse
import itertools
import json
import os
import time

import numpy as np
from duckietown.sdk.utils.lane_position import NotInLane

from gym_duckiematrix.db21j_env import DuckiematrixDB21JEnv
from gym_duckiematrix.utils import quaternion_to_euler_angles

BASE = 0.35
K_D, K_PHI = 2.0, 0.8
SIGMAS = (0.0, 0.1, 0.2, 0.3)
MAX_STEPS = 500


def lane_state(env: DuckiematrixDB21JEnv) -> tuple[float, float, float, float, float]:
    pose = env._pose
    x, y, z = pose["position"].values()
    yaw = -quaternion_to_euler_angles(tuple(pose["rotation"].values()))[-1]
    lp = env._lane_position_calculator.get_lane_pos2(np.array((x, z, y)), yaw)
    return lp.dist, lp.angle_rad, x, y, yaw


def teacher(d: float, phi: float, sd: int, sp: int, gain: float) -> np.ndarray:
    turn = gain * (sd * K_D * d + sp * K_PHI * phi)
    return np.clip(np.array([BASE - turn, BASE + turn]), -1, 1)


def downsample(obs: np.ndarray) -> np.ndarray:
    h, w, c = obs.shape
    return obs.reshape(h // 4, 4, w // 4, 4, c).mean((1, 3)).astype(np.uint8)


def episode(env, sd, sp, gain, sigma, rng, max_steps, record):
    obs, _ = env.reset()
    rows = {k: [] for k in ("observations", "actions", "teacher_actions", "rewards",
                            "terminals", "d", "phi", "x", "y", "yaw", "session", "wall_time")}
    for _ in range(max_steps):
        try:
            d, phi, x, y, yaw = lane_state(env)
        except (NotInLane, TypeError, KeyError):
            break
        a_t = teacher(d, phi, sd, sp, gain)
        a = np.clip(a_t + rng.normal(0, sigma, 2), -1, 1)
        if record:
            rows["observations"].append(downsample(obs))
            for k, v in (("d", d), ("phi", phi), ("x", x), ("y", y), ("yaw", yaw)):
                rows[k].append(v)
            rows["teacher_actions"].append(a_t)
            rows["actions"].append(a)
            rows["session"].append(env._session_id)
            rows["wall_time"].append(time.time())
        obs, r, term, trunc, _ = env.step(a)
        if record:
            rows["rewards"].append(r)
            rows["terminals"].append(term)
        if term or trunc:
            break
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=120000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = DuckiematrixDB21JEnv(timeout=30.0)
    try:
        calib = []
        for sd, sp, gain in itertools.product((1, -1), (1, -1), (0.5, 1.0, 2.0)):
            rows = episode(env, sd, sp, gain, 0.0, rng, 300, record=True)
            n = len(rows["rewards"])
            calib.append({"sd": sd, "sp": sp, "gain": gain, "steps": n,
                          "mean_abs_d": float(np.mean(np.abs(rows["d"]))) if n else None})
            print("calib", calib[-1], flush=True)
        best = max(calib, key=lambda c: (c["steps"], -(c["mean_abs_d"] or 9)))
        meta = {"calibration": calib, "chosen": best, "base": BASE, "k_d": K_D,
                "k_phi": K_PHI, "sigmas": SIGMAS, "seed": args.seed, "delta_t": 0.1,
                "obs": "RGB 120x160, 4x block mean of 480x640"}
        with open(os.path.join(out, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        print("chosen", best, flush=True)
        total, i = 0, 0
        while total < args.frames:
            sigma = float(rng.choice(SIGMAS))
            rows = episode(env, best["sd"], best["sp"], best["gain"], sigma, rng,
                           MAX_STEPS, record=True)
            n = len(rows["rewards"])
            if n:
                arrays = {k: np.asarray(v) for k, v in rows.items()}
                np.savez(os.path.join(out, f"rollout_{i}.npz"), sigma=sigma, **arrays)
                total += n
                i += 1
            print(f"episode {i} sigma={sigma} steps={n} total={total}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
