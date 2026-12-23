""" Experiment 7, step 1: collect out-of-distribution rollouts with a trained controller.

The training data come from a random ("brown") policy. A trained controller
drives differently (faster, on the track, through corners), so its rollouts
are a covariate shift for the memory models. Rollouts are saved in the same
format and convention as data/carracing.py (observations[i] is the frame
after actions[i]), so RolloutSequenceDataset reads them unchanged.

    xvfb-run -a -s "-screen 0 1400x900x24" python -m experiments.exp7_collect_ood --logdir exp_dir \
        --memory original --rollouts 20 --out_dir datasets/carracing_ood
"""
import argparse
from os import makedirs
from os.path import join, exists

import numpy as np
import torch
from PIL import Image

from utils.misc import transform
from utils.misc_memory import MemoryRolloutGenerator

parser = argparse.ArgumentParser("Experiment 7: collect OOD rollouts")
parser.add_argument('--logdir', type=str, default='exp_dir')
parser.add_argument('--memory', type=str, default='original',
                    help="memory model whose controller drives (uses exp_dir/ctrl_<memory>/best.tar)")
parser.add_argument('--rollouts', type=int, default=20)
parser.add_argument('--time_limit', type=int, default=1000)
parser.add_argument('--out_dir', type=str, default='datasets/carracing_ood')
parser.add_argument('--seed', type=int, default=123)
args = parser.parse_args()

assert exists(join(args.logdir, 'ctrl_' + args.memory, 'best.tar')), \
    f"no trained controller in {args.logdir}/ctrl_{args.memory}/"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
out = join(args.out_dir, 'thread_0')
makedirs(out, exist_ok=True)
gen = MemoryRolloutGenerator(args.logdir, device, args.time_limit, args.memory)


def to_frame(obs):
    obs = np.asarray(obs)
    if obs.shape[:2] != (64, 64):
        obs = np.asarray(Image.fromarray(obs).resize((64, 64)))
    return obs.astype(np.uint8)


with torch.no_grad():
    for i in range(args.rollouts):
        try:
            obs = gen.env.reset(seed=args.seed + i)     # gymnasium
        except TypeError:
            obs = gen.env.reset()                       # old gym
        obs = obs[0] if isinstance(obs, tuple) else obs
        hidden = gen.mdrnn.initial_state(1, device)
        frames, actions, rewards, terminals = [], [], [], []
        total = 0.0
        for t in range(args.time_limit + 1):
            x = transform(obs).unsqueeze(0).to(device)
            action, hidden = gen.get_action_and_transition(x, hidden)
            out_ = gen.env.step(action)
            if len(out_) == 5:
                obs, reward, terminated, truncated, _ = out_
                done = terminated or truncated
            else:
                obs, reward, done, _ = out_
            frames.append(to_frame(obs))       # frame after action t (same as data/carracing.py)
            actions.append(np.asarray(action, dtype=np.float32))
            rewards.append(reward)
            terminals.append(done)
            total += reward
            if done:
                break
        np.savez(join(out, f'rollout_{i}'), observations=np.array(frames), rewards=np.array(rewards),
                 actions=np.array(actions), terminals=np.array(terminals))
        print(f"rollout {i}: {len(frames)} steps, return {total:.1f}")
