""" Step 2 of the dream experiment: train the controller INSIDE the memory model's dream.

Identical to traincontroller_memory.py in everything the comparison should keep fixed:
the same linear Controller(LSIZE, RSIZE, ASIZE), the same CMA-ES (start sigma 0.1),
the same population and episodes per candidate, the same 1000-step episodes, and the
same "evaluate the generation's best on 100 episodes every few generations".
The only change: episodes are imagined by the memory model (dream_utils.DreamEnv), with
rewards from the RewardHead trained by train_reward_head.py.

    python -m train.traincontroller_dream --logdir exp_dir --memory original
    python -m train.traincontroller_dream --logdir exp_dir --memory original --tau 1.15
    -> exp_dir/ctrl_<memory>_dream[_tau1.15]/best.tar   (same format as the real controllers)

Then test it in the REAL game, on the same 100 tracks as the other controllers:
    python -m evaluation.eval_controllers --logdir exp_dir --memory original --ctrl_name original_dream
"""
import argparse
import os
from os.path import join, exists

import cma
import numpy as np
import torch

from utils.misc import LSIZE, ASIZE, RSIZE, flatten_parameters
from models import Controller
from train.dream_utils import load_any_memory, load_vae, RewardHead, DreamEnv, unflatten_controller

p = argparse.ArgumentParser()
p.add_argument("--logdir", default="exp_dir")
p.add_argument("--memory", default="original")
p.add_argument("--tau", type=float, default=1.0, help="dream temperature (Ha & Schmidhuber used 1.15)")
p.add_argument("--pop_size", type=int, default=4)
p.add_argument("--n_samples", type=int, default=4, help="dream episodes per candidate")
p.add_argument("--max_generations", type=int, default=600, help="0 = no limit: until CMA-ES stops or --target_return")
p.add_argument("--target_return", type=float, default=950)
p.add_argument("--eval_every", type=int, default=3, help="as log_step in traincontroller.py")
p.add_argument("--eval_episodes", type=int, default=100)
p.add_argument("--time_limit", type=int, default=1000)
p.add_argument("--data_dir", default="datasets/carracing")
p.add_argument("--name", default=None, help="controller folder name (default <memory>_dream[_tau..])")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no_wandb", action="store_true")
p.add_argument("--snapshot_every", type=int, default=0,
               help="every N generations save the evaluated controller to ctrl_<name>/snapshots/gen_<g>.tar (0 = off); "
                    "last.tar (the latest evaluated controller) is always saved")
args = p.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed); np.random.seed(args.seed)
name = args.name or f"{args.memory}_dream" + (f"_tau{args.tau:g}" if args.tau != 1.0 else "")
ctrl_dir = join(args.logdir, f"ctrl_{name}")
os.makedirs(ctrl_dir, exist_ok=True)

# ---------------------------------------------------------------- model and dream
if args.memory.startswith("pixel_"):
    # pixel RSSM (Experiment 9): its own encoder, and its own reward head trained with the model;
    # the dream runs in its state space (Dreamer-style imagination: s ~ prior, no decoding)
    from models.pixel_rssm_memory import load_pixel_rssm
    M, vae, head, _ = load_pixel_rssm(args.logdir, args.memory, device)
    print("reward head: the pixel RSSM's own (see tile_auc in eval_results/exp9_rssm/metrics.csv)")
else:
    vae = load_vae(args.logdir, device)
    M = load_any_memory(args.logdir, args.memory, device)
    head = RewardHead().to(device).eval()
    rh = torch.load(join(args.logdir, "dream", args.memory, "reward_head.tar"), map_location=device, weights_only=False)
    head.load_state_dict(rh["state_dict"])
    print(f"reward head: epoch {rh['epoch']}, tile AUC {rh['tile_auc']:.3f}, reward R^2 {rh['reward_r2']:.3f}")
for q in list(M.parameters()) + list(head.parameters()):
    q.requires_grad_(False)
env = DreamEnv(M, head, vae, args.data_dir, device, tau=args.tau, seed=args.seed)
eval_starts = torch.randint(len(env.start_z), (args.eval_episodes,), generator=torch.Generator().manual_seed(123)).to(device)

controller = Controller(LSIZE, RSIZE, ASIZE)
best_file = join(ctrl_dir, "best.tar")
cur_best = None
if exists(best_file):                                           # resume, as traincontroller.py does
    st = torch.load(best_file, map_location="cpu", weights_only=False)
    controller.load_state_dict(st["state_dict"]); cur_best = -st["reward"]
    print(f"Previous best was {st['reward']}...")
x0 = flatten_parameters(controller.parameters())
es = cma.CMAEvolutionStrategy(x0, 0.1, {"popsize": args.pop_size, "seed": args.seed + 1})

run = None
if not args.no_wandb:
    try:
        import wandb
        run = wandb.init(config=vars(args), group=os.environ.get("WANDB_RUN_GROUP", "controller_dream"),
                         name=os.environ.get("WANDB_NAME", f"controller_{name}"))
    except Exception as e:
        print("wandb disabled:", e)


def dream_returns(solutions, n, starts=None):
    P = torch.as_tensor(np.array(solutions), dtype=torch.float32, device=device)
    W, b = unflatten_controller(P)
    return env.rollout(W, b, n, args.time_limit, start_idx=starts).cpu().numpy()


generation = 0
while not es.stop() and (args.max_generations == 0 or generation < args.max_generations):
    solutions = es.ask()
    R = dream_returns(solutions, args.n_samples)                 # (pop, n_samples) imagined returns
    fitness = -R.mean(1)
    es.tell(solutions, fitness.tolist())
    es.disp()
    log = {"dream/broken_frac": env.n_broken / max(env.n_episodes, 1), "generation": generation, "dream/return_mean": float(R.mean()), "dream/return_max": float(R.mean(1).max()),
           "dream/return_min": float(R.mean(1).min()), "cma/sigma": float(es.sigma)}
    if generation % args.eval_every == 0:
        best_sol = solutions[int(np.argmin(fitness))]
        ev = dream_returns([best_sol], args.eval_episodes, starts=eval_starts).ravel()   # 100 fixed dream starts
        log.update({"eval/return": float(ev.mean()), "eval/std": float(ev.std())})
        print(f"Current dream evaluation: {ev.mean():.1f} +- {ev.std():.1f}"
              f"  (dreams cut by a model blow-up so far: {env.n_broken}/{env.n_episodes})", flush=True)
        from utils.misc import load_parameters
        snap = {"epoch": generation, "reward": float(ev.mean()), "dream_return": float(ev.mean()), "dream_std": float(ev.std()),
                "tau": args.tau, "memory": args.memory, "trained_in": "dream", "sigma": float(es.sigma)}
        last = Controller(LSIZE, RSIZE, ASIZE); load_parameters(best_sol, last)
        torch.save({**snap, "state_dict": last.state_dict()}, join(ctrl_dir, "last.tar"))
        if args.snapshot_every and generation % args.snapshot_every == 0:
            os.makedirs(join(ctrl_dir, "snapshots"), exist_ok=True)
            torch.save({**snap, "state_dict": last.state_dict()}, join(ctrl_dir, "snapshots", f"gen_{generation:06d}.tar"))
        if cur_best is None or -ev.mean() < cur_best:
            cur_best = -ev.mean()
            from utils.misc import load_parameters
            load_parameters(best_sol, controller)
            torch.save({"epoch": generation, "reward": float(ev.mean()), "dream_return": float(ev.mean()),
                        "dream_std": float(ev.std()), "tau": args.tau, "memory": args.memory, "trained_in": "dream",
                        "state_dict": controller.state_dict()}, best_file)
            print(f"Saving new best with dream value {ev.mean():.1f}...", flush=True)
        if ev.mean() > args.target_return:
            print("Terminating controller training with value {}...".format(ev.mean()))
            break
    if run:
        run.log(log, step=generation)
    generation += 1

print(f"done: best dream return {-cur_best:.1f}; controller in {best_file}")
print(f"test it in the real game:  python -m evaluation.eval_controllers --logdir {args.logdir} --memory {args.memory} --ctrl_name {name}")
if run:
    run.finish()
