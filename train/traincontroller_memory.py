"""
Training a linear controller on latent + recurrent state
with CMAES, using any memory model variant.

Copy of traincontroller.py (which is left untouched).
Lines that differ from the original are marked with # CHANGED.
    python -m train.traincontroller_memory --logdir exp_dir --memory original ...
    python -m train.traincontroller_memory --logdir exp_dir --memory ssm_mdrnn ...
--memory original uses exp_dir/mdrnn/, anything else exp_dir/memory/<memory>/.
The controller is saved to exp_dir/ctrl_<memory>/, never to exp_dir/ctrl/.

This is a bit complex. num_workers slave threads are launched
to process a queue filled with parameters to be evaluated.
"""
import argparse
import sys
from os.path import join, exists
from os import mkdir, unlink, listdir, getpid
from time import sleep
from torch.multiprocessing import Process, Queue
import torch
import cma
from models import Controller
from tqdm import tqdm
import numpy as np
from utils.misc import ASIZE, RSIZE, LSIZE
from utils.misc_memory import MemoryRolloutGenerator    # CHANGED
from utils.misc import load_parameters
from utils.misc import flatten_parameters

# parsing
parser = argparse.ArgumentParser()
parser.add_argument('--logdir', type=str, help='Where everything is stored.')
parser.add_argument('--n-samples', type=int, help='Number of samples used to obtain '
                    'return estimate.')
parser.add_argument('--pop-size', type=int, help='Population size.')
parser.add_argument('--target-return', type=float, help='Stops once the return '
                    'gets above target_return')
parser.add_argument('--display', action='store_true', help="Use progress bars if "
                    "specified.")
parser.add_argument('--max-workers', type=int, help='Maximum number of workers.',
                    default=32)
parser.add_argument('--memory', type=str, default='original',          # CHANGED
                    help="'original' (exp_dir/mdrnn) or a folder name in exp_dir/memory/")
parser.add_argument('--max-generations', type=int, default=0,             # CHANGED
                    help="stop after this many generations in total (0 = no limit, as the original)")
parser.add_argument('--seed', type=int, default=None,
                    help="seed for numpy, torch and CMA-ES (default: unseeded, as the original); tracks stay random")
parser.add_argument('--ctrl-name', type=str, default=None,                  # CHANGED
                    help="controller folder ctrl_<ctrl-name> (default: the memory name)")
parser.add_argument('--standardize', action='store_true',                    # CHANGED
                    help="CMA-ES searches the weights of a controller on STANDARDISED inputs (x - mean) / std, "
                         "with mean / std of [z; h] measured on a few real episodes; the saved best.tar holds the "
                         "equivalent plain weights, so testing is unchanged")
parser.add_argument('--fresh', action='store_true',                       # CHANGED
                    help="ignore ctrl_<memory>/cma_state.pkl and restart CMA-ES from best.tar (old behaviour)")
args = parser.parse_args()
CTRL = args.ctrl_name or args.memory                                           # CHANGED
if args.seed is not None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

# CHANGED: the full CMA-ES state is saved every 3 generations to ctrl_<memory>/cma_state.pkl, so a
# preempted / requeued / resubmitted job CONTINUES (same sigma, same generation count, same wandb run)
# instead of restarting CMA-ES from best.tar with sigma 0.1.
import pickle
cma_file = join(args.logdir, 'ctrl_' + CTRL, 'cma_state.pkl')
resume = None
if exists(cma_file) and not args.fresh:
    with open(cma_file, 'rb') as fh:
        resume = pickle.load(fh)

import wandb
if resume is not None and resume.get('wandb_id'):
    wandb.init(config=vars(args), id=resume['wandb_id'], resume='allow')
else:
    wandb.init(config=vars(args))

# Max number of workers. M

# multiprocessing variables
n_samples = args.n_samples
pop_size = args.pop_size
num_workers = min(args.max_workers, n_samples * pop_size)
time_limit = 1000

# create tmp dir if non existent and clean it if existent
tmp_dir = join(args.logdir, 'tmp_' + CTRL)    # CHANGED
if not exists(tmp_dir):
    mkdir(tmp_dir)
else:
    for fname in listdir(tmp_dir):
        unlink(join(tmp_dir, fname))

# create ctrl dir if non exitent
ctrl_dir = join(args.logdir, 'ctrl_' + CTRL)    # CHANGED
if not exists(ctrl_dir):
    mkdir(ctrl_dir)


# CHANGED: input standardisation. The search runs on weights W_n of a controller a = W_n (x - m) / s + b_n; before a
# rollout (and when saving) they are folded into plain weights W = W_n / s, b = b_n - W m, so the rollout code, best.tar
# and eval_controllers.py are unchanged. m, s = mean / std of x = [z; h] over a few real episodes, driven by this
# memory's existing controller (ctrl_<memory>/best.tar), saved once in ctrl_<CTRL>/input_stats.npz.
STATS = None
if args.standardize:
    stats_file = join(ctrl_dir, 'input_stats.npz')
    if not exists(stats_file):
        from utils.misc import transform
        print("Measuring the controller-input statistics on 5 real episodes...")
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        with torch.no_grad():
            g = MemoryRolloutGenerator(args.logdir, dev, time_limit, args.memory)
            feats = []
            for ep in range(5):
                obs, _ = g.env.reset(seed=300000 + ep)
                hid = g.mdrnn.initial_state(1, dev)
                for t in range(time_limit):
                    x = transform(obs).unsqueeze(0).to(dev)
                    _, mu, _ = g.vae(x)
                    feats.append(torch.cat([mu, hid[0]], 1).squeeze(0).float().cpu().numpy())
                    a, hid = g.get_action_and_transition(x, hid)
                    obs, _, term, trunc, _ = g.env.step(a)
                    if term or trunc:
                        break
            g.env.close()
        F = np.array(feats)
        np.savez(stats_file, mean=F.mean(0), std=np.maximum(F.std(0), 1e-3), n=len(F))
    st_ = np.load(stats_file)
    STATS = (st_['mean'], st_['std'])
    print("standardised inputs: |mean| {:.3g}, std from {:.3g} to {:.3g}".format(
        np.abs(STATS[0]).mean(), STATS[1].min(), STATS[1].max()))


def fold(params):
    """search-space parameters -> plain controller parameters (identity without --standardize)"""
    if STATS is None:
        return params
    m, s = STATS
    D = m.shape[0]
    Wn, bn = params[:ASIZE * D].reshape(ASIZE, D), params[ASIZE * D:]
    W = Wn / s
    return np.concatenate([W.ravel(), bn - W @ m])


################################################################################
#                           Thread routines                                    #
################################################################################
def slave_routine(p_queue, r_queue, e_queue, p_index):
    """ Thread routine.

    Threads interact with p_queue, the parameters queue, r_queue, the result
    queue and e_queue the end queue. They pull parameters from p_queue, execute
    the corresponding rollout, then place the result in r_queue.

    Each parameter has its own unique id. Parameters are pulled as tuples
    (s_id, params) and results are pushed as (s_id, result).  The same
    parameter can appear multiple times in p_queue, displaying the same id
    each time.

    As soon as e_queue is non empty, the thread terminate.

    When multiple gpus are involved, the assigned gpu is determined by the
    process index p_index (gpu = p_index % n_gpus).

    :args p_queue: queue containing couples (s_id, parameters) to evaluate
    :args r_queue: where to place results (s_id, results)
    :args e_queue: as soon as not empty, terminate
    :args p_index: the process index
    """
    # init routine
    gpu = p_index % torch.cuda.device_count()
    device = torch.device('cuda:{}'.format(gpu) if torch.cuda.is_available() else 'cpu')

    # redirect streams
    sys.stdout = open(join(tmp_dir, str(getpid()) + '.out'), 'a')
    sys.stderr = open(join(tmp_dir, str(getpid()) + '.err'), 'a')

    with torch.no_grad():
        r_gen = MemoryRolloutGenerator(args.logdir, device, time_limit, args.memory)    # CHANGED

        while e_queue.empty():
            if p_queue.empty():
                sleep(.1)
            else:
                s_id, params = p_queue.get()
                r_queue.put((s_id, r_gen.rollout(params)))


################################################################################
#                Define queues and start workers                               #
################################################################################
p_queue = Queue()
r_queue = Queue()
e_queue = Queue()

for p_index in range(num_workers):
    Process(target=slave_routine, args=(p_queue, r_queue, e_queue, p_index)).start()


################################################################################
#                           Evaluation                                         #
################################################################################
def evaluate(solutions, results, rollouts=100):
    """ Give current controller evaluation.

    Evaluation is minus the cumulated reward averaged over rollout runs.

    :args solutions: CMA set of solutions
    :args results: corresponding results
    :args rollouts: number of rollouts

    :returns: minus averaged cumulated reward
    """
    index_min = np.argmin(results)
    best_guess = solutions[index_min]
    restimates = []

    for s_id in range(rollouts):
        p_queue.put((s_id, fold(best_guess)))

    print("Evaluating...")
    for _ in tqdm(range(rollouts)):
        while r_queue.empty():
            sleep(.1)
        restimates.append(r_queue.get()[1])

    return best_guess, np.mean(restimates), np.std(restimates)

################################################################################
#                           Launch CMA                                         #
################################################################################
controller = Controller(LSIZE, RSIZE, ASIZE)  # dummy instance

# define current best and load parameters
cur_best = None
ctrl_file = join(ctrl_dir, 'best.tar')
print("Attempting to load previous best...")
if exists(ctrl_file) and STATS is None:     # CHANGED: a standardised run starts from its own search space
    state = torch.load(ctrl_file, map_location={'cuda:0': 'cpu'}, weights_only=False)
    cur_best = - state['reward']
    controller.load_state_dict(state['state_dict'])
    print("Previous best was {}...".format(-cur_best))

parameters = controller.parameters()
es = cma.CMAEvolutionStrategy(flatten_parameters(parameters), 0.1,
                              {'popsize': pop_size, **({'seed': args.seed + 1} if args.seed is not None else {})})

epoch = 0
log_step = 3
if resume is not None:                                                   # CHANGED
    es, epoch, cur_best = resume['es'], resume['generation'] + 1, resume['cur_best']
    print("Continuing CMA-ES from generation {} (sigma {:.4g}, best {})".format(
        resume['generation'], es.sigma, None if cur_best is None else -cur_best))
while not es.stop():
    if args.max_generations and epoch >= args.max_generations:              # CHANGED
        print("Reached max generations ({}), stopping...".format(args.max_generations))
        break
    if cur_best is not None and - cur_best > args.target_return:
        print("Already better than target, breaking...")
        break

    r_list = [0] * pop_size  # result list
    solutions = es.ask()

    # push parameters to queue
    for s_id, s in enumerate(solutions):
        for _ in range(n_samples):
            p_queue.put((s_id, fold(s)))

    # retrieve results
    if args.display:
        pbar = tqdm(total=pop_size * n_samples)
    for _ in range(pop_size * n_samples):
        while r_queue.empty():
            sleep(.1)
        r_s_id, r = r_queue.get()
        r_list[r_s_id] += r / n_samples
        if args.display:
            pbar.update(1)
    if args.display:
        pbar.close()

    es.tell(solutions, r_list)
    returns = -np.array(r_list)  # CMA-ES minimizes, so r_list holds negated returns
    wandb.log({"generation": epoch, "return/mean": returns.mean(),
               "return/max": returns.max(), "return/min": returns.min(),
               "cma/sigma": es.sigma}, step=epoch)
    es.disp()

    # evaluation and saving
    if epoch % log_step == log_step - 1:
        best_params, best, std_best = evaluate(solutions, r_list)
        wandb.log({"eval/return": -best, "eval/std": std_best}, step=epoch)
        print("Current evaluation: {}".format(best))
        if not cur_best or cur_best > best:
            cur_best = best
            print("Saving new best with value {}+-{}...".format(-cur_best, std_best))
            load_parameters(fold(best_params), controller)
            torch.save(
                {'epoch': epoch,
                 'reward': - cur_best,
                 'state_dict': controller.state_dict()},
                join(ctrl_dir, 'best.tar'))
        if - best > args.target_return:
            print("Terminating controller training with value {}...".format(best))
            break

    if epoch % log_step == log_step - 1:                                   # CHANGED: ~12 MB, every 3 gens
        with open(cma_file + '.tmp', 'wb') as fh:
            pickle.dump({'es': es, 'generation': epoch, 'cur_best': cur_best,
                         'wandb_id': wandb.run.id if wandb.run else None}, fh)
        import os; os.replace(cma_file + '.tmp', cma_file)

    epoch += 1

es.result_pretty()
wandb.finish()
e_queue.put('EOP')
