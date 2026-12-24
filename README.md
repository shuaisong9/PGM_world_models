# World Models in the Lens of PGM
IFT 6269 (Probabilistic Graphical Models) project, Université de Montréal and Mila.

Dionessa Biton, Mansi Maheshwari, Shima Shahfar, Shu Ai Song. 

World Models (Ha & Schmidhuber, 2018) learns a vision model V that encodes frames, a memory M that predicts the next latent, and a linear controller C. We read V and M as a directed graphical model. That view shows two simplifications: V is trained without the dynamics, and M keeps a deterministic state with no belief over the hidden state. We swap in memories that do model a belief (RSSM, Kalman VAE, a linear-Gaussian state-space model) and ask three questions:

1. Is the dream good enough to train the controller?
2. When camera frames are missing, does the model's belief still track the robot's lane pose?
3. Does training V and M together give a better belief?

CarRacing answers the first, where we can measure control. A Duckietown simulator answers the other two, where we can measure the belief against the true lane pose.


![World Models as a directed graphical model](docs/img/report/graphical_model.png)

The code builds on [ctallec/world-models](https://github.com/ctallec/world-models).

---

## Results

### CarRacing

In CarRacing we ask two things of each memory: how well it predicts the next frames, and how well a car drives when its controller sees the memory's state. The controller is the same simple linear one for every memory, trained with CMA-ES. We train it two ways: in the real game, and inside the memory's own imagined game (its "dream"). Driving scores are averaged over the same 100 unseen tracks, with 95% confidence intervals. Each memory was trained once. "V+M" means the image encoder was trained together with the dynamics instead of on its own.

| Memory | prediction error (pixel MSE ×10³) 1 / 10 / 20 frames ahead | score, trained in the real game | score, trained in the dream |
|---|---|---|---|
| MDN-LSTM (original) | 0.78 / 1.01 / 1.30 | **839** [813, 862] | 28 [15, 42] |
| latent RSSM | 1.19 / 2.40 / 3.54 | 501 [469, 533] | −93 |
| RSSM V+M | **0.41 / 0.50 / 0.63** | 495 [452, 536] | −60 |
| KVAE V+M | 0.73 / 1.09 / 1.63 | 345 [304, 384] | −82 |

The memory that predicts best, RSSM V+M, does not drive best: its car scores 344 points below the original MDN-LSTM. A better world model did not give a better driver. Training in the dream fails for every memory. Each controller scores well inside its own dream but fails in the real game: it learns behaviour that the dream rewards and the real game does not. Swapping the original memory's parts (an LSTM or a Mamba backbone, a mixture or a diffusion output) and training ensembles gives scores from 443 to 827.

### Duckietown

![Open-loop prediction in Duckietown](docs/img/report/duckietown_openloop.gif)

*Each model watches the start of a test episode, then has to imagine the road from the wheel commands alone. Labels in the animation: V+M (LSTM + MDN) is the MDN-LSTM, RSSM is the latent RSSM, KVAE frozen VAE is the latent KVAE, KVAE joint VAE is the KVAE V+M.*

CarRacing can't tell us what a memory actually believes, because the game never reveals the car's true position. The Duckietown simulator records where the robot sits in its lane (its offset and heading) at every frame. So we drop half of the camera frames, in blackouts of about one second, and check how well each memory still knows the robot's heading. A memory with a real belief should keep track of the robot while the camera is dark. We trained on 192 episodes, tested on 24 new ones, and used 3 seeds.

![Heading error under missing frames](docs/img/report/duckietown_prediction_and_error.png)

Training the image encoder together with the dynamics helps here too. The KVAE V+M tracks the heading best, to 0.58°, while the same model on a separately trained encoder gets 0.80°. Keeping an explicit belief does not help by itself, though. The original MDN-LSTM is only 0.08° behind the best, and two belief models, the latent RSSM and the LGSSM, do worse than guessing the heading from the wheel commands alone, with no camera at all (1.15°).

---

## Reproducing

```bash
pip install -r requirements.txt                 # CarRacing
pip install -r requirements-duckietown.lock     # pinned environment used for Duckietown
```

Run everything from the repo root. Scripts run as modules, for example `python -m train.trainvae`. On a machine without a display, set `SDL_VIDEODRIVER=dummy` or use `xvfb-run -a`.

### CarRacing

#### Without Slurm

The original World Models pipeline, from data to a tested controller. The report used 10,000 rollouts.

```bash
python data/generation_script.py --rollouts 1000 --rootdir datasets/carracing --threads 8
python -m train.trainvae --logdir exp_dir
python -m train.trainmdrnn --logdir exp_dir
xvfb-run -a python -m train.traincontroller --logdir exp_dir --n-samples 4 --pop-size 4 --target-return 950
xvfb-run -a python -m evaluation.test_controller --logdir exp_dir
```

#### With Slurm

Our experiments are jobs in `scripts/slurm/`. Submit them from the repo root with `sbatch scripts/slurm/<job>`.

The jobs are set up for the Mila cluster: partition `long` and a packed environment in `~/scratch/envs/pgm-env.tar.gz`. Change those lines on another cluster. Runs log to your default W&B entity; set `WANDB_ENTITY` to log elsewhere.

| Step | Jobs |
|---|---|
| Data, VAE, original memory | `1_generate_data.sh`, `2_train_vae.sh`, `3_train_mdrnn.sh` |
| Other memories | `3_train_rssm.sh` (latent RSSM), `exp9_train.sh` (RSSM V+M), `exp8_train_long.sh` (KVAE V+M), `submit_memories.sh` (variants) |
| Controllers | `MEMORY=<name> sbatch scripts/slurm/4_train_controller_memory.sh` |
| KVAE controller | `python -m evaluation.export_kvae_memory --variant joint_k8_long`, then `4_train_controller_kvae_joint.sh` |
| Test all controllers | `8_eval_controllers.sh` |
| Dream controllers | `9_train_reward_head.sh`, `10_train_controller_dream.sh`, `11_eval_dream.sh` |
| Prediction error | `python -m experiments.exp9_rssm --logdir exp_dir --eval --rolling`, then `python -m analysis.fig_prediction` |
| Tables | `python -m analysis.controller_analysis` |

### Duckietown

#### Data

The results need only the converted 64×64 episodes. They include the lane pose and wheel commands.

- `pgm-sim-v1-64/`: 240 episodes (192 train, 24 val, 24 test, listed in `split.json`), 1.4 GB.
- `pgm-sim-fresh-64/`: the 24 fresh test episodes, 141 MB.

These are not public yet. To check that the pipeline runs, `duckietown/samples/` has 7 episodes (14 MB) in the same format.

#### Pipeline

```bash
for s in vae encode memory rssm kvae lgssm fresh kvae_encode evaluate_fresh; do bash duckietown/run_all.sh $s; done
```

`DATA` and `FRESH` set the two data folders. For the samples, use `duckietown/samples/pgm-sim-v1-64` and `duckietown/samples/pgm-sim-fresh-64`. To start from raw episodes instead, run the `convert` stage first.

#### Collecting new data

Only needed to record new episodes. Collection uses the Duckiematrix simulator in gym (lock-step) mode at 10 Hz:

- Engine image `dt-duckiematrix:ente-amd64` and renderer 0.15.0, started with `dts matrix run --standalone --gym -t 0.1`.
- The renderer needs a real display; we ran it on a desktop session, not under Xvfb.
- The collector runs in a separate Python 3.12 environment with `duckietown/requirements-collect.txt`, plus the system `libturbojpeg`. If it isn't installed, copy it out of the engine image and point `LD_LIBRARY_PATH` at it.
- Run the collector with `python -I` so this repo's `duckietown/` folder doesn't shadow the Duckietown SDK.
- On our machine the simulator ran at about 12 steps/s, and replays were deterministic.

```bash
python -I duckietown/collect.py --out ~/duckietown/data/pgm-sim-v1 --frames 120000              # 240 episodes
python -I duckietown/collect.py --out ~/duckietown/data/pgm-sim-fresh --frames 12000 --seed 1   # 24 fresh test episodes
```

---

## Layout

| Folder | Contents |
|---|---|
| `models/` | memories, VAE and controller |
| `data/` | rollouts and loaders |
| `train/` | training scripts |
| `evaluation/` | controller and memory tests |
| `experiments/` | memory experiments |
| `analysis/` | tables and figures |
| `duckietown/` | Duckietown pipeline; `duckietown/samples/` holds a few converted episodes for testing |
| `scripts/` | Slurm jobs and the seeded CarRacing reruns |
| `tests/` | unit tests |
