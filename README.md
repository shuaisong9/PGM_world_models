# World Models in the Lens of PGM
IFT 6269 (Probabilistic Graphical Models) project, Université de Montréal and Mila.

Dionessa Biton, Mansi Maheshwari, Shima Shahfar, Shu Ai Song. 

World Models (Ha & Schmidhuber, 2018) learns a vision model V that encodes frames, a memory M that predicts the next latent, and a linear controller C. We read V and M as a directed graphical model. That view shows two simplifications: V is trained without the dynamics, and M keeps a deterministic state with no belief over the hidden state. We swap in memories that do model a belief (RSSM, Kalman VAE, a linear-Gaussian state-space model) and ask two questions:

1. Does a memory with a better belief predict the world better?
2. Does a better belief give a better controller?

We test this in CarRacing, where we can measure control, and in a Duckietown simulator, where we can measure the belief against the true lane pose.


![World Models as a directed graphical model](docs/img/report/graphical_model.png)

The code builds on [ctallec/world-models](https://github.com/ctallec/world-models).

---

## Results

### CarRacing

One linear controller, trained with CMA-ES, on top of each memory. Returns are on 100 held-out tracks, with 95% CIs; one training run per memory. "V+M" means the vision model is trained jointly with the dynamics.

| Memory | pixel MSE ×10³ at t+1 / t+10 / t+20 | real-trained return | dream-trained return |
|---|---|---|---|
| MDN-LSTM (original) | 0.78 / 1.01 / 1.30 | **839** [813, 862] | 28 [15, 42] |
| latent RSSM | 1.19 / 2.40 / 3.54 | 501 [469, 533] | −93 |
| RSSM V+M | **0.41 / 0.50 / 0.63** | 495 [452, 536] | −60 |
| KVAE V+M | 0.73 / 1.09 / 1.63 | 345 [304, 384] | −82 |

The best predictor, RSSM V+M, yields a controller 344 points below the MDN-LSTM. Every dream-trained controller does well in its own dream and fails in the real game. Swapping the memory backbone (LSTM or Mamba) and head (MDN or diffusion), and ensembling, gives 443 to 827 under one shared training pipeline.

### Duckietown

![Open-loop prediction in Duckietown](docs/img/report/duckietown_openloop.gif)

*Each model watches the start of a test episode, then predicts from the wheel commands alone. Labels in the animation: V+M (LSTM + MDN) is the MDN-LSTM, RSSM is the latent RSSM, KVAE frozen VAE is the latent KVAE, KVAE joint VAE is the KVAE V+M.*

We withhold half of the camera frames, in blackouts of 1 s on average, and read the lane heading out of each memory's state. Training: 192 episodes; test: 24 new episodes; 3 seeds.

![Heading error under missing frames](docs/img/report/duckietown_prediction_and_error.png)

Joint training helps: KVAE V+M has the lowest heading error, 0.58° against 0.80° for the same model on a frozen VAE. An explicit belief gives no consistent advantage. The MDN-LSTM is within 0.08° of the best, and the latent RSSM and LGSSM do worse than predicting the pose from the wheel commands alone (1.15°).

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

The jobs are set up for the Mila cluster: partition `long`, W&B account `dionessa`, and a packed environment in `~/scratch/envs/pgm-env.tar.gz`. Change those lines on another cluster.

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
