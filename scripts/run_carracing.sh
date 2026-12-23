#!/usr/bin/env bash
# CarRacing reruns with the fixed split, loader, seeds and equal training budgets. Run from the repo root.
#   bash scripts/run_carracing.sh [stage]    stage in: data split vae cache memory controller reward_head dream controller_eval all
#   GPU=0 bash scripts/run_carracing.sh vae   (default GPU 1)
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${GPU:-1} WANDB_MODE=disabled SDL_VIDEODRIVER=dummy ASIZE=3
PY=${PY:-../pgm-train/bin/python}
DATA=${DATA:-$HOME/duckietown/data/carracing}
LOGS=${LOGS:-$HOME/duckietown/logs}
LOGDIR=${LOGDIR:-../pgm-runs/carracing}
ROLLOUTS=10000
WORKERS=16
stage=${1:-all}

run() { [[ $stage == all || $stage == "$1" ]]; }

if run data; then
  for i in $(seq 0 $((WORKERS - 1))); do
    mkdir -p "$DATA/thread_$i"
    $PY -m data.carracing --rollouts $((ROLLOUTS / WORKERS)) --dir "$DATA/thread_$i" --policy brown --seed "$i" \
      > "$LOGS/carracing-data-$i.out" 2>&1 &
  done
  wait
fi
run split && $PY -m data.split --root "$DATA" --seed 0
# one VAE epoch = one buffer of 1000 of the 8000 train rollouts; 24 epochs = 3 full passes
run vae && $PY -m train.trainvae --logdir "$LOGDIR" --data_dir "$DATA" --batch-size 256 --buffer_size 1000 --no_flip \
  --epochs 24 --seed 123 --noreload --nosamples > "$LOGS/carracing-vae.out" 2>&1
# VAE posteriors of every frame, encoded once; memory training samples z from them per batch
CACHE=$DATA/latents
run cache && $PY -m data.latent_cache --data_dir "$DATA" --vae "$LOGDIR/vae/best.tar" --out "$CACHE" \
  > "$LOGS/carracing-latent-cache.out" 2>&1
# memory models, every one with the same budget of 150k steps (dionessa's best checkpoints were at ~27k and
# ~134k steps). Checkpoint chosen on val. JOBS runs at once.
STEPS=${STEPS:-150000}
SEEDS="0 1 2"
JOBS=${JOBS:-9}
MEMORY_MODELS=${MEMORY_MODELS:-lstm_mdrnn ssm_mdrnn ensemble lstm_diffusion ssm_diffusion rssm}
memory_cmd() {
  local m=$1 s=$2 extra=""
  case $m in
    ensemble) extra="--base lstm_mdrnn --ensemble_size 5" ;;
    rssm) extra="--optim adam --lr 3e-4 --clip 100" ;;
  esac
  echo "$PY train_$m.py --logdir $LOGDIR --data_dir $DATA --steps $STEPS --seed $s --tag _s$s --noreload \
--buffer_size 100 --num_workers 2 --latent_cache $CACHE $extra > $LOGS/carracing-$m-s$s.out 2>&1"
}
if run memory; then
  for m in $MEMORY_MODELS; do for s in $SEEDS; do memory_cmd "$m" "$s"; done; done | xargs -P "$JOBS" -I{} bash -c {}
fi
# controllers, with dionessa's cma-es settings (population 4, 4 rollouts per candidate, a 100-rollout check every 3
# generations), every one capped at GENS generations; controller seed s drives memory seed s. All seed-0 runs first.
# Real game: CJOBS controllers at once, CWORKERS rollout processes each (spread over the visible GPUs).
CTRL_MEMORIES=${CTRL_MEMORIES:-lstm_mdrnn ssm_mdrnn ensemble5_lstm_mdrnn lstm_diffusion}
DREAM_MEMORIES=${DREAM_MEMORIES:-lstm_mdrnn rssm}
GENS=${GENS:-600}
CTRL_OUT=${CTRL_OUT:-$HOME/duckietown/results/carracing-2026-12-20/controllers}
if run controller; then
  for s in $SEEDS; do for m in $CTRL_MEMORIES; do
    echo "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $PY -m train.traincontroller_memory --logdir $LOGDIR --memory ${m}_s$s --seed $s --n-samples 4 \
--pop-size 4 --target-return 950 --max-workers ${CWORKERS:-7} --max-generations $GENS > $LOGS/carracing-ctrl-$m-s$s.out 2>&1"
  done; done | xargs -P "${CJOBS:-4}" -I{} bash -c {}
fi
# dream: a reward head on each frozen memory, then a controller trained only inside that memory's dream
if run reward_head; then
  for m in $DREAM_MEMORIES; do for s in $SEEDS; do
    $PY -m train.train_reward_head --logdir "$LOGDIR" --memory "${m}_s$s" --data_dir "$DATA" --no_wandb \
      > "$LOGS/carracing-reward-head-$m-s$s.out" 2>&1
  done; done
fi
if run dream; then
  for s in $SEEDS; do for m in $DREAM_MEMORIES; do
    echo "$PY -m train.traincontroller_dream --logdir $LOGDIR --memory ${m}_s$s --seed $s --data_dir $DATA \
--max_generations $GENS --no_wandb > $LOGS/carracing-dream-$m-s$s.out 2>&1"
  done; done | xargs -P "${DJOBS:-2}" -I{} bash -c {}
fi
# every trained controller in the real game, on the same 100 held-out track seeds
if run controller_eval; then
  mkdir -p "$CTRL_OUT"
  for d in "$LOGDIR"/ctrl_*; do
    n=${d##*/ctrl_}
    echo "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 $PY -m evaluation.eval_controllers --logdir $LOGDIR --memory ${n%_dream} --ctrl_name $n --episodes 100 \
--out $CTRL_OUT > $LOGS/carracing-eval-$n.out 2>&1"
  done | xargs -P "${EJOBS:-8}" -I{} bash -c {}
fi
exit 0
