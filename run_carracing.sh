#!/usr/bin/env bash
# CarRacing reruns with the fixed split, loader, seeds and equal training budgets. Run from the repo root.
#   bash run_carracing.sh [stage]    stage in: data split vae all
#   GPU=0 bash run_carracing.sh vae   (default GPU 1)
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
run vae && $PY trainvae.py --logdir "$LOGDIR" --data_dir "$DATA" --batch-size 256 --buffer_size 1000 \
  --epochs 24 --seed 123 --noreload --nosamples > "$LOGS/carracing-vae.out" 2>&1
exit 0
