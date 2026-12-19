#!/usr/bin/env bash
# CarRacing reruns with the fixed split, loader, seeds and equal training budgets. Run from the repo root.
#   bash run_carracing.sh [stage]    stage in: data split vae memory all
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
# memory models, every one with the same budget: the ensemble/diffusion runs on dionessa/experiments got
# 200 epochs x 30 files x 968 sequences / batch 16 = 363,000 steps. Checkpoint chosen on val. JOBS runs at once.
STEPS=363000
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
--buffer_size 100 --num_workers 2 $extra > $LOGS/carracing-$m-s$s.out 2>&1"
}
if run memory; then
  for m in $MEMORY_MODELS; do for s in $SEEDS; do memory_cmd "$m" "$s"; done; done | xargs -P "$JOBS" -I{} bash -c {}
fi
exit 0
