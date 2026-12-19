#!/usr/bin/env bash
# CarRacing reruns with the fixed split, loader, seeds and equal training budgets. Run from the repo root.
#   bash run_carracing.sh [stage]    stage in: data split all
set -euo pipefail
export WANDB_MODE=disabled SDL_VIDEODRIVER=dummy ASIZE=3
PY=${PY:-../pgm-train/bin/python}
DATA=${DATA:-$HOME/duckietown/data/carracing}
LOGS=${LOGS:-$HOME/duckietown/logs}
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
