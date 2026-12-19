#!/usr/bin/env bash
# Reproduces every number in RESULTS.md. Run from the repo root on branch 'duckietown'.
#   bash duckietown/run_all.sh [stage]    stage in: convert vae encode killtest memory rssm kvae lgssm evaluate all
#   GPU=0 bash duckietown/run_all.sh kvae   (default GPU 1)
set -euo pipefail
export CUDA_VISIBLE_DEVICES=${GPU:-1} WANDB_MODE=disabled ASIZE=2
PY=${PY:-../pgm-train/bin/python}
SRC=${SRC:-$HOME/duckietown/data/pgm-sim-v1}
DATA=${DATA:-$HOME/duckietown/data/pgm-sim-v1-64}
LOGDIR=${LOGDIR:-../pgm-runs/v1}
OUT=${OUT:-$HOME/duckietown/results/pgm-2026-12-18}
LOGS=${LOGS:-$HOME/duckietown/logs}
SEEDS="0 1 2"
STEPS=60000          # 5604 steps per pass over the 192 train episodes -> 10.7 passes
stage=${1:-all}

run() { [[ $stage == all || $stage == "$1" ]]; }

run convert && $PY -m duckietown.convert --src "$SRC" --dst "$DATA" --split_seed 0
run vae && $PY trainvae.py --logdir "$LOGDIR" --data_dir "$DATA" --epochs 100 --noreload --seed 123 > "$LOGS/pgm-vae.out" 2>&1
run encode && $PY -m duckietown.belief encode --logdir "$LOGDIR" --data_dir "$DATA"
run encode && $PY -m duckietown.belief recon --logdir "$LOGDIR" --data_dir "$DATA" --out "$OUT"
run killtest && $PY -m duckietown.belief killtest --logdir "$LOGDIR" --out "$OUT" --dims all
run killtest && $PY -m duckietown.belief killtest --logdir "$LOGDIR" --out "$OUT" --dims active
if run probe; then for s in $SEEDS; do $PY -m duckietown.probe --logdir "$LOGDIR" --data_dir "$DATA" --out "$OUT" --seed "$s"; done; fi
if run probe_tiles; then for f in A B; do for s in $SEEDS; do
  $PY -m duckietown.probe --logdir "$LOGDIR" --data_dir "$DATA" --out "$OUT" --seed "$s" --tile_fold $f; done; done; fi
if run memory; then
  for s in $SEEDS; do
    $PY train_lstm_mdrnn.py --logdir "$LOGDIR" --data_dir "$DATA" --steps $STEPS --seed "$s" --tag "_s$s" \
      --noreload > "$LOGS/pgm-mdrnn-s$s.out" 2>&1 &
  done
  wait
fi
if run rssm; then
  for s in $SEEDS; do
    $PY train_rssm.py --logdir "$LOGDIR" --data_dir "$DATA" --steps $STEPS --seed "$s" --tag "_s$s" \
      --optim adam --lr 3e-4 --clip 100 --noreload > "$LOGS/pgm-rssm-s$s.out" 2>&1 &
  done
  wait
fi
if run kvae; then
  for v in frozen_k8 joint_k8; do for s in $SEEDS; do
    $PY exp8_kvae.py --logdir "$LOGDIR" --data_dir "$DATA" --variant $v --train --epochs 100 \
      --steps_per_epoch 600 --seed "$s" --tag "_s$s" > "$LOGS/pgm-kvae-$v-s$s.out" 2>&1 &
  done; done
  wait
fi
if run lgssm; then
  for s in $SEEDS; do
    $PY -m duckietown.belief lgssm --logdir "$LOGDIR" --seed "$s" --state_dims 8 16 32 --em_iters 50 \
      > "$LOGS/pgm-lgssm-s$s.out" 2>&1
  done
fi
if run evaluate; then
  for ro in ridge mlp; do for dims in all active; do for b in 1 10; do
    $PY -m duckietown.belief evaluate --logdir "$LOGDIR" --out "$OUT/belief/${ro}_${dims}/burst$b" \
      --readout $ro --dims $dims --burst_len $b
  done; done; done
fi
run figures && $PY -m duckietown.figures --out "$OUT"
