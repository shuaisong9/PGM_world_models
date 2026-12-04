#!/bin/bash
# Submit every memory model in parallel (each only needs the trained VAE).
# Usage: bash submit_memories.sh      (or WANDB_RUN_GROUP=run2 bash submit_memories.sh)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p log
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-memory-comparison}
j0=$(sbatch --parsable 3_train_lstm_mdrnn.sh)       # baseline, same code path
j1=$(sbatch --parsable 3_train_ssm_mdrnn.sh)        # 1. Mamba + MDN
j2=$(sbatch --parsable 3_train_lstm_diffusion.sh)   # 2. LSTM + diffusion
j3=$(sbatch --parsable 3_train_ssm_diffusion.sh)    # 3. Mamba + diffusion
j4=$(sbatch --parsable 3_train_ensemble.sh)         # 4. 5 x LSTM+MDN ensemble
echo "Submitted: $j0 $j1 $j2 $j3 $j4"
# Full combination (Mamba + diffusion + ensemble):
#   BASE=ssm_diffusion sbatch --job-name=3_train_ensemble_ssm_diffusion 3_train_ensemble.sh
