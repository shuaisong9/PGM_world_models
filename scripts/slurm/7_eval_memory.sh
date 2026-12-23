#!/bin/bash
#SBATCH --job-name=7_eval_memory
#SBATCH --error=log/job_7_eval_memory_error.txt
#SBATCH --output=log/job_7_eval_memory_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Scores the original MDRNN (exp_dir/mdrnn, no retraining) and every model in
# exp_dir/memory/ on the same test batches. Pick models with MODELS, e.g.
#   MODELS="original ssm_mdrnn" sbatch 7_eval_memory.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn

# source ~/scratch/envs/pgm-env/bin/activate
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python -c "import sys, torch, pygame; print('python env:', sys.prefix); print('pygame from:', pygame.__file__)"

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=eval_memory
export WANDB_NAME=eval_memory-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=evaluation_memory

MODELS=${MODELS:-"original lstm_mdrnn ssm_mdrnn lstm_diffusion ssm_diffusion ensemble5_lstm_mdrnn ensemble5_lstm_diffusion ensemble5_ssm_diffusion"}
python -m evaluation.eval_memory --logdir exp_dir --models $MODELS