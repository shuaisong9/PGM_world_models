#!/bin/bash
#SBATCH --job-name=7_eval_memory
#SBATCH --error=log/job_7_eval_memory_error.txt
#SBATCH --output=log/job_7_eval_memory_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=long

# Scores the original MDRNN (exp_dir/mdrnn, no retraining) and every model in
# exp_dir/memory/ on the same test batches. Pick models with MODELS, e.g.
#   MODELS="original ssm_mdrnn" sbatch 7_eval_memory.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=eval_memory
export WANDB_NAME=eval_memory-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-pipeline-default}

if [[ -n "${MODELS:-}" ]]; then
    python eval_memory.py --logdir exp_dir --models $MODELS
else
    python eval_memory.py --logdir exp_dir
fi
