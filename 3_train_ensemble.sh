#!/bin/bash
#SBATCH --job-name=3_train_ensemble
#SBATCH --error=log/job_3_train_ensemble_error.txt
#SBATCH --output=log/job_3_train_ensemble_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=ensemble
export WANDB_NAME=ensemble-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-pipeline-default}

# BASE: lstm_mdrnn (default) | ssm_mdrnn | lstm_diffusion | ssm_diffusion
BASE=${BASE:-lstm_mdrnn}
export WANDB_NAME=ensemble_${BASE}-${SLURM_JOB_ID:-local}
python train_ensemble.py --logdir exp_dir --base "$BASE" --ensemble_size 5
