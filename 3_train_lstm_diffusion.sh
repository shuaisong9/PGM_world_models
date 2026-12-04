#!/bin/bash
#SBATCH --job-name=3_train_lstm_diffusion
#SBATCH --error=log/job_3_train_lstm_diffusion_error.txt
#SBATCH --output=log/job_3_train_lstm_diffusion_output.txt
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
export WANDB_JOB_TYPE=lstm_diffusion
export WANDB_NAME=lstm_diffusion-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-pipeline-default}

python train_lstm_diffusion.py --logdir exp_dir
