#!/bin/bash
#SBATCH --job-name=exp5_lgssm
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 5 (LGSSM / Kalman baselines fitted with EM), fit and evaluation.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp5_lgssm
export WANDB_JOB_TYPE=eval
export WANDB_NAME=exp5_lgssm-${SLURM_JOB_ID}
python -m experiments.exp5_lgssm --logdir exp_dir --state_dims 8 16 32 --em_iters 50
