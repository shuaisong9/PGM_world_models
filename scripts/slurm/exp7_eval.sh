#!/bin/bash
#SBATCH --job-name=exp7_eval
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 7 (out-of-distribution), step 2: evaluation. Run after exp7_collect.sh finishes.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp7_ood
export WANDB_JOB_TYPE=eval
export WANDB_NAME=exp7_eval-${SLURM_JOB_ID}
python -m experiments.exp7_ood --logdir exp_dir --ood_dir datasets/carracing_ood
