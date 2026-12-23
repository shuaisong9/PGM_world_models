#!/bin/bash
#SBATCH --job-name=exp1_eval
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 1 (data size), evaluation. Run after exp1_train.sh finishes.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp1_data_size
export WANDB_JOB_TYPE=eval
export WANDB_NAME=exp1_eval-${SLURM_JOB_ID}
python -m experiments.exp1_data_size --logdir exp_dir --fractions 0.01 0.03 0.1 0.3 1.0
