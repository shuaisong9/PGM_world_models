#!/bin/bash
#SBATCH --job-name=exp3_train
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 3 (Markov order), training the memoryless MLP-MDN baseline.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp3_markov_order
export WANDB_JOB_TYPE=train
export WANDB_NAME=mlp_mdn-${SLURM_JOB_ID}
python -m train.train_mlp_mdn --logdir exp_dir
