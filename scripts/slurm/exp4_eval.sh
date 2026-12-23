#!/bin/bash
#SBATCH --job-name=exp4_eval
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 4 (multi-step prediction). Uses the already trained memory models.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp4_multistep
export WANDB_JOB_TYPE=eval
export WANDB_NAME=exp4_eval-${SLURM_JOB_ID}
python -m experiments.exp4_multistep --logdir exp_dir --context 10 --horizon 30
