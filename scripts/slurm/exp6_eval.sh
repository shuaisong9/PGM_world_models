#!/bin/bash
#SBATCH --job-name=exp6_eval
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 6 (calibration and temperature). Uses the already trained memory models.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp6_calibration
export WANDB_JOB_TYPE=eval
export WANDB_NAME=exp6_eval-${SLURM_JOB_ID}
python -m experiments.exp6_calibration --logdir exp_dir --taus 0.7 0.85 1.0 1.15 1.3
