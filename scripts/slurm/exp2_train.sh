#!/bin/bash
#SBATCH --job-name=exp2_train
#SBATCH --error=log/job_%x_%a_error.txt
#SBATCH --output=log/job_%x_%a_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --partition=long
#SBATCH --array=0-2
# Experiment 2 (mixture components), training: LSTM-MDN with K = 1, 2, 10
# (array tasks 0-2). K = 5 is the existing lstm_mdrnn.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp2_mixture_components
export WANDB_JOB_TYPE=train
KS=(1 2 10)
K=${KS[$SLURM_ARRAY_TASK_ID]}
export WANDB_NAME=lstm_mdrnn_K${K}-${SLURM_JOB_ID}
python -m train.train_lstm_mdrnn --logdir exp_dir --gaussians "$K" --tag "_K${K}"
