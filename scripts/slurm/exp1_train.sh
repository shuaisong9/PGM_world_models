#!/bin/bash
#SBATCH --job-name=exp1_train
#SBATCH --error=log/job_%x_%a_error.txt
#SBATCH --output=log/job_%x_%a_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --partition=long
#SBATCH --array=0-7
# Experiment 1 (data size), training: LSTM-MDN and 5x LSTM-MDN ensemble on
# 1%, 3%, 10% and 30% of the training rollouts (array tasks 0-7). Full data
# (100%) uses the existing lstm_mdrnn and ensemble5_lstm_mdrnn.
# --match_steps keeps the number of gradient steps equal to full-data training.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp1_data_size
export WANDB_JOB_TYPE=train
FRACS=(0.01 0.03 0.1 0.3 0.01 0.03 0.1 0.3)
KINDS=(single single single single ensemble ensemble ensemble ensemble)
F=${FRACS[$SLURM_ARRAY_TASK_ID]}
KIND=${KINDS[$SLURM_ARRAY_TASK_ID]}

if [[ "$KIND" == "single" ]]; then
    export WANDB_NAME=lstm_mdrnn_frac${F}-${SLURM_JOB_ID}
    python -m train.train_lstm_mdrnn --logdir exp_dir --data_fraction "$F" --match_steps --tag "_frac${F}"
else
    export WANDB_NAME=ensemble5_lstm_mdrnn_frac${F}-${SLURM_JOB_ID}
    python -m train.train_ensemble --logdir exp_dir --base lstm_mdrnn --ensemble_size 5 \
        --data_fraction "$F" --match_steps --tag "_frac${F}"
fi
