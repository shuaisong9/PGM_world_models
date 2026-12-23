#!/bin/bash
#SBATCH --job-name=rssm_eval
#SBATCH --output=log/job_rssm_eval_output.txt
#SBATCH --error=log/job_rssm_eval_error.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load python/3.10
module load cuda/12.4.1/cudnn
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export WANDB_ENTITY=dionessa WANDB_PROJECT=pgm-world-models

MODELS="original lstm_mdrnn ensemble5_lstm_mdrnn rssm"
WANDB_RUN_GROUP=exp7_ood       WANDB_NAME=exp7_ood_rssm-${SLURM_JOB_ID} \
  python -m experiments.exp7_ood --logdir exp_dir --models $MODELS
WANDB_RUN_GROUP=exp4_multistep WANDB_NAME=exp4_multistep_rssm-${SLURM_JOB_ID} \
  python -m experiments.exp4_multistep --logdir exp_dir --models $MODELS
