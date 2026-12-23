#!/bin/bash
#SBATCH --job-name=exp8_kvae_eval
#SBATCH --output=log/job_exp8_eval_output.txt
#SBATCH --error=log/job_exp8_eval_error.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=long

# Experiment 8 (Kalman VAE): evaluates every trained variant + VAE / MDN-RNN / copy-last baselines.
# Submit after training:  sbatch --dependency=afterok:<train_job_id> exp8_eval.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp8_kvae
export WANDB_JOB_TYPE=eval
export WANDB_NAME=exp8_kvae_eval-${SLURM_JOB_ID}
python -m experiments.exp8_kvae --logdir exp_dir --eval --tag _long   # uses the _long runs where they exist, else the 30-epoch ones
