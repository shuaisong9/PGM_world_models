#!/bin/bash
#SBATCH --job-name=3_train_rssm
#SBATCH --error=log/job_3_train_rssm_error.txt
#SBATCH --output=log/job_3_train_rssm_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --partition=long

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
export WANDB_JOB_TYPE=rssm
export WANDB_NAME=rssm-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-pipeline-default}

python -m train.train_rssm --logdir exp_dir --optim adam --lr 3e-4 --clip 100 --epochs 60
