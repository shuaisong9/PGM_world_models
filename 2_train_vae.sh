#!/bin/bash
#SBATCH --job-name=2_train_vae
#SBATCH --error=log/job_2_train_vae_error.txt
#SBATCH --output=log/job_2_train_vae_output.txt
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=vae
export WANDB_NAME=vae-${SLURM_JOB_ID}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-pipeline-default}

# copies the training set to the local temp directory
mkdir -p $SLURM_TMPDIR/datasets
cp -r datasets/carracing $SLURM_TMPDIR/datasets/

python trainvae.py --logdir exp_dir --batch-size 256
