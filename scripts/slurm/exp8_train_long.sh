#!/bin/bash
#SBATCH --job-name=exp8_kvae_long
#SBATCH --array=0-3
#SBATCH --output=log/job_exp8_long_%a_output.txt
#SBATCH --error=log/job_exp8_long_%a_error.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=long

# Experiment 8, longer training of ALL four variants (same budget for a fair comparison):
# trains from scratch (from the World Models VAE) for 100 epochs x 500 steps, scored on fixed validation batches.
# Saved to exp_dir/kvae/<variant>_long/, the 30-epoch runs are kept.
#   0 frozen_k1   1 frozen_k8   2 joint_k1   3 joint_k8 (= KVAE)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"

VARIANTS=(frozen_k1 frozen_k8 joint_k1 joint_k8)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp8_kvae
export WANDB_JOB_TYPE=train
export WANDB_NAME=exp8_kvae_${V}_long-${SLURM_JOB_ID}
python -m experiments.exp8_kvae --logdir exp_dir --variant "$V" --train --epochs 100 --steps_per_epoch 500 --tag _long
