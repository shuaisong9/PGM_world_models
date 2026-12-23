#!/bin/bash
#SBATCH --job-name=4_train_controller_memory
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn

# source ~/scratch/envs/pgm-env/bin/activate
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"
python -c "import sys, torch, pygame; print('python env:', sys.prefix); print('pygame from:', pygame.__file__)"

MEMORY=${MEMORY:-original}   # original = exp_dir/mdrnn; otherwise a folder in exp_dir/memory/

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=controller
export WANDB_NAME=controller_${MEMORY}-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=controller

xvfb-run -a -s "-screen 0 1400x900x24" python -m train.traincontroller_memory --logdir exp_dir_kvae_joint_k8_long \
    --memory "$MEMORY" --n-samples 4 --pop-size 4 --target-return 950 --max-workers 8