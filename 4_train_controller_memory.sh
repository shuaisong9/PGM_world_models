#!/bin/bash
#SBATCH --job-name=4_train_controller_memory
#SBATCH --error=log/job_4_train_controller_memory_error.txt
#SBATCH --output=log/job_4_train_controller_memory_output.txt
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

MEMORY=${MEMORY:-original}   # original = exp_dir/mdrnn; otherwise a folder in exp_dir/memory/

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=controller
export WANDB_NAME=controller_${MEMORY}-${SLURM_JOB_ID:-local}
export WANDB_RUN_GROUP=controller

xvfb-run -a -s "-screen 0 1400x900x24" python traincontroller_memory.py --logdir exp_dir \
    --memory "$MEMORY" --n-samples 4 --pop-size 4 --target-return 950 --max-workers 8