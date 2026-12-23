#!/bin/bash
#SBATCH --job-name=exp7_collect
#SBATCH --error=log/job_%x_error.txt
#SBATCH --output=log/job_%x_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

# Experiment 7 (out-of-distribution), step 1: collect rollouts with a trained controller.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_RUN_GROUP=exp7_ood
export WANDB_JOB_TYPE=collect
MEMORY=${MEMORY:-original}   # whose controller drives: exp_dir/ctrl_<MEMORY>/best.tar
export WANDB_MODE=disabled
xvfb-run -a -s "-screen 0 1400x900x24" python -m experiments.exp7_collect_ood --logdir exp_dir \
    --memory "$MEMORY" --rollouts 20 --out_dir datasets/carracing_ood
