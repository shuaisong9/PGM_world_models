#!/bin/bash
#SBATCH --job-name=9_reward_head
#SBATCH --array=0,2,3
#SBATCH --output=log/job_9_reward_head_%a_output.txt
#SBATCH --error=log/job_9_reward_head_%a_error.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --partition=long

# Dream step 1: a small reward/done network on top of each FROZEN memory model.
# (array 1 = original with tau 1.15 reuses the original's head, so it is skipped)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn

# venv on local disk (keeps the shared filesystem quiet)
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"

# runs: logdir | memory | tau      (the memory models are only READ, never retrained)
LOGDIRS=(exp_dir  exp_dir  exp_dir  exp_dir_kvae_joint_k8_long exp_dir)
MEMORIES=(original original rssm    kvae_joint_k8_long rssm_long)
TAUS=(1.0         1.15     1.0      1.0 1.0)
i=$SLURM_ARRAY_TASK_ID
LOGDIR=${LOGDIRS[$i]}; MEMORY=${MEMORIES[$i]}; TAU=${TAUS[$i]}
export WANDB_ENTITY=dionessa WANDB_PROJECT=pgm-world-models WANDB_RUN_GROUP=dream WANDB_NAME=reward_head_$MEMORY
python -m train.train_reward_head --logdir "$LOGDIR" --memory "$MEMORY"
