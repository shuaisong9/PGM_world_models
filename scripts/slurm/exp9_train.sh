#!/bin/bash
#SBATCH --job-name=exp9_rssm
#SBATCH --array=0-2
#SBATCH --output=log/job_exp9_%a_output.txt
#SBATCH --error=log/job_exp9_%a_error.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=long
#SBATCH --requeue

# Experiment 9: the RSSM as in PlaNet / Dreamer (observes the frames), 50-frame sequences,
# 100 epochs x 500 steps (same budget as the E8 long runs). If preempted and requeued, it resumes
# from exp_dir/rssm_pixel/<variant>/checkpoint.tar automatically.
#   0 pixel_scratch   pixel RSSM, encoder/decoder from scratch (as published)
#   1 pixel_init      pixel RSSM, encoder/decoder from the World Models VAE
#   2 latent_long     our latent RSSM, retrained on 50-frame sequences for as long -> exp_dir/memory/rssm_long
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
export WANDB_RUN_GROUP=exp9_rssm
VARIANTS=(pixel_scratch pixel_init latent_long)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
export WANDB_JOB_TYPE=train
export WANDB_NAME=exp9_rssm_${V}-${SLURM_ARRAY_JOB_ID}
python -m experiments.exp9_rssm --logdir exp_dir --variant "$V" --train
