#!/bin/bash
#SBATCH --job-name=exp9_eval
#SBATCH --output=log/job_exp9_eval_output.txt
#SBATCH --error=log/job_exp9_eval_error.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --partition=long

# Experiment 9 evaluation: pixel RSSMs, the E8 KVAE (joint_k8_long), the original MDN-RNN, LSTM-MDN,
# both latent RSSMs (rssm, rssm_long) and copy-last, on the same 51-frame test sequences.
# -> eval_results/exp9_rssm/{metrics.csv, horizon.csv, exp9_rssm.png}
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
export WANDB_JOB_TYPE=eval
python -m experiments.exp9_rssm --logdir exp_dir --eval
