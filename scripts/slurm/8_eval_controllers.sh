#!/bin/bash
#SBATCH --job-name=8_eval_ctrl
#SBATCH --array=0-8
#SBATCH --output=log/job_8_eval_ctrl_%a_output.txt
#SBATCH --error=log/job_8_eval_ctrl_%a_error.txt
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=long

# Re-tests each saved controller on 100 fresh, fixed track seeds
# (same seeds for every memory model). One array task per memory model.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log eval_results
module load python/3.10
module load cuda/12.4.1/cudnn

# venv on local disk (keeps the shared filesystem quiet)
tar -xzf ~/scratch/envs/pgm-env.tar.gz -C "$SLURM_TMPDIR"
export VIRTUAL_ENV="$SLURM_TMPDIR/pgm-env"
export PATH="$VIRTUAL_ENV/bin:$PATH"

MEMORIES=(original lstm_mdrnn ssm_mdrnn lstm_diffusion_v2 ssm_diffusion_v2
          ensemble5_lstm_mdrnn_v2 ensemble5_lstm_diffusion
          ensemble5_ssm_diffusion ensemble5_ssm_mdrnn)
MEMORY=${MEMORIES[$SLURM_ARRAY_TASK_ID]}

xvfb-run -a python -m evaluation.eval_controllers --logdir exp_dir --memory "$MEMORY" --episodes 100
