#!/bin/bash
#SBATCH --job-name=6_rollout_check
#SBATCH --error=log/job_6_rollout_check_error.txt
#SBATCH --output=log/job_6_rollout_check_output.txt
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --partition=long

# Open-loop check of the trained MDN-RNN: warm up on 10 real frames, imagine 30,
# decode with the VAE, compare with real frames. One wandb run per temperature.
# Override defaults like: ROLLOUT=path/to/file.npz TEMPS="1.0" sbatch 6_rollout_check.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p log
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

export WANDB_ENTITY=dionessa
export WANDB_PROJECT=pgm-world-models
export WANDB_JOB_TYPE=rollout_check
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-pipeline-default}

# Default: last rollout in sorted order, which falls in the MDRNN test split
ROLLOUT=${ROLLOUT:-$(ls datasets/carracing/thread_*/rollout_*.npz | sort | tail -n 1)}
TEMPS=${TEMPS:-"1.0 1.15"}
echo "Rollout: $ROLLOUT"

for TAU in $TEMPS; do
    export WANDB_NAME=rollout-tau${TAU}-${SLURM_JOB_ID:-local}
    python rollout_viz.py --logdir exp_dir --rollout "$ROLLOUT" \
        --context 10 --horizon 30 --start 50 \
        --temperature "$TAU" --out "rollout_check/tau${TAU}"
done