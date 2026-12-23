#!/bin/bash
#SBATCH --job-name=10_ctrl_dream
#SBATCH --array=0-3
#SBATCH --output=log/job_10_ctrl_dream_%a_output.txt
#SBATCH --error=log/job_10_ctrl_dream_%a_error.txt
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --partition=long
#SBATCH --requeue

# Dream step 2: CMA-ES controller trained only inside the memory model's dream.
# Resumes from ctrl_<name>/best.tar if the job is preempted and requeued.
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
LOGDIRS=(exp_dir  exp_dir  exp_dir  exp_dir_kvae_joint_k8_long exp_dir exp_dir exp_dir)
MEMORIES=(original original rssm    kvae_joint_k8_long rssm_long pixel_scratch pixel_init)
TAUS=(1.0         1.15     1.0      1.0 1.0 1.0 1.0)
i=$SLURM_ARRAY_TASK_ID
LOGDIR=${LOGDIRS[$i]}; MEMORY=${MEMORIES[$i]}; TAU=${TAUS[$i]}
NAME=${MEMORY}_dream; [ "$TAU" != "1.0" ] && NAME=${NAME}_tau${TAU}
NAME=${NAME}${SUFFIX:-}          # e.g. SUFFIX=_nocap: a separate controller folder, old results kept
export WANDB_ENTITY=dionessa WANDB_PROJECT=pgm-world-models WANDB_RUN_GROUP=controller_dream
export WANDB_NAME=controller_${NAME}-${SLURM_JOB_ID}
python -m train.traincontroller_dream --logdir "$LOGDIR" --memory "$MEMORY" --tau "$TAU" --name "$NAME" \
    --max_generations "${MAXGEN:-600}"      # MAXGEN=0: no limit (until CMA-ES stops or 950)
