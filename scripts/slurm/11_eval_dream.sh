#!/bin/bash
#SBATCH --job-name=11_eval_dream
#SBATCH --array=0-3
#SBATCH --output=log/job_11_eval_dream_%a_output.txt
#SBATCH --error=log/job_11_eval_dream_%a_error.txt
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --partition=long

# Dream step 3: test each dream-trained controller in the REAL game,
# on the same 100 track seeds as the real-trained controllers (8_eval_controllers.sh).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p log eval_results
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
xvfb-run -a python -m evaluation.eval_controllers --logdir "$LOGDIR" --memory "$MEMORY" --ctrl_name "$NAME" --episodes 100
