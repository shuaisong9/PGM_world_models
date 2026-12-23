#!/bin/bash
#SBATCH --job-name=5_test_controller
#SBATCH --error=log/job_5_test_controller_error.txt
#SBATCH --output=log/job_5_test_controller_output.txt
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

xvfb-run -a -s "-screen 0 1400x900x24" \
    python -m evaluation.test_controller --logdir exp_dir
