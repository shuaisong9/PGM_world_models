#!/bin/bash
#SBATCH --job-name=1_generate_data
#SBATCH --error=log/job_1_generate_data_error.txt
#SBATCH --output=log/job_1_generate_data_output.txt
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=long

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
module load python/3.10
module load cuda/12.4.1/cudnn
source ~/scratch/envs/pgm-env/bin/activate

python data/generation_script.py --rollouts 10000 --rootdir datasets/carracing --threads "${SLURM_CPUS_PER_TASK:-8}"
