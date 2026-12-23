#!/bin/bash
# Submit all stages on hold; each waits for the previous one to succeed.
# Nothing runs until: scontrol release <j1>
set -euo pipefail
cd "$(dirname "$0")/../.."

dep="--kill-on-invalid-dep=yes --dependency=afterok"

j1=$(sbatch --parsable scripts/slurm/1_generate_data.sh)
j2=$(sbatch --parsable $dep:$j1 scripts/slurm/2_train_vae.sh)
j3=$(sbatch --parsable $dep:$j2 scripts/slurm/3_train_mdrnn.sh)
j4=$(sbatch --parsable $dep:$j3 scripts/slurm/4_train_controller.sh)
j5=$(sbatch --parsable $dep:$j4 scripts/slurm/5_test_controller.sh)

echo "Submitted (held): $j1 $j2 $j3 $j4 $j5"
echo "Cancel with: scancel $j1 $j2 $j3 $j4 $j5"