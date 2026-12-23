#!/bin/bash
# Submit all 7 experiments. Training jobs run in parallel; each evaluation
# waits for its own training job(s) with --dependency=afterok.
# Usage: bash submit_experiments.sh            (all)
#        bash submit_experiments.sh 2 3 6      (only experiments 2, 3 and 6)
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p log
WHICH=${*:-1 2 3 4 5 6 7}
sub() { sbatch --parsable "${@:1:$#-1}" "scripts/slurm/${@: -1}"; }

for e in $WHICH; do
  case $e in
    1) t=$(sub exp1_train.sh); v=$(sub --dependency=afterok:$t exp1_eval.sh); echo "exp1: train $t (array) -> eval $v" ;;
    2) t=$(sub exp2_train.sh); v=$(sub --dependency=afterok:$t exp2_eval.sh); echo "exp2: train $t (array) -> eval $v" ;;
    3) t=$(sub exp3_train.sh); v=$(sub --dependency=afterok:$t exp3_eval.sh); echo "exp3: train $t -> eval $v" ;;
    4) v=$(sub exp4_eval.sh); echo "exp4: eval $v" ;;
    5) v=$(sub exp5_lgssm.sh); echo "exp5: fit+eval $v" ;;
    6) v=$(sub exp6_eval.sh); echo "exp6: eval $v" ;;
    7) t=$(sub exp7_collect.sh); v=$(sub --dependency=afterok:$t exp7_eval.sh); echo "exp7: collect $t -> eval $v" ;;
    *) echo "unknown experiment $e" ;;
  esac
done
