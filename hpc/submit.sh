#!/bin/bash
# Submit every experiment in hpc/experiments.txt as one job array (default: 1000 replications, 10 per task).
#   bash hpc/submit.sh                      # all experiments
#   bash hpc/submit.sh weighted_baselines   # only the experiments named
# Finished chunks are skipped automatically, so this can be run again after a failure.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
N_REPS="${N_REPS:-1000}"
CHUNK="${CHUNK:-10}"
LAST=$(( (N_REPS + CHUNK - 1) / CHUNK - 1 ))
grep -v '^#' hpc/experiments.txt | while IFS='|' read -r name nb sets; do
  name=$(echo "$name" | xargs); nb=$(echo "$nb" | xargs); sets=$(echo "$sets" | xargs)
  [ -z "$name" ] && continue
  if [ "$#" -gt 0 ] && [[ ! " $* " =~ " $name " ]]; then continue; fi
  echo "submitting $name ($nb $sets): array 0-$LAST"
  sbatch --job-name="cp_$name" --array="0-$LAST" --export=ALL,N_REPS="$N_REPS",CHUNK="$CHUNK" \
         hpc/job.sbatch "$nb" "$sets"
done
