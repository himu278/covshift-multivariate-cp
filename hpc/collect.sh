#!/bin/bash
# After all jobs have finished: combine the chunks of every experiment and make the summaries,
# tables and figures from all replications (runs each notebook in collect mode).
#   bash hpc/collect.sh                     # all experiments
#   bash hpc/collect.sh weighted_baselines  # only the experiments named
set -euo pipefail
cd "$(dirname "$0")/.."
N_REPS="${N_REPS:-1000}"
grep -v '^#' hpc/experiments.txt | while IFS='|' read -r name nb sets; do
  name=$(echo "$name" | xargs); nb=$(echo "$nb" | xargs); sets=$(echo "$sets" | xargs)
  [ -z "$name" ] && continue
  if [ "$#" -gt 0 ] && [[ ! " $* " =~ " $name " ]]; then continue; fi
  echo "=== collecting $name"
  # shellcheck disable=SC2086
  python scripts/run_notebook.py "$nb" --n-reps "$N_REPS" --mode collect $sets > "logs/collect_$name.txt" 2>&1 \
    && echo "    done (log: logs/collect_$name.txt)" \
    || { echo "    FAILED: see logs/collect_$name.txt"; tail -5 "logs/collect_$name.txt"; }
done
echo "Pack the results for download:"
echo "  zip -r results_1000.zip results -x 'results/*_chunks/*' 'results/_chunks_done/*'"
