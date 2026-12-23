#!/bin/bash
# After all jobs have finished: combine the chunks of every experiment and make the summaries,
# tables and figures from all replications (runs each notebook in collect mode).
#   bash hpc/collect.sh                     # all experiments
#   bash hpc/collect.sh weighted_baselines  # only the experiments named
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
source hpc/env.sh
N_REPS="${N_REPS:-5000}"
failed=0
while IFS='|' read -r name nb sets; do
  name=$(echo "$name" | xargs); nb=$(echo "$nb" | xargs); sets=$(echo "$sets" | xargs)
  [ -z "$name" ] && continue
  if [ "$#" -gt 0 ] && [[ ! " $* " =~ " $name " ]]; then continue; fi
  echo "=== collecting $name"
  # shellcheck disable=SC2086
  if python scripts/run_notebook.py "$nb" --n-reps "$N_REPS" --mode collect $sets > "logs/collect_$name.txt" 2>&1 < /dev/null; then
    echo "    done (log: logs/collect_$name.txt)"
  else
    echo "    FAILED: see logs/collect_$name.txt"; tail -5 "logs/collect_$name.txt"; failed=$(( failed + 1 ))
  fi
done < <(grep -v '^#' hpc/experiments.txt)
# software versions of this run, kept with the results
python - > results/versions.txt <<'PY'
import platform, sys
print("python", sys.version.split()[0], "|", platform.platform())
for m in ("numpy", "scipy", "pandas", "matplotlib", "torch"):
    try:
        print(m, __import__(m).__version__)
    except Exception as e:
        print(m, "not available:", type(e).__name__)
PY
echo "experiments that failed: $failed"
echo "Pack the results for download:"
echo "  zip -r results_${N_REPS}.zip results -x 'results/*_chunks/*' 'results/_chunks_done/*'"
[ "$failed" -eq 0 ]
