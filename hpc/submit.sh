#!/bin/bash
# Submit every experiment in hpc/experiments.txt as one job array (default: 5000 replications, 10 per task).
#   bash hpc/submit.sh                      # all experiments
#   bash hpc/submit.sh weighted_baselines   # only the experiments named
#   ARRAY=0 bash hpc/submit.sh              # only chunk 0 of each experiment (a test); ARRAY=0-9 also works
# Only chunks that are not finished are submitted, and an experiment that still has tasks in the queue is
# skipped. So this can be run again at any time: after a failure, or if the scheduler did not accept all jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
N_REPS="${N_REPS:-5000}"
CHUNK="${CHUNK:-10}"
LAST=$(( (N_REPS + CHUNK - 1) / CHUNK - 1 ))
LO=0; HI=$LAST
if [ -n "${ARRAY:-}" ]; then LO="${ARRAY%%-*}"; HI="${ARRAY##*-}"; fi

ranges() {   # "0 1 2 5 7 8" -> "0-2,5,7-8"
  local out="" s="" p="" i
  for i in "$@"; do
    if [ -z "$s" ]; then s=$i
    elif [ "$i" -ne $((p + 1)) ]; then
      if [ "$s" -eq "$p" ]; then out+="${out:+,}$s"; else out+="${out:+,}$s-$p"; fi
      s=$i
    fi
    p=$i
  done
  if [ -n "$s" ]; then
    if [ "$s" -eq "$p" ]; then out+="${out:+,}$s"; else out+="${out:+,}$s-$p"; fi
  fi
  echo "$out"
}

queued=$(squeue -u "${USER:-$(id -un)}" -h -o '%j' 2>/dev/null | sort -u || true)
while IFS='|' read -r name nb sets; do
  name=$(echo "$name" | xargs); nb=$(echo "$nb" | xargs); sets=$(echo "$sets" | xargs)
  [ -z "$name" ] && continue
  if [ "$#" -gt 0 ] && [[ ! " $* " =~ " $name " ]]; then continue; fi
  if echo "$queued" | grep -qx "cp_$name"; then
    echo "$name: still has tasks in the queue, not submitted again"; continue
  fi
  stem=$(basename "$nb" .ipynb)
  tag="$stem$(echo "$sets" | sed -E 's/--set ([^ ]+)/__\1/g; s/ //g')"
  todo=()
  for ((i = LO; i <= HI; i++)); do
    s=$(( i * CHUNK )); e=$(( s + CHUNK ))
    [ -f "results/_chunks_done/${tag}__n${N_REPS}__${s}_${e}.done" ] || todo+=("$i")
  done
  if [ "${#todo[@]}" -eq 0 ]; then echo "$name: all chunks finished"; continue; fi
  arr=$(ranges "${todo[@]}")
  echo "submitting $name ($nb $sets): ${#todo[@]} chunks, array $arr"
  if ! sbatch --job-name="cp_$name" --array="$arr" --export=ALL,N_REPS="$N_REPS",CHUNK="$CHUNK" \
         hpc/job.sbatch "$nb" "$sets" < /dev/null; then
    echo
    echo "!! The scheduler did not accept $name (its message is above). Nothing is lost."
    echo "!! Run the same command again later: experiments that are in the queue or finished are skipped."
    break
  fi
done < <(grep -v '^#' hpc/experiments.txt)
