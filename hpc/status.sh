#!/bin/bash
# How many chunks of each experiment are finished.
cd "$(dirname "$0")/.."
N_REPS="${N_REPS:-1000}"; CHUNK="${CHUNK:-10}"; TOTAL=$(( (N_REPS + CHUNK - 1) / CHUNK ))
grep -v '^#' hpc/experiments.txt | while IFS='|' read -r name nb sets; do
  name=$(echo "$name" | xargs); nb=$(echo "$nb" | xargs); sets=$(echo "$sets" | xargs)
  [ -z "$name" ] && continue
  stem=$(basename "$nb" .ipynb)
  tag="$stem$(echo "$sets" | sed -E 's/--set ([^ ]+)/__\1/g; s/ //g')"
  n=$(ls results/_chunks_done/"${tag}__n${N_REPS}__"*.done 2>/dev/null | wc -l)
  printf "%-28s %4d / %d chunks finished\n" "$name" "$n" "$TOTAL"
done
