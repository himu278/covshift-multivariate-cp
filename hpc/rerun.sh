#!/bin/bash
# The 5000-replication run on the cluster, one step at a time (see HPC_GUIDE.md, last section):
#   bash hpc/rerun.sh prepare   # 1. put the 2000-replication results, chunks and logs aside; check the set-up
#   bash hpc/rerun.sh test      # 2. submit replications 0-9 of every experiment (14 jobs)
#   bash hpc/rerun.sh check     # 3. when they have finished: compare them with the 2000-replication results
#   bash hpc/rerun.sh submit    # 4. submit every chunk that is not finished
#   bash hpc/rerun.sh status    # 5. progress; if tasks failed, step 4 again submits only what is missing
#   bash hpc/rerun.sh collect   # 6. combine the chunks and pack results_5000.tar.gz
#   bash hpc/rerun.sh auto      # steps 4-5 repeated until every chunk is finished (see below)
# Two shortcuts:  bash hpc/rerun.sh start = steps 1 and 2;   bash hpc/rerun.sh go = step 3 and, if its
# verdict is OK, step 4.
set -euo pipefail
cd "$(dirname "$0")/.."
export N_REPS="${N_REPS:-5000}" CHUNK="${CHUNK:-10}"
BACKUP="${BACKUP:-backup_2000}"
me="${USER:-$(id -un)}"
in_queue() { squeue -u "$me" -h -o '%j' 2>/dev/null | grep -c '^cp_' || true; }
started() { ls results/_chunks_done/*"__n${N_REPS}__"*.done >/dev/null 2>&1; }

case "${1:-}" in
  prepare)
    if grep -q "FILL_IN" hpc/job.sbatch; then
      echo "!! hpc/job.sbatch contains the placeholders FILL_IN_...: it is not the file used for the"
      echo "!! earlier runs (partition, account, environment). Put that file back first."
      exit 1
    fi
    n=$(in_queue)
    if [ "$n" -gt 0 ]; then echo "!! $n tasks of this project are still in the queue. Wait for them (or scancel them) first."; exit 1; fi
    source hpc/env.sh
    for f in data/parkinsons_updrs.data data/ENB2012_data.xlsx data/Bias_correction_ucl.csv; do
      [ -f "$f" ] || { echo "!! missing data file $f"; exit 1; }
    done
    if started; then
      echo "The ${N_REPS}-replication run has already started (finished chunks exist): nothing is moved."
    else
      mkdir -p "$BACKUP/chunks"
      if [ ! -d "$BACKUP/results" ]; then
        tar -cf - --exclude='*_chunks' --exclude='_chunks_done' results | tar -xf - -C "$BACKUP"
        echo "copied the present results to $BACKUP/results"
      else
        echo "$BACKUP/results exists already (kept as it is)"
      fi
      # the chunk folders of the earlier run have the same names as the new ones, so they are moved away
      for d in results/*_chunks results/_chunks_done; do
        [ -d "$d" ] || continue
        if [ -e "$BACKUP/chunks/$(basename "$d")" ]; then
          echo "!! $BACKUP/chunks/$(basename "$d") exists already and $d is there again: look at both before going on"; exit 1
        fi
        mv "$d" "$BACKUP/chunks/"
        echo "moved $d to $BACKUP/chunks"
      done
      if [ -d logs ] && [ ! -e "$BACKUP/logs" ]; then mv logs "$BACKUP/logs"; echo "moved the earlier logs to $BACKUP/logs"; fi
    fi
    mkdir -p logs
    python - <<'PY'
import sys
print("python", sys.version.split()[0], "|", " ".join(f"{m} {__import__(m).__version__}" for m in ("numpy", "scipy", "pandas", "torch")))
PY
    echo "prepare: OK. Next: bash hpc/rerun.sh test"
    ;;
  test)
    [ -d "$BACKUP/results" ] || { echo "!! first: bash hpc/rerun.sh prepare"; exit 1; }
    ARRAY=0 bash hpc/submit.sh
    echo "When 'squeue -u $me' lists no job any more: bash hpc/rerun.sh check"
    ;;
  check)
    n=$(in_queue)
    if [ "$n" -gt 0 ]; then echo "$n tasks are still running or waiting. Try again when 'squeue -u $me' is empty."; exit 0; fi
    source hpc/env.sh
    mkdir -p logs
    python scripts/check_rerun.py --n-reps "$N_REPS" --chunk "$CHUNK" --ref "$BACKUP/results" 2>&1 | tee logs/check_rerun.txt
    ;;
  submit)
    [ -d "$BACKUP/results" ] || { echo "!! first: bash hpc/rerun.sh prepare"; exit 1; }
    bash hpc/submit.sh
    echo "Progress: bash hpc/rerun.sh status"
    ;;
  status)
    bash hpc/status.sh
    echo "tasks in the queue: $(in_queue)"
    bad=$(grep -l -E "Traceback|CANCELLED|TIME LIMIT|Killed|oom" logs/*.out 2>/dev/null || true)
    if [ -n "$bad" ]; then
      echo "log files with an error: $(echo "$bad" | wc -l)   (for example: $(echo "$bad" | head -3 | xargs))"
    else
      echo "log files with an error: 0"
    fi
    ;;
  collect)
    n=$(in_queue)
    if [ "$n" -gt 0 ]; then echo "!! $n tasks are still running or waiting. Collect when the queue is empty."; exit 1; fi
    if bash hpc/status.sh | awk '{ if ($2 != $4) bad = 1 } END { exit !bad }'; then
      bash hpc/status.sh
      echo "!! Not every chunk is finished: bash hpc/rerun.sh submit   (it submits only the missing chunks)"
      exit 1
    fi
    bash hpc/collect.sh
    # the per-replication files are large (GitHub accepts at most 100 MB per file): keep them compressed
    find results -maxdepth 2 -name '*all_reps*.csv' -not -path '*_chunks*' -exec gzip -f {} +
    rm -f "results_${N_REPS}.tar.gz"
    tar -czf "results_${N_REPS}.tar.gz" --exclude='*_chunks' --exclude='_chunks_done' results \
        $(ls logs/check_rerun.txt logs/collect_*.txt 2>/dev/null)
    ls -lh "results_${N_REPS}.tar.gz"
    echo "collect: OK. Download results_${N_REPS}.tar.gz"
    ;;
  auto)
    # Keep submitting until every chunk is finished: for a scheduler that does not accept all tasks at once.
    #   nohup bash hpc/rerun.sh auto > logs/auto.txt 2>&1 &
    # It stops when all chunks are finished, or when nothing was running and nothing new finished in three
    # rounds in a row (then chunks are failing: look at 'bash hpc/rerun.sh status').
    [ -d "$BACKUP/results" ] || { echo "!! first: bash hpc/rerun.sh prepare"; exit 1; }
    finished() { ls results/_chunks_done/*"__n${N_REPS}__"*.done 2>/dev/null | wc -l; }
    idle=0; last=-1
    for round in $(seq 1 "${AUTO_ROUNDS:-600}"); do
      now=$(finished); q=$(in_queue)
      echo "$(date '+%F %T') round $round: $now chunks finished, $q tasks in the queue"
      if ! bash hpc/status.sh | awk '{ if ($2 != $4) bad = 1 } END { exit !bad }'; then
        echo "auto: all chunks are finished. Next: bash hpc/rerun.sh collect"; exit 0
      fi
      if [ "$q" -eq 0 ] && [ "$now" -eq "$last" ]; then idle=$(( idle + 1 )); else idle=0; fi
      if [ "$idle" -ge 3 ]; then
        echo "auto: stopped, chunks are failing again and again. Look at: bash hpc/rerun.sh status"; exit 1
      fi
      last=$now
      bash hpc/submit.sh > logs/auto_submit_last.txt 2>&1 || true
      tail -2 logs/auto_submit_last.txt
      sleep "${AUTO_SLEEP:-900}"
    done
    ;;
  start)
    bash hpc/rerun.sh prepare
    bash hpc/rerun.sh test
    ;;
  go)
    n=$(in_queue)
    if [ "$n" -gt 0 ]; then echo "$n tasks are still running or waiting. Try again when 'squeue -u $me' is empty."; exit 0; fi
    if bash hpc/rerun.sh check; then
      bash hpc/rerun.sh submit
    else
      echo "Nothing was submitted."
    fi
    ;;
  *)
    sed -n '2,11p' "$0"
    ;;
esac
