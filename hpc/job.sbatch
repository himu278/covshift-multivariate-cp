#!/bin/bash
# One array task = one chunk of replications of one experiment.
# Usage (submit.sh does this for every experiment):
#   sbatch --array=0-99 hpc/job.sbatch notebooks/06_weighted_baselines.ipynb ""
#
# >>> Fill in the two lines marked FILL IN with the values GSU Research Computing gives you. <<<
#SBATCH --job-name=cp1000
#SBATCH --partition=FILL_IN_PARTITION
#SBATCH --account=FILL_IN_ACCOUNT_OR_DELETE_THIS_LINE
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/cpenv/bin/activate"          # the Python environment made in HPC_GUIDE.md, step 3

NB="$1"
SETS="${2:-}"
N_REPS="${N_REPS:-1000}"
CHUNK="${CHUNK:-10}"
START=$(( SLURM_ARRAY_TASK_ID * CHUNK ))
END=$(( START + CHUNK ))

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# shellcheck disable=SC2086
python scripts/run_notebook.py "$NB" --n-reps "$N_REPS" --mode chunk --start "$START" --end "$END" $SETS
