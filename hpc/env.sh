# Python environment for the commands that are run in a terminal on the cluster (hpc/rerun.sh, hpc/collect.sh).
# Sourced, not executed. Nothing is done if `python` can already import torch. Otherwise the Python module is
# loaded and the virtual environment activated: the one made on GSU ARCTIC (/userapp/$USER/cpenv), or the one
# of HPC_GUIDE.md, step 3 ($HOME/cpenv). The batch jobs do not use this file; they activate the environment
# in hpc/job.sbatch.
if ! python -c "import torch, pandas" >/dev/null 2>&1; then
  case $- in *u*) _cp_u=1 ;; *) _cp_u=0 ;; esac
  set +u
  if type module >/dev/null 2>&1; then module load "${CP_PYTHON_MODULE:-python/3.12.7}" >/dev/null 2>&1 || true; fi
  for _cp_d in "${CP_ENV:-}" "/userapp/${USER:-x}/cpenv" "$HOME/cpenv"; do
    if [ -n "$_cp_d" ] && [ -f "$_cp_d/bin/activate" ]; then source "$_cp_d/bin/activate"; break; fi
  done
  [ "$_cp_u" = 1 ] && set -u
  unset _cp_u _cp_d
fi
if ! python -c "import torch, pandas" >/dev/null 2>&1; then
  echo "!! Python cannot import torch / pandas. Activate the environment by hand and run the command again:"
  echo "!!   module load python/3.12.7 ; source /userapp/\$USER/cpenv/bin/activate"
  return 1 2>/dev/null || exit 1
fi
