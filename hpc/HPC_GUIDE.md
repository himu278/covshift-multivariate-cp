# Rerunning all experiments with 1000 replications on an HPC cluster (SLURM)

Every experiment of the paper is rerun with 1000 replications instead of 20. The 1000 replications of an
experiment are split into 100 chunks of 10; each chunk is one task of a SLURM job array, so many chunks
run at the same time. Replication r always uses its own seed, so it gives the same result whichever chunk
it runs in (replications 0–19 reproduce the earlier 20-replication runs). When all chunks are finished,
one command combines them and remakes every summary table and figure from all 1000 replications.

Files in this folder:

| File | What it does |
|---|---|
| `experiments.txt` | the 14 experiments (notebook + options) |
| `job.sbatch` | one array task = one chunk of one experiment |
| `submit.sh` | submits all experiments (or the ones named) |
| `status.sh` | shows how many chunks of each experiment are finished |
| `collect.sh` | combines the chunks and makes all summaries, tables and figures |
| `../scripts/run_notebook.py` | runs a notebook without Jupyter, for one chunk or in collect mode |
| `../src/hpc.py` | the chunk/collect logic used by the notebooks |

The notebooks still work exactly as before in Jupyter or VS Code (20 replications by default).

## 1. Get an account and three values

From GSU Research Computing you need:

1. the **login address** of the cluster (for `ssh`),
2. the **partition** (queue) to use, and, if they use one, the **account** name,
3. confirmation that the cluster uses **SLURM** (`sbatch`). `job.sbatch` is written for SLURM.

Open `hpc/job.sbatch` and replace `FILL_IN_PARTITION` and `FILL_IN_ACCOUNT_OR_DELETE_THIS_LINE`
(delete that whole line if no account is needed). No GPU is needed: the network is small and runs on CPU.

## 2. Copy the repository and the data to the cluster

On the cluster:

```bash
git clone https://github.com/himu278/covshift-multivariate-cp.git
cd covshift-multivariate-cp
```


The data are not in Git. Copy these three files from the `data` folder on your laptop into
`covshift-multivariate-cp/data/` on the cluster (with WinSCP, MobaXterm or `scp`):

- `parkinsons_updrs.data`
- `ENB2012_data.xlsx`
- `Bias_correction_ucl.csv`

Compute nodes usually have no internet, so notebook 05 must find the last two files there.

## 3. Make the Python environment (once, on the login node)

```bash
python3 -m venv ~/cpenv            # if this fails, first run: module load python   (ask RC for the exact module name)
source ~/cpenv/bin/activate
pip install --upgrade pip
pip install numpy pandas matplotlib scipy torch openpyxl
```

## 4. Test before the big run (about 15 minutes)

```bash
source ~/cpenv/bin/activate
python scripts/run_notebook.py notebooks/06_weighted_baselines.ipynb --quick --n-reps 2 --mode chunk --start 0 --end 2
```

It must end with `[run_notebook] finished in ... s`. Then measure the real time of one replication of the
slowest experiment, on a compute node:

```bash
mkdir -p logs
sbatch --array=0-0 --export=ALL,N_REPS=1000,CHUNK=1 hpc/job.sbatch notebooks/06_weighted_baselines.ipynb ""
```

When it is finished, the last line of `logs/cp1000_<jobid>_0.out` gives the time for one replication.
A chunk has 10 replications, so it needs about 10 times that. If 10 times that is more than 24 hours,
raise `#SBATCH --time` in `job.sbatch`.

**Then delete all test output** (otherwise replication 0 would be counted twice):

```bash
rm -rf results/*_chunks results/_chunks_done logs/*
```

## 5. Submit everything

```bash
bash hpc/submit.sh
```

This submits 14 job arrays of 100 tasks each. Useful commands:

```bash
squeue -u $USER            # running and waiting tasks
bash hpc/status.sh         # finished chunks per experiment (100 each when done)
```

If some tasks fail or time out, just run `bash hpc/submit.sh` again (or `bash hpc/submit.sh <name>`):
finished chunks are skipped. A failed task's message is at the end of its `logs/*.out` file.

## 6. Collect

When `status.sh` shows 100 / 100 for every experiment:

```bash
bash hpc/collect.sh
zip -r results_1000.zip results -x 'results/*_chunks/*' 'results/_chunks_done/*'
```

`collect.sh` stops with a clear message if a replication is missing. Download `results_1000.zip`,
unzip it into the repository on your laptop (replace all), and commit. The per-chunk folders are not
committed (see `.gitignore`).
