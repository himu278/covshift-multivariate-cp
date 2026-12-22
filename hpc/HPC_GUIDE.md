# Rerunning all experiments with 1000 replications on an HPC cluster (SLURM)

Every experiment of the paper is rerun with 1000 replications instead of 20. The 1000 replications of an
experiment are split into 100 chunks of 10; each chunk is one task of a SLURM job array, so many chunks
run at the same time. Replication r always uses its own seed, so it gives the same result whichever chunk
it runs in (replications 0–19 reproduce the earlier 20-replication runs: exactly for the methods without a
network; network training is not bit-reproducible from one machine to another, so there single replications
can differ). When all chunks are finished,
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

(The repository is private: GitHub asks for your username and a personal access token.)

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

## The 2000-replication run (December 2026)

`hpc/rerun.sh` does the whole run in six steps. On the cluster, from the repository folder, one line at a time:

| Step | Command | What it does |
|---|---|---|
| 1 | `bash hpc/rerun.sh prepare` | copies the 1000-replication results to `backup_1000/results`; moves the earlier chunk folders and logs to `backup_1000/` (chunks 0–99 of the new run have the same folder names); checks `hpc/job.sbatch`, the data files and the Python environment |
| 2 | `bash hpc/rerun.sh test` | submits replications 0–9 of every experiment (14 jobs) |
| 3 | `bash hpc/rerun.sh check` | when they have finished: compares them with the 1000-replication results (`scripts/check_rerun.py`). The last line is the verdict; the output is kept in `logs/check_rerun.txt` |
| 4 | `bash hpc/rerun.sh submit` | submits every chunk that is not finished (14 arrays of up to 200 tasks) |
| 5 | `bash hpc/rerun.sh status` | finished chunks per experiment, tasks in the queue, log files with an error. If tasks failed, or the scheduler did not accept all arrays, step 4 again submits only what is missing |
| 6 | `bash hpc/rerun.sh collect` | combines the chunks, remakes summaries and figures, writes `results/versions.txt` and packs `results_2000.zip` |

Two shortcuts: `bash hpc/rerun.sh start` does steps 1 and 2; `bash hpc/rerun.sh go` does step 3 and, if its
verdict is OK, step 4.

What step 3 checks. Numbers that do not involve the network (the methods with a linear mean, effective sample
sizes, shares of unbounded regions) must be identical to the 1000-replication run, replication by replication:
the splits and all random numbers are then the same as before. Numbers that involve the network are only
reported, because training is not bit-reproducible from one machine to another. The rows added for this run are
checked for internal consistency.

What is new in the result files (the earlier rows and columns are unchanged; every random number of an added
row comes from a generator of its own, `cpshift.extra_rng`):

- `Deep-LocalCov + WCP, randomized` (and `..., oracle r`): the randomized weighted quantile
  (`cpshift.weighted_quantile_rand`), whose coverage is exactly the nominal level with the true weights;
  columns `bag_level` (mean of F_E(Q_E), the exact level of the weighted quantile), `cov_finite`, `pct_empty`;
- `Deep-LocalCov + WCP-max` in the runs of notebooks 03–07 (max-weight calibration, as in notebooks 09 and 10);
- `Deep-LocalCov + EUc, patient resampling` and `..., unit weights` in notebook 07 (same networks and splits as
  the other rows of that notebook), and the unit-weight version in notebook 09;
- notebooks 09 and 10: `Deep-LocalCov + WCP, quadratic ratio`, `Deep-LocalCov + EUc, quadratic ratio`
  (logistic ratio with squared inputs), `Deep-LocalCov + EUc, oracle r`; columns `ess_cal_quad`,
  `ess_cal_oracle`, `lrt_stat` (deviance of the log-linear ratio model against the model with squares, `lrt_df`
  degrees of freedom); columns `dks_mc`, `dhet_mc`, `dhet_mc_split`, `loss_pop`, `tau_mc`, `EP_delta`,
  `EQ_delta` (the heterogeneity term by Monte Carlo, `experiment.heterogeneity_mc`);
- `ess_cal` in notebooks 03–06, `ess_cal_oracle` in notebook 03, `cap_removed` (share of the test mass removed
  by the cap) in the runs with capped weights.

File sizes. The columns that describe a replication and setting, not a method (`lrt_stat`, `ess_cal_quad`,
`ess_cal_oracle`, `dks_mc`, ..., `EQ_delta`), are filled in the row of `Deep-LocalCov` only, and the combined
files are written with 10 significant digits (`hpc.load`). Without this the largest combined file
(`extra_simulations/results_all_reps.csv`) would exceed the 100 MB that GitHub accepts for one file; with it,
it is about 70–80 MB (GitHub shows a warning above 50 MB and accepts the file).

Notes. The number of replications and the chunk size are `N_REPS` (2000) and `CHUNK` (10) in `hpc/rerun.sh`.
`hpc/job.sbatch` on the cluster is the file with the partition, the account and the environment of that
cluster: do not replace it when the other files are updated. The commands that run in the terminal
(`check`, `collect`) take the Python environment from `hpc/env.sh`. `reports/journal/make_tables.py` takes
the number of replications from the result files and requires it to be the same in every experiment.
Notebook 09 also runs the random patient design (`patient:random`).
