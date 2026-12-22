# How to reproduce the results of the paper

> **Status (December 2026).** The code in `src/`, `notebooks/`, `scripts/`, `hpc/` and `paper_scripts/` is the
> version used for the revised manuscript: every experiment with 2000 replicates or splits, and new rows and
> diagnostics (randomized weighted quantile, exact level of the weighted quantile, max-weight calibration,
> logistic ratio with squared inputs and a likelihood-ratio test, Monte Carlo estimate of the heterogeneity
> term, patient resampling with and without weights). The `results/` folder still holds the earlier
> 1000-replicate run, made with the previous version of the code; the 2000-replicate results will be added
> when the paper is published. `paper_scripts/` now expects the new result columns, so it reproduces the
> revised paper only from the 2000-replicate results. To rerun: [`hpc/HPC_GUIDE.md`](hpc/HPC_GUIDE.md).

This file lists every step, in order, from an empty computer to every table, result number and figure of
the paper. Steps 1–4 set up the code and data. Step 5 runs the experiments. Steps 6–7 turn the results
into the tables, numbers and figures. If you only want to check the code, Step 4 (quick test) takes a few
minutes; Steps 6–7 run directly from the stored results in about a minute.

```
covshift-multivariate-cp/
├── src/  notebooks/  scripts/  hpc/  data/
├── results/            results of every experiment (1000 replicates/splits): summary tables, figures,
│                       and the per-replication files *_all_reps.csv.gz
└── paper_scripts/      Steps 6–7: make_tables.py and make_figures.py
```

---

## Step 1. Get the code

```bash
git clone https://github.com/himu278/covshift-multivariate-cp.git
cd covshift-multivariate-cp
```

All commands below are run from this folder.

## Step 2. Install Python and the packages

Python 3.12 was used.

```bash
python -m venv cpenv
source cpenv/bin/activate          # Windows: cpenv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` installs numpy, pandas, matplotlib, scipy, torch, ucimlrepo and openpyxl.
A GPU is optional: the network is small (2 hidden layers of 64 ReLU units) and also runs on a CPU.
For a GPU, install the CUDA build of PyTorch from https://pytorch.org.

## Step 3. Download the data into `data/`

| File | Source | Used by |
|---|---|---|
| `data/parkinsons_updrs.data` | UCI dataset 189, Parkinson's Telemonitoring (download, unzip) | notebooks 01, 02, 04, 06, 07, 08, 09, 11, 12 |
| `data/ENB2012_data.xlsx` | UCI dataset 242, Energy Efficiency | notebook 05 |
| `data/Bias_correction_ucl.csv` | UCI dataset 514, Bias Correction of Numerical Prediction Model Temperature Forecast | notebook 05 |

Notebook 05 first tries to download its two data sets with `ucimlrepo`; if that fails, it reads the
local files above. Notebooks 03 and 10 use synthetic data and need no download.

## Step 4. Quick test (a few minutes)

Open any notebook, set `QUICK = True` in its first settings cell, and run all cells; or, without Jupyter:

```bash
python scripts/run_notebook.py notebooks/06_weighted_baselines.ipynb --quick --n-reps 2
```

It must end with `[run_notebook] finished in ... s`. `QUICK = True` uses small settings only to check
that the code runs; its numbers are not the reported results.

## Step 5. Run the experiments

Each notebook is one experiment and writes its tables (`.csv`) and figures (`.png`) to its own folder
in `results/`. The code of the methods is in `src/` (see the table at the end).

**Order.** The notebooks are independent, with one exception: run notebook 04 before notebook 06,
because notebook 06 checks that its shared methods agree with notebook 04. A simple safe order is
01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 12, then 11.

| # | Notebook | What it does | Settings to run | Results folder |
|---|---|---|---|---|
| 1 | `01_exchangeable_baselines` | Parkinson's data without shift; example regions and training curve | default | `results/exchangeable/` |
| 2 | `02_covariate_shift` | Parkinson's tilting shift; resampling-scheme ablation (Gan & Liu's Algorithm 2 read literally) | default | `results/covariate_shift/` |
| 3 | `03_synthetic` | synthetic designs S1 and S2 (true conditional coverage known) | default; then again with `RATIO_CLIP = 0.99` | `results/synthetic/`, `results/synthetic_clip99/` |
| 4 | `04_benchmark_parkinsons` | original 9-method Parkinson's benchmark | default | `results/benchmark_parkinsons/` |
| 5 | `05_other_datasets` | Energy Efficiency (enb) and Bias Correction data | default | `results/other_datasets/` |
| 6 | `06_weighted_baselines` | all 11 methods on the Parkinson's tilting shift (main results) | default; then again with `RATIO_CLIP = 0.99` | `results/weighted_baselines/`, `results/weighted_baselines_clip99/` |
| 7 | `07_patient_shift` | new patients: random, age and sex splits | default (`GROUPED_CAL = True`); then again with `GROUPED_CAL = False` | `results/patient_shift_grouped/`, `results/patient_shift/` |
| 8 | `08_ratio_ablation` | density-ratio estimators (logistic, uLSIF, neural network) and weight capping | default | `results/ratio_ablation/` |
| 9 | `09_theory_checks` | variants: max-weight, cross-fitted ratio, shrunk covariance, patient resampling | default | `results/theory_checks/` |
| 10 | `10_extra_simulations` | sample size, misspecified noise and ratio, three responses | default | `results/extra_simulations/` |
| 11 | `11_compute_time` | computing time of every method (run once, on one machine) | default | `results/compute_time/` |
| 12 | `12_stronger_shift` | stronger tilting shifts (k up to 20) and weight diagnostics | default | `results/stronger_shift/` |

To change a setting such as `RATIO_CLIP` or `GROUPED_CAL`, edit the line `NAME = ...` in the
notebook's settings cell, or use `--set` (Step 5b).

**Step 5a — on a laptop (20 splits).** Run all cells of each notebook with `QUICK = False`. Each
notebook uses 20 random splits by default (`N_REPS = 20`) and takes about 1–2 hours on an RTX A2000
laptop GPU. Replications 0–19 give the same numbers as replications 0–19 of the 1000-split run.

**Step 5b — the reported results (1000 replicates/splits, on a cluster).** The paper uses 1000 random splits
per experiment. These were run on the CPU nodes of the ARCTIC high-performance computing cluster at
Georgia State University with a SLURM job array: every experiment is split into 100 chunks of 10
replications, and replication r always uses its own seed, so it gives the same result in any chunk.
The 14 runs (notebooks 01–10 and 12, including the `RATIO_CLIP` and `GROUPED_CAL` variants) are
listed in `hpc/experiments.txt`. The full guide is `hpc/HPC_GUIDE.md`; in short:

```bash
bash hpc/submit.sh          # submits 14 job arrays of 100 tasks
bash hpc/status.sh          # shows finished chunks (100 / 100 when done)
bash hpc/collect.sh         # combines the chunks and writes all summary tables and figures
```

One notebook can also be run in chunks by hand:

```bash
python scripts/run_notebook.py notebooks/06_weighted_baselines.ipynb --n-reps 1000 --mode chunk --start 0 --end 10
python scripts/run_notebook.py notebooks/06_weighted_baselines.ipynb --n-reps 1000 --mode collect
python scripts/run_notebook.py notebooks/03_synthetic.ipynb --set RATIO_CLIP=0.99 --n-reps 1000 --mode collect
```

The CPU nodes differ in hardware, so the network methods are not bit-identical replicate by replicate
across nodes; summary numbers differ by at most 0.03 coverage points. The linear methods are identical.
All results of the 1000-split run are already in `results/`, including the per-replication files
(stored compressed as `*_all_reps.csv.gz`), so **Steps 6–7 can be run directly, without Step 5**.

## Step 6. Make the tables and result numbers

```bash
python paper_scripts/make_tables.py    # reads results/, writes paper_scripts/generated/
```

It writes the body of every table (`generated/tab_*.tex`) and every result number quoted in the text
(`generated/numbers.tex`, one LaTeX macro per number), so no result in the paper is typed by hand. It stops
with an error if an experiment does not have all 1000 replications. The computing times of Table S9 (Supplementary Material) come from
`results/compute_time/` (notebook 11).

## Step 7. Make the figures

```bash
python paper_scripts/make_figures.py   # writes paper_scripts/figs/
```

Figure 1 (`fig_shift_curves.pdf`) and Figure S2 (`fig_other_datasets.png`) are drawn from the summary
tables of notebooks 03, 05 and 06; the example regions of Figure S1 (`fig_example_regions.png`) are written by notebook 01
and copied.

---

## Where each table and figure comes from

Tables and figures numbered S1, S2, … are in the Supplementary Material; the others are in the main paper.

| Paper item | Notebook | Results folder |
|---|---|---|
| Table 2, Table S1, Figure 1(c, d): synthetic S2 and S1 | 03 | `synthetic/` (capped weights: `synthetic_clip99/`) |
| Table S2: further designs (sample size, $t_3$ noise, misspecified ratio, S3) | 10 | `extra_simulations/` |
| Table 3, Figure 1(a, b): Parkinson's tilting shift, 11 methods | 06 | `weighted_baselines/` |
| Table S4: stronger shifts and weight diagnostics | 12 | `stronger_shift/` |
| Table 4: shift between patient groups | 07 | `patient_shift_grouped/` (record-level run: `patient_shift/`) |
| Table S5, Figure S2: energy-efficiency and temperature-forecast data | 05 | `other_datasets/` |
| Table S6: variants (max-weight, cross-fitted ratio, shrunk covariance, patient resampling) | 09 | `theory_checks/` |
| Table S7: density-ratio variants and capping | 08 | `ratio_ablation/` |
| Table S9: computing time | 11 | `compute_time/` |
| Table S3, Figure S1: no shift | 01 | `exchangeable/` |
| Resampling-scheme ablation (Section S6) | 02 | `covariate_shift/` |

Notebook 04 (`benchmark_parkinsons/`) is the original 9-method benchmark; notebook 06 checks that the methods it
shares with notebook 04 agree.

## Code (`src/`)

| File | Contents |
|---|---|
| `deep.py` | PyTorch network: mean and Cholesky factor of the local covariance, Gaussian negative log-likelihood loss, early stopping |
| `cpshift.py` | conformal methods (SCP-L2-LR, WCP-L2-LR, EU, EUc-LR, Deep-LC, Deep-LC + WCP, Deep-LC + EUc), density-ratio estimation, metrics (coverage, area, worst-slab coverage) |
| `otgeo.py` | optimal-transport (OTCP) and spatial-rank (GRCP) baselines, unweighted and weighted |
| `scenarios.py` | synthetic designs S1, S2 and further designs |
| `experiment.py` | shared experiment loop |
| `shiftdiag.py` | stronger shifts and diagnostics of the weights (notebook 12) |
| `timing.py` | computing-time measurements (notebook 11) |
| `hpc.py` | running a notebook in chunks of replications and combining them |

## Check: order of the responses (Deep-LC + EUc)

`scripts/order_check.py` checks the statement in Section 3.5 that Deep-LC + EUc depends on the order of the
responses when the Cholesky factor is used, while Deep-LC + WCP does not, and that the symmetric square root
removes the dependence; it also runs the correlation (ZCA-cor) whitening rule of Section 4.4
(`deep_euc(..., whitening='cor')`). It refits the network for scenario S2 with its own random draws; no table of
the paper uses it.

```
python scripts/order_check.py src 0 1000 order_check.csv
python scripts/order_check_summary.py order_check.csv
```

The run can be split into chunks (for example `0 250`, `250 500`, ...) and the summary script given all chunk files.

## Check: equivariance to linear maps of the responses (Proposition 4)

`scripts/equivariance_check.py` checks Proposition 4 of the paper without a network: it uses a known
heteroscedastic model, transforms the responses by permutations, changes of units and signs, monomial maps,
scaled rotations, lower-triangular and general maps, and reports for Deep-LC + WCP and for Deep-LC + EUc with the
three whitening rules (`cholesky`, `sym`, `cor`) the share of test points whose coverage changes. It runs in about
a minute on a laptop; its output is stored in `results/equivariance_check/summary.txt`.

```
python scripts/equivariance_check.py
```
