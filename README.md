# Covariate-shift-robust conformal prediction regions for multivariate responses with a learned local-covariance score

Code and results for the paper by Umma Hafsah Himu, Taiwo Michael Ayeni and Yichuan Zhao
(Department of Mathematics and Statistics, Georgia State University).

![Coverage and region size under covariate shift](docs/fig_shift_curves.png)

> **Status (December 2026).** Code and results are those of the revised manuscript: every experiment with
> 2000 replicates or splits, with the new rows and diagnostics (randomized weighted quantile, exact level of
> the weighted quantile, max-weight calibration, logistic ratio with squared inputs and a likelihood-ratio test,
> Monte Carlo estimate of the heterogeneity term, patient resampling with and without weights).
>
> **Note (22 December 2026).** A seeding error in `run_synthetic_variants` (`src/experiment.py`) gave the
> scenario draws at shift c = 0 the same random stream as the training data. It is fixed in the code; the results
> of notebooks 09 (`results/theory_checks`) and 10 (`results/extra_simulations`) were produced before the fix and
> will be replaced after they are rerun. All other results are unaffected.
>
> **Note (23 December 2026).** The code is prepared for a run with 5000 replicates that adds further rows and
> diagnostics (coverage per patient, worst-slab coverage at equal marginal coverage, equal calibration sizes,
> a tilting shift with separate training and test patients, an oracle score, balancing weights). The files in
> `results/` are still those of the 2000-replicate run and will be replaced when the new run has finished.

A neural network estimates the conditional mean and the Cholesky factor of the conditional covariance of a
multivariate response. Its whitened residual gives an elliptical conformal region whose centre, size and
orientation change with the input. Two calibrations keep the region valid when the test inputs come from a
different distribution (covariate shift):

- **Deep-LC + WCP**: weighted conformal prediction with a density-ratio estimate;
- **Deep-LC + EUc**: the shift-corrected Euclidean-likelihood resampling calibration of Gan and Liu (2025),
  applied to the whitened residuals.

They are compared with nine other methods on synthetic data (S1, S2, S3) and on the Parkinson's telemonitoring,
energy-efficiency and temperature-forecast data, with 2000 replicates or splits per setting in the revised manuscript.

## Contents

| Folder | Contents |
|---|---|
| `src/` | the methods: network (`deep.py`), conformal methods, density ratio and metrics (`cpshift.py`), OTCP and GRCP baselines (`otgeo.py`), synthetic designs (`scenarios.py`), experiment loops (`experiment.py`), stronger shifts (`shiftdiag.py`), timing (`timing.py`), chunked runs (`hpc.py`) |
| `notebooks/` | one notebook per experiment (01–12), saved with their outputs |
| `scripts/run_notebook.py` | runs a notebook without Jupyter, also in chunks of replications |
| `hpc/` | SLURM scripts used to run the 2000 replications on a cluster |
| `results/` | all results: summary tables, figures and per-replication files (`*_all_reps.csv.gz`) |
| `paper_scripts/` | `make_tables.py` and `make_figures.py`: every table, every result number and Figure 1 of the paper and Figures S1–S2 of the Supplementary Material, computed from `results/` |
| `data/README.md` | where to download the three data sets |

**How to reproduce everything, step by step: [`REPRODUCE.md`](REPRODUCE.md).**

## License

MIT License (see [`LICENSE`](LICENSE)).
