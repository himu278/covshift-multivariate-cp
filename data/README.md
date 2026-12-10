# Data

Not stored in Git. Download the three data sets from the UCI Machine Learning Repository into this folder:

| File | Source | Used by |
|---|---|---|
| `parkinsons_updrs.data` | UCI dataset 189, Parkinson's Telemonitoring (download and unzip) | notebooks 01, 02, 04, 06, 07, 08, 09, 11, 12 |
| `ENB2012_data.xlsx` | UCI dataset 242, Energy Efficiency | notebook 05 |
| `Bias_correction_ucl.csv` | UCI dataset 514, Bias Correction of Numerical Prediction Model Temperature Forecast | notebook 05 |

Notebook 05 first tries to download its two data sets with `ucimlrepo`; if that fails, it reads the local files.
Notebooks 03 and 10 use synthetic data.
