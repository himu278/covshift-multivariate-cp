"""Figures 1 and 3 of the manuscript, built only from the summary CSVs written by notebooks 03, 05 and 06.

Run from the repository root:  python paper_scripts/make_figures.py
Figure 2 (example regions) is written by notebook 01 (results/exchangeable/fig_example_regions.png) and
copied to figs/ by this script when it exists.
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

# method name in the result files -> (label in the paper, colour, marker, line style)
# solid lines: shift-corrected methods; dashed lines: unweighted methods
STYLE = {
    'SCP-L2-LR': ('SCP-L2-LR', 'tab:gray', 's', '--'),
    'WCP-L2-LR': ('WCP-L2-LR', 'tab:brown', 's', '-'),
    'EU': ('EU', 'tab:pink', 'o', '--'),
    'EUc-LR': ('EUc-LR', 'tab:red', 'o', '-'),
    'OTCP': ('OTCP', 'tab:purple', 'v', '--'),
    'OTCP + WCP': ('OTCP + WCP', 'tab:purple', 'v', '-'),
    'GRCP': ('GRCP', 'tab:olive', 'P', '--'),
    'GRCP + WCP': ('GRCP + WCP', 'tab:olive', 'P', '-'),
    'Deep-LocalCov': ('Deep-LC', 'tab:cyan', '^', '--'),
    'Deep-LocalCov + WCP (ours)': ('Deep-LC + WCP (ours)', 'tab:green', '^', '-'),
    'Deep-LocalCov + EUc (ours)': ('Deep-LC + EUc (ours)', 'tab:blue', 'D', '-'),
}


def kw(m):
    lab, c, mk, ls = STYLE[m]
    return dict(color=c, marker=mk, ls=ls, ms=3, lw=1.1, label=lab)


def logaxis(a):
    """Log scale with plain tick labels (2, 3, 5 times powers of ten)."""
    a.set_yscale('log')
    a.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    a.yaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def check(df, name):
    missing = [m for m in STYLE if m not in set(df.method)]
    if missing:
        raise RuntimeError(f"{name}: methods missing from the summary: {missing}")


plt.rcParams.update({'font.size': 9})

# ---------------- Figure 1: Parkinson's (notebook 06) and synthetic scenario Het (notebook 03) ----------------
# (the result files call this scenario 'S2')
park = pd.read_csv(os.path.join(RES, "weighted_baselines", "summary_by_k.csv"))
syn = pd.read_csv(os.path.join(RES, "synthetic", "summary.csv"))
s2 = syn[syn.scenario == 'S2']
check(park, "weighted_baselines")
check(s2, "synthetic S2")

fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.6))
ax = ax.ravel()
for m in STYLE:
    p = park[park.method == m].sort_values('k')
    ax[0].plot(p.k, p.coverage, **kw(m))
    ax[1].plot(p.k, p.volume, **kw(m))
    s = s2[s2.method == m].sort_values('shift')
    ax[2].plot(s['shift'], s.coverage, **kw(m))
    ax[3].plot(s['shift'], s.cond_dev, **kw(m))
for a in (ax[0], ax[2]):
    a.axhline(90, color='k', lw=0.8, ls=':')
logaxis(ax[1])
ax[0].set_title("(a) Parkinson's: coverage (%)", fontsize=9)
ax[1].set_title("(b) Parkinson's: median area (log)", fontsize=9)
ax[2].set_title("(c) Het: coverage (%)", fontsize=9)
ax[3].set_title("(d) Het: mean $|\\gamma(x)-0.9|$ (%)", fontsize=9)
for a in ax[:2]:
    a.set_xlabel('shift intensity $k$')
for a in ax[2:]:
    a.set_xlabel('shift $c$')
for a in ax:
    a.grid(alpha=0.25, lw=0.5)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.13))
plt.tight_layout(pad=0.3, w_pad=0.8, h_pad=0.8)
fig.savefig(os.path.join(OUT, "fig_shift_curves.pdf"), bbox_inches='tight')
fig.savefig(os.path.join(OUT, "fig_shift_curves.png"), dpi=200, bbox_inches='tight')  # for README
plt.close(fig)
print("saved", os.path.join(OUT, "fig_shift_curves.pdf"))

# ---------------- Figure 3: enb and Bias (notebook 05) ----------------
oth = pd.read_csv(os.path.join(RES, "other_datasets", "summary_by_k.csv"))
names = {'enb': 'enb', 'bias': 'Bias'}
fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.4), squeeze=False)
for r, d in enumerate(['enb', 'bias']):
    o = oth[oth.dataset == d]
    check(o, f"other_datasets {d}")
    for m in STYLE:
        s = o[o.method == m].sort_values('k')
        ax[r, 0].plot(s.k, s.coverage, **kw(m))
        ax[r, 1].plot(s.k, s.volume, **kw(m))
        ax[r, 2].plot(s.k, s.WSC, **kw(m))
    ax[r, 0].axhline(90, color='k', lw=0.8, ls=':')
    logaxis(ax[r, 1])
    ax[r, 0].set_ylabel(f"{names[d]}: coverage (%)")
    ax[r, 1].set_ylabel(f"{names[d]}: median area (log)")
    ax[r, 2].set_ylabel(f"{names[d]}: WSC (%)")
for a in ax[-1]:
    a.set_xlabel('shift intensity $k$')
for a in ax.ravel():
    a.grid(alpha=0.25, lw=0.5)
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.13))
plt.tight_layout(pad=0.3)
fig.savefig(os.path.join(OUT, "fig_other_datasets.png"), dpi=300, bbox_inches='tight')
plt.close(fig)
print("saved", os.path.join(OUT, "fig_other_datasets.png"))

# ---------------- Figure 2: copied from notebook 01 ----------------
src = os.path.join(RES, "exchangeable", "fig_example_regions.png")
if os.path.exists(src):
    shutil.copy(src, os.path.join(OUT, "fig_example_regions.png"))
    print("copied", src)
