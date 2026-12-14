"""Summarize the output of order_check.py.
Usage: python order_check_summary.py order_check.csv [more csv files from parallel chunks]"""
import sys
import pandas as pd

d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]], ignore_index=True)
main = d[d.variant.isin(['chol_orig', 'chol_swapped', 'sym_orig', 'sym_swapped'])]
print("Replicates:", d.rep.nunique())
print(main.groupby(['c', 'variant'])[['coverage', 'cond_dev', 'area']].mean().round(2))
piv = main.pivot_table(index=['rep', 'c'], columns='variant', values='coverage')
gap = (piv['chol_orig'] - piv['chol_swapped']).abs().groupby(level='c').max()
print("Largest single-replicate coverage gap between the two orders (points):")
print(gap.round(1))
flips = d[d.variant.str.endswith('disagree_frac')]
print("Share of test responses whose covered status changes (%):")
print((100 * flips.groupby(['c', 'variant'])['coverage'].mean()).round(2))
