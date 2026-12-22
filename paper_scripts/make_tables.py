"""Every table and every result number of the manuscript, computed from the per-replication results.

Run from the repository root:  python paper_scripts/make_tables.py
Writes paper_scripts/generated/tab_*.tex (table bodies) and generated/numbers.tex (one macro per number,
used in the text as \\res{key}). Nothing in the manuscript's results is typed by hand.

Conventions (the same for every table):
  coverage, WSC, unbounded regions, ESS : mean over splits / replications
  area (volume)                         : median over splits of the per-split median area
  paired comparisons                    : mean of the paired differences over splits; p from a paired
                                          t-test for coverage and WSC, from a Wilcoxon signed-rank test
                                          for areas (unbounded areas count as +infinity, i.e. largest rank)
"""
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "generated")
os.makedirs(OUT, exist_ok=True)

N = {}          # key -> formatted string, written to numbers.tex


def put(key, value):
    if key in N and N[key] != value:
        raise KeyError(f"number {key} set twice with different values ({N[key]} and {value})")
    N[key] = value


def f(x, d=1):
    """Format a number with d decimals; infinity as \\infty."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if np.isinf(x):
        return "$\\infty$"
    return f"{x:.{d}f}"


def area(x):
    """Areas: no decimals from 100 on, one decimal below 100; huge values as powers of ten."""
    if np.isinf(x):
        return "$\\infty$"
    if x >= 1e5:
        return f"$10^{{{int(math.floor(math.log10(x)))}}}$"
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}"


def pval(p):
    if p < 0.001:
        return "p<0.001"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


def read(path):
    p = os.path.join(RES, path)
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        p = p + ".gz"  # per-replication files may be stored compressed (.csv.gz)
    return pd.read_csv(p)


def summ(df, keys, vol='volume_median'):
    agg = dict(coverage=('coverage', 'mean'), coverage_sd=('coverage', 'std'))
    if vol in df.columns:
        agg['area'] = (vol, 'median')
    for c in ['cond_dev', 'pct_below_80', 'pct_infinite', 'WSC', 'ess_cal', 'CEC_X', 'delta_het_bound']:
        if c in df.columns:
            agg[c] = (c, 'mean')
    return df.groupby(list(keys)).agg(**agg)


def paired(df, keys, m1, m2, metric, by='rep'):
    """Mean paired difference m1 - m2 and p-value over splits, for each value of keys (dict of filters)."""
    d = df
    for k, v in keys.items():
        d = d[d[k] == v]
    a = d[d.method == m1].set_index(by)[metric]
    b = d[d.method == m2].set_index(by)[metric]
    i = a.index.intersection(b.index)
    a, b = a.loc[i].astype(float), b.loc[i].astype(float)
    if NREPS is not None and len(i) != NREPS:
        raise RuntimeError(f"paired {m1} vs {m2} {keys}: {len(i)} splits, expected {NREPS}")
    if metric.startswith('volume'):
        a, b = a.replace(np.nan, np.inf), b.replace(np.nan, np.inf)
        diff = (a - b).replace([np.inf, -np.inf], np.nan)
        x = np.where(np.isinf(a), 1e300, a) - np.where(np.isinf(b), 1e300, b)
        p = stats.wilcoxon(x[x != 0]).pvalue if np.any(x != 0) else 1.0
        return float(np.nanmedian(diff)), float(p)
    x = a - b
    p = stats.ttest_1samp(x, 0).pvalue if x.std() > 0 else 1.0
    return float(x.mean()), float(p)


def write(name, text):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write(text)


# names in the result files -> names in the paper
LC, WCP, EUC = 'Deep-LocalCov', 'Deep-LocalCov + WCP (ours)', 'Deep-LocalCov + EUc (ours)'
BASE = ['SCP-L2-LR', 'WCP-L2-LR', 'EU', 'EUc-LR', 'OTCP', 'GRCP', LC, 'OTCP + WCP', 'GRCP + WCP']
PAPER = {LC: 'Deep-LC', WCP: 'Deep-LC + WCP', EUC: 'Deep-LC + EUc'}


def pname(m):
    return PAPER.get(m, m)


NREPS = None   # number of replications; taken from the first result file, every other file must have the same


def check_reps(df, name):
    global NREPS
    n = df.rep.nunique()
    if df.rep.min() != 0 or df.rep.max() != n - 1:
        raise RuntimeError(f"{name}: {n} replications, not numbered 0..{n - 1}")
    if NREPS is None:
        NREPS = n
    if n != NREPS:
        raise RuntimeError(f"{name}: {n} replications, expected {NREPS}")
    put("nreps", str(NREPS))


# =========================================================================================
# 1. Synthetic designs S1, S2 (notebook 03) and capped weights (notebook 03, RATIO_CLIP=0.99)
# =========================================================================================
syn = read("synthetic/results_all_reps.csv")
check_reps(syn, "synthetic")
S = summ(syn, ['scenario', 'method', 'shift'])
sync = read("synthetic_clip99/results_all_reps.csv")
check_reps(sync, "synthetic_clip99")
SC = summ(sync, ['scenario', 'method', 'shift'])
# Monte Carlo standard error of the mean coverage over replicates (S2, c = 1.5, the two proposed methods)
for m, mk in [(WCP, 'wcp'), (EUC, 'euc')]:
    v = syn[(syn['scenario'] == 'S2') & (syn['method'] == m) & (syn['shift'] == 1.5)]['coverage']
    put(f"S2.{mk}.mcse", f(v.std(ddof=1) / np.sqrt(len(v)), 2))
ORW, ORE = 'Deep-LocalCov + WCP, oracle r', 'Deep-LocalCov + EUc, oracle r'
RND, MAXW = 'Deep-LocalCov + WCP, randomized', 'Deep-LocalCov + WCP-max'   # rows added for the 2000-replication run

for sc in ['S1', 'S2']:
    rows = []
    for m in BASE + ['MID', WCP, ORW, RND, MAXW, EUC, ORE]:
        if m == 'MID':
            rows.append("\\midrule")
            continue
        lab = {ORW: "\\quad true ratio", ORE: "\\quad true ratio", RND: "\\quad randomized quantile",
               MAXW: "\\quad max weight"}.get(m, pname(m))
        a, b = S.loc[(sc, m, 0.0)], S.loc[(sc, m, 1.5)]
        rows.append(f"{lab} & {f(a.coverage, 2)} & {f(a.cond_dev, 2)} & {f(a.pct_below_80, 2)} & {area(a.area)} & "
                    f"{f(b.coverage, 2)} & {f(b.cond_dev, 2)} & {f(b.pct_below_80, 2)} & {area(b.area)} & {f(b.pct_infinite, 2)}\\\\")
    write(f"tab_{sc.lower()}.tex", "\n".join(rows) + "\n")

for sc in ['S1', 'S2']:
    s0 = S.xs((sc, 0.0), level=('scenario', 'shift'))
    s15 = S.xs((sc, 1.5), level=('scenario', 'shift'))
    allm = BASE + [WCP, EUC]
    put(f"{sc}.c0.covmin", f(s0.loc[allm, 'coverage'].min(), 1))
    put(f"{sc}.c0.covmax", f(s0.loc[allm, 'coverage'].max(), 1))
    for m in allm + [ORW, ORE]:
        key = {LC: 'lc', WCP: 'wcp', EUC: 'euc', ORW: 'wcptrue', ORE: 'euctrue'}.get(m, m.replace(' ', '').replace('+', ''))
        r = s15.loc[m]
        put(f"{sc}.{key}.cov", f(r.coverage, 1))
        put(f"{sc}.{key}.dev", f(r.cond_dev, 1))
        put(f"{sc}.{key}.below", f(r.pct_below_80, 1))
        put(f"{sc}.{key}.area", area(r.area) if r.area >= 100 else f(r.area, 1))
        put(f"{sc}.{key}.unb", f(r.pct_infinite, 1))
    unw = ['SCP-L2-LR', 'EU', 'OTCP', 'GRCP', LC]
    put(f"{sc}.unw.covmin", f(s15.loc[unw, 'coverage'].min(), 1))
    put(f"{sc}.unw.covmax", f(s15.loc[unw, 'coverage'].max(), 1))
    put(f"{sc}.unw.belowmin", f(s15.loc[unw, 'pct_below_80'].min(), 1))
    put(f"{sc}.unw.belowmax", f(s15.loc[unw, 'pct_below_80'].max(), 1))
    lin = ['SCP-L2-LR', 'WCP-L2-LR', 'EU', 'EUc-LR']
    put(f"{sc}.lin.covmin", f(s15.loc[lin, 'coverage'].min(), 1))
    put(f"{sc}.lin.covmax", f(s15.loc[lin, 'coverage'].max(), 1))
    put(f"{sc}.lin.areamin", f(s15.loc[lin, 'area'].min(), 1))
    put(f"{sc}.lin.areamax", f(s15.loc[lin, 'area'].max(), 1))
    put(f"{sc}.lin.devmin", f(s15.loc[lin, 'cond_dev'].min(), 1))
    put(f"{sc}.lin.devmax", f(s15.loc[lin, 'cond_dev'].max(), 1))
    ours = [WCP, EUC]
    put(f"{sc}.ours.areamin", f(s15.loc[ours, 'area'].min(), 1))
    put(f"{sc}.ours.areamax", f(s15.loc[ours, 'area'].max(), 1))
    put(f"{sc}.ours.devmin", f(s15.loc[ours, 'cond_dev'].min(), 1))
    put(f"{sc}.ours.devmax", f(s15.loc[ours, 'cond_dev'].max(), 1))
    # true vs estimated ratio, all shifts
    dmax = max(abs(S.loc[(sc, ORW, c), 'coverage'] - S.loc[(sc, WCP, c), 'coverage']) for c in [0.0, 0.5, 1.0, 1.5])
    dmax = max(dmax, max(abs(S.loc[(sc, ORE, c), 'coverage'] - S.loc[(sc, EUC, c), 'coverage']) for c in [0.0, 0.5, 1.0, 1.5]))
    put(f"{sc}.truevsest.max", f(dmax, 2))
    # capping at the 99% quantile
    put(f"{sc}.wcp.cov.cap99", f(SC.loc[(sc, WCP, 1.5), 'coverage'], 1))
put("S2.ratio.euc.wcp", f(S.loc[('S2', 'EUc-LR', 1.5), 'area'] / S.loc[('S2', WCP, 1.5), 'area'], 1))
put("S2.ratio.euc.euc", f(S.loc[('S2', 'EUc-LR', 1.5), 'area'] / S.loc[('S2', EUC, 1.5), 'area'], 1))
put("S2.ratio.grcpw.wcp", f(S.loc[('S2', 'GRCP + WCP', 1.5), 'area'] / S.loc[('S2', WCP, 1.5), 'area'], 1))
put("S2.ratio.eu.wcp", f(S.loc[('S2', 'EU', 1.5), 'area'] / S.loc[('S2', WCP, 1.5), 'area'], 1))
put("S2.unb.max", f(max(S.loc[('S2', WCP, c), 'pct_infinite'] for c in [0.0, 0.5, 1.0, 1.5]), 1))

# =========================================================================================
# 2. Heterogeneity bound and further designs (notebooks 09 and 10)
# =========================================================================================
tsy = read("theory_checks/synthetic_all_reps.csv")
check_reps(tsy, "theory_checks synthetic")
TS = summ(tsy, ['scenario', 'method', 'shift'])
for sc in ['S1', 'S2']:
    lc = TS.xs((sc, LC), level=('scenario', 'method'))
    # stored delta_het_bound = 100 * 2 * E[delta(X) + delta(X')], the bound on the earlier heterogeneity term;
    # the bound of Proposition 2(b) on Delta_het = d_TV(F_P, F_Q) (Theorem 1(b)) is half of it
    put(f"{sc}.dhet.min", f(lc.delta_het_bound.min() / 2, 0))
    put(f"{sc}.dhet.max", f(lc.delta_het_bound.max() / 2, 0))
    loss = 90 - lc.coverage
    put(f"{sc}.loss.min", f(loss.min(), 1).replace('-', '$-$'))
    put(f"{sc}.loss.max", f(loss.max(), 1))
ext = read("extra_simulations/results_all_reps.csv")
check_reps(ext, "extra_simulations")
E = summ(ext, ['scenario', 'n_train', 'method', 'shift'])
put("S2.dhet.n500", f(E.loc[('S2', 500, LC, 1.5), 'delta_het_bound'] / 2, 0))
put("S2.dhet.n4000", f(E.loc[('S2', 4000, LC, 1.5), 'delta_het_bound'] / 2, 0))
# d_TV(P_X, Q_X) for X ~ N(0, 4 I_5) vs N(c (1,1,-1,-1,0), 4 I_5): Mahalanobis distance c, so 2 Phi(c/2) - 1
for cc, key in [(0.5, 'c05'), (1.0, 'c10'), (1.5, 'c15')]:
    put(f"tvx.{key}", f(100 * (2 * stats.norm.cdf(cc / 2) - 1), 1))
cols = [('S2', 500), ('S2', 4000), ('S2-t3', 1000), ('S2-quad', 1000), ('S3', 1000)]
ext_rows = [(LC, 'Deep-LC'), (WCP, 'Deep-LC + WCP'), ('Deep-LocalCov + WCP, oracle r', '\\quad Deep-LC + WCP, true ratio'),
            ('Deep-LocalCov + WCP-max, clipped 99%', 'max weight, capped 99\\%'), (EUC, 'Deep-LC + EUc'),
            ('Deep-LocalCov + EUc, oracle r', '\\quad Deep-LC + EUc, true ratio')]
rows = []
for m, lab in ext_rows:
    cells = [f"{f(E.loc[(sc, n, m, 1.5), 'coverage'], 1)} ({E.loc[(sc, n, m, 1.5), 'area']:.0f})" for sc, n in cols]
    rows.append(lab + " & " + " & ".join(cells) + "\\\\")
write("tab_extra.tex", "\n".join(rows) + "\n")
keymap = {('S2', 500): 'n500', ('S2', 4000): 'n4000', ('S2-t3', 1000): 't3', ('S2-quad', 1000): 'quad', ('S3', 1000): 'q3'}
for (sc, n), kk in keymap.items():
    for m, mk in [(LC, 'lc'), (WCP, 'wcp'), ('Deep-LocalCov + WCP, oracle r', 'wcptrue'), (EUC, 'euc'),
                  ('Deep-LocalCov + EUc, oracle r', 'euctrue'), ('Deep-LocalCov + WCP-max, clipped 99%', 'maxcap')]:
        put(f"ext.{kk}.{mk}.cov", f(E.loc[(sc, n, m, 1.5), 'coverage'], 1))
    put(f"ext.{kk}.wcp.unb", f(E.loc[(sc, n, WCP, 1.5), 'pct_infinite'], 1))
q = [E.loc[('S2-quad', 1000, m, 1.5), 'coverage'] for m in [WCP, EUC, 'Deep-LocalCov + WCP-max, clipped 99%']]
put("ext.quad.est.min", f(min(q), 1))
put("ext.quad.est.max", f(max(q), 1))
fac = [E.loc[('S2', 500, m, 1.5), 'area'] / E.loc[('S2', 4000, m, 1.5), 'area'] for m in [LC, WCP, EUC]]
put("ext.areafac.min", f(min(fac), 1))
put("ext.areafac.max", f(max(fac), 1))

# =========================================================================================
# 3. Parkinson's data, tilting shift (notebook 06 = notebook 04 + weighted OTCP and GRCP)
# =========================================================================================
wb = read("weighted_baselines/results_all_reps.csv")
check_reps(wb, "weighted_baselines")
P = summ(wb, ['method', 'k'])
rows = []
for m in BASE + ['MID', WCP, RND, MAXW, EUC]:
    if m == 'MID':
        rows.append("\\midrule")
        continue
    cells = []
    for k in [0, 4, 7]:
        r = P.loc[(m, k)]
        cells += [f(r.coverage, 2), area(r.area), f(r.WSC, 1)]
    rows.append({RND: "\\quad randomized quantile", MAXW: "\\quad max weight"}.get(m, pname(m)) + " & " + " & ".join(cells) + "\\\\")
write("tab_park.tex", "\n".join(rows) + "\n")
allp = BASE + [WCP, EUC]
for k in [0, 7]:
    # standard deviation over splits for every row shown in Table 3
    sd = P.xs(k, level='k').loc[allp + [RND, MAXW], 'coverage_sd']
    put(f"park.k{k}.sdmin", f(sd.min(), 1))
    put(f"park.k{k}.sdmax", f(sd.max(), 1))
for m in allp:
    key = {LC: 'lc', WCP: 'wcp', EUC: 'euc'}.get(m, m.replace(' ', '').replace('+', ''))
    for k in [0, 4, 7]:
        r = P.loc[(m, k)]
        put(f"park.{key}.k{k}.cov", f(r.coverage, 1))
        put(f"park.{key}.k{k}.covtwo", f(r.coverage, 2))
        put(f"park.{key}.k{k}.area", area(r.area))
        put(f"park.{key}.k{k}.wsc", f(r.WSC, 1))
        put(f"park.{key}.k{k}.unb", f(r.pct_infinite, 1))
    put(f"park.{key}.covmin", f(P.xs(m, level='method').coverage.min(), 1))
r7 = [P.loc[(m, 7), 'area'] / P.loc[('EUc-LR', 7), 'area'] - 1 for m in [WCP, EUC]]
put("park.k7.larger.min", f(100 * min(r7), 0))
put("park.k7.larger.max", f(100 * max(r7), 0))
# paired comparisons at k = 7
PK7 = []
for m1, k1 in [(WCP, 'wcp'), (EUC, 'euc')]:
    for m2, k2 in [('OTCP + WCP', 'otcpw'), ('GRCP + WCP', 'grcpw')]:
        for met, km in [('coverage', 'cov'), ('WSC', 'wsc'), ('volume_median', 'area')]:
            d, p = paired(wb, {'k': 7}, m1, m2, met)
            put(f"pk7.{k1}.{k2}.{km}", f(d, 1) if met != 'volume_median' else f"{d:.0f}")
            put(f"pk7.{k1}.{k2}.{km}.p", pval(p))
            PK7.append(p)

put("pk7.pmax", pval(max(PK7)))
# exchangeable comparison (notebook 01) -> appendix table
ex = read("exchangeable/results_all_reps.csv")
check_reps(ex, "exchangeable")
order = [('EU', 'EU'), ('EU-LR', 'EU-LR'), ('SCP-L2-LR', 'SCP-L2-LR'), ('SCP-M-LR', 'SCP-M-LR'),
         ('Deep-GlobalCov (ablation)', 'Deep-GlobalCov'), ('Deep-LocalCov (Braun et al.)', 'Deep-LC')]
rows = []
for m, lab in order:
    d = ex[ex.method == m]
    rows.append(f"{lab} & {d.coverage.mean():.2f}\\,$\\pm$\\,{d.coverage.std():.2f} & {d.volume.mean():.1f}\\,$\\pm$\\,{d.volume.std():.1f}"
                f" & {d.WSC.mean():.2f}\\,$\\pm$\\,{d.WSC.std():.2f} & {d.CEC_X.mean():.1f}\\,$\\pm$\\,{d.CEC_X.std():.1f}\\\\")
write("tab_exch.tex", "\n".join(rows) + "\n")
for (m1, m2, met, key) in [('Deep-LocalCov (Braun et al.)', 'EU', 'WSC', 'ex.lc.eu.wsc'),
                           ('Deep-LocalCov (Braun et al.)', 'Deep-GlobalCov (ablation)', 'CEC_X', 'ex.lc.glob.cec')]:
    d, p = paired(ex, {}, m1, m2, met)
    put(key, f(d, 2).replace('-', '$-$'))
    put(key + ".p", pval(p))

# =========================================================================================
# 4. Stronger shifts and diagnostics (notebook 12)
# =========================================================================================
dg = read("stronger_shift/diag_all_reps.csv")
check_reps(dg, "stronger_shift")
D = summ(dg, ['method', 'k'])
D2 = dg.groupby(['method', 'k']).agg(level=('level', 'mean'), p_max=('p_max', 'mean'), cov_no_inf=('cov_no_inf', 'mean'))
smp = read("stronger_shift/sampling_diagnostics.csv").set_index('k')
ks = [7, 10, 15, 20]
srows = [('SCP-L2-LR', 'SCP-L2-LR'), ('WCP-L2-LR', 'WCP-L2-LR'), ('EUc-LR', 'EUc-LR'), ('Deep-LC', 'Deep-LC'), ('MID', ''),
         ('Deep-LC + WCP', 'Deep-LC + WCP'), ('Deep-LC + WCP, oracle r', '\\quad sampling-tilt ratio'),
         ('Deep-LC + EUc', 'Deep-LC + EUc'), ('Deep-LC + EUc, oracle r', '\\quad sampling-tilt ratio'), ('MID', '')]
rows = []
for m, lab in srows:
    if m == 'MID':
        rows.append("\\midrule")
        continue
    rows.append(lab + " & " + " & ".join(f"{f(D.loc[(m, k), 'coverage'], 1)} ({D.loc[(m, k), 'area']:.0f})" for k in ks) + "\\\\")
rows.append("Realized level, WCP & " + " & ".join(f(100 * D2.loc[('Deep-LC + WCP', k), 'level'] if D2.loc[('Deep-LC + WCP', k), 'level'] <= 1 else D2.loc[('Deep-LC + WCP', k), 'level'], 1) for k in ks) + "\\\\")
rows.append("Unbounded regions, WCP & " + " & ".join(f(D.loc[('Deep-LC + WCP', k), 'pct_infinite'], 1) for k in ks) + "\\\\")
rows.append("ESS of the weights & " + " & ".join(f"{D.loc[('Deep-LC + WCP', k), 'ess_cal']:.0f}" for k in ks) + "\\\\")
rows.append("Draw among 1000 most tilted & " + " & ".join(f"{smp.loc[k, 'top_m_share']:.2f}" for k in ks) + "\\\\")
rows.append("Overlap of two draws & " + " & ".join(f"{smp.loc[k, 'overlap']:.2f}" for k in ks) + "\\\\")
write("tab_strong.tex", "\n".join(rows) + "\n")


def lev(k, m='Deep-LC + WCP'):
    v = D2.loc[(m, k), 'level']
    return 100 * v if v <= 1 else v


for k in [0, 7, 10, 15, 20]:
    for m, key in [('Deep-LC', 'lc'), ('Deep-LC + WCP', 'wcp'), ('Deep-LC + EUc', 'euc'), ('SCP-L2-LR', 'SCPL2LR'),
                   ('WCP-L2-LR', 'WCPL2LR'), ('EUc-LR', 'EUcLR'), ('Deep-LC + WCP, oracle r', 'wcporacle'),
                   ('Deep-LC + EUc, oracle r', 'eucoracle')]:
        put(f"str.{key}.k{k}.cov", f(D.loc[(m, k), 'coverage'], 1))
        put(f"str.{key}.k{k}.area", f"{D.loc[(m, k), 'area']:.0f}")
        put(f"str.{key}.k{k}.sd", f(D.loc[(m, k), 'coverage_sd'], 1))
        put(f"str.{key}.k{k}.unb", f(D.loc[(m, k), 'pct_infinite'], 1))
        if not np.isnan(D.loc[(m, k), 'ess_cal']):
            put(f"str.{key}.k{k}.ess", f"{D.loc[(m, k), 'ess_cal']:.1f}" if D.loc[(m, k), 'ess_cal'] < 10 else f"{D.loc[(m, k), 'ess_cal']:.0f}")
    put(f"str.level.k{k}", f(lev(k), 1))
    put(f"str.pmax.k{k}", f"{D2.loc[('Deep-LC + WCP', k), 'p_max']:.3f}")
    put(f"str.covnoinf.k{k}", f(100 * D2.loc[('Deep-LC + WCP', k), 'cov_no_inf'] if D2.loc[('Deep-LC + WCP', k), 'cov_no_inf'] <= 1 else D2.loc[('Deep-LC + WCP', k), 'cov_no_inf'], 1))
    put(f"str.top.k{k}", f"{smp.loc[k, 'top_m_share']:.2f}")
    put(f"str.overlap.k{k}", f"{100 * smp.loc[k, 'overlap']:.0f}")
over = D.loc[('Deep-LC + WCP', 7), 'coverage'] - 90
put("str.over.k7", f(over, 1))
put("str.levexcess.k7", f(lev(7) - 90, 1))
covinf = float(N["str.covnoinf.k7"])
put("str.unbpart.k7", f(D.loc[('Deep-LC + WCP', 7), 'coverage'] - covinf, 1))
put("str.rest.k7", f(over - (lev(7) - 90) - (D.loc[('Deep-LC + WCP', 7), 'coverage'] - covinf), 1))
ours_cov = [D.loc[(m, k), 'coverage'] for m in ['Deep-LC + WCP', 'Deep-LC + EUc'] for k in ks]
put("str.ours.covmin", f(min(ours_cov), 1))
put("str.ours.covmax", f(max(ours_cov), 1))
sds = [D.loc[(m, k), 'coverage_sd'] for m in ['Deep-LC + WCP', 'Deep-LC + EUc'] for k in [7, 20]]
eucl = [D.loc[('EUc-LR', k), 'coverage'] for k in ks]
put("str.EUcLR.covmin", f(min(eucl), 1))
put("str.EUcLR.covmax", f(max(eucl), 1))
for m, key in [('Deep-LC + WCP', 'wcp'), ('Deep-LC + EUc', 'euc')]:
    for k in [7, 20]:
        put(f"str.{key}.sd.k{k}", f(D.loc[(m, k), 'coverage_sd'], 1))

# =========================================================================================
# 5. Patient shifts (notebook 07; grouped and record-level calibration)
# =========================================================================================
pg = read("patient_shift_grouped/results_all_reps.csv")
check_reps(pg, "patient_shift_grouped")
pr = read("patient_shift/results_all_reps.csv")
check_reps(pr, "patient_shift")
G = summ(pg, ['design', 'method'])
R = summ(pr, ['design', 'method'])
rows = []
PRS, PRU = 'Deep-LocalCov + EUc, patient resampling', 'Deep-LocalCov + EUc, patient resampling, unit weights'
for m in BASE + ['MID', WCP, RND, MAXW, EUC, PRS, PRU]:
    if m == 'MID':
        rows.append("\\midrule")
        continue
    cells = []
    for dsg in ['random', 'age', 'sex']:
        r = G.loc[(dsg, m)]
        cells += [f(r.coverage, 2), area(r.area)]
    lab = {RND: "\\quad randomized quantile", MAXW: "\\quad max weight", PRS: "\\quad patient resampling",
           PRU: "\\quad patient resampling, unit weights"}.get(m, pname(m))
    rows.append(lab + " & " + " & ".join(cells) + "\\\\")
rows.append("\\midrule")
rows.append("ESS & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{G.loc[(d, WCP), 'ess_cal']:.1f}}}" if G.loc[(d, WCP), 'ess_cal'] < 100
                                  else f"\\multicolumn{{2}}{{c}}{{{G.loc[(d, WCP), 'ess_cal']:.0f}}}" for d in ['random', 'age', 'sex']) + "\\\\")
write("tab_patients.tex", "\n".join(rows) + "\n")
put("pat.sdmin", f(pg.groupby(['design', 'method']).coverage.std().min(), 0))
put("pat.sdmax", f(pg.groupby(['design', 'method']).coverage.std().max(), 0))
POT = []
for dsg in ['random', 'age', 'sex']:
    for m in BASE + [WCP, EUC]:
        key = {LC: 'lc', WCP: 'wcp', EUC: 'euc'}.get(m, m.replace(' ', '').replace('+', ''))
        put(f"pat.{dsg}.{key}.cov", f(G.loc[(dsg, m), 'coverage'], 1))
        put(f"pat.{dsg}.{key}.area", area(G.loc[(dsg, m), 'area']))
        put(f"pat.{dsg}.{key}.unb", f(G.loc[(dsg, m), 'pct_infinite'], 1))
        put(f"rec.{dsg}.{key}.cov", f(R.loc[(dsg, m), 'coverage'], 1))
    put(f"pat.{dsg}.ess", f(G.loc[(dsg, WCP), 'ess_cal'], 1) if G.loc[(dsg, WCP), 'ess_cal'] < 100 else f"{G.loc[(dsg, WCP), 'ess_cal']:.0f}")
    d, p = paired(pg, {'design': dsg}, WCP, 'OTCP + WCP', 'coverage')
    put(f"pat.{dsg}.wcp.otcpw", f(d, 1))
    put(f"pat.{dsg}.wcp.otcpw.p", pval(p))
    POT.append(p)
    d, p = paired(pg, {'design': dsg}, WCP, LC, 'coverage')
    put(f"pat.{dsg}.wcp.lc", f(d, 2).replace('-', '$-$'))
    put(f"pat.{dsg}.wcp.lc.p", pval(p))
    # 95% confidence interval of the mean paired difference (normal approximation)
    xa = pg[(pg.design == dsg) & (pg.method == WCP)].set_index('rep')['coverage'].astype(float)
    xb = pg[(pg.design == dsg) & (pg.method == LC)].set_index('rep')['coverage'].astype(float)
    xd = (xa - xb.loc[xa.index]).to_numpy()
    hw = 1.96 * xd.std(ddof=1) / np.sqrt(len(xd))
    put(f"pat.{dsg}.wcp.lc.lo", f(xd.mean() - hw, 2).replace('-', '$-$'))
    put(f"pat.{dsg}.wcp.lc.hi", f(xd.mean() + hw, 2).replace('-', '$-$'))
put("pat.wcp.otcpw.pmax", pval(max(POT)))
put("pat.sex.ratio.euc.lc", f(G.loc[('sex', EUC), 'area'] / G.loc[('sex', LC), 'area'], 1))
others = [m for m in BASE + [EUC] if m != LC]
put("rec.random.others.min", f(R.xs('random', level='design').loc[others, 'coverage'].min(), 1))
put("rec.random.others.max", f(R.xs('random', level='design').loc[others, 'coverage'].max(), 1))
weighted = ['WCP-L2-LR', 'OTCP + WCP', 'GRCP + WCP', WCP]
put("pat.sex.unb.min", f(G.xs('sex', level='design').loc[weighted, 'pct_infinite'].min(), 0))
put("pat.sex.unb.max", f(G.xs('sex', level='design').loc[weighted, 'pct_infinite'].max(), 0))
eucl = G.xs('EUc-LR', level='method').coverage
put("pat.euclr.min", f(eucl.min(), 1))
put("pat.euclr.max", f(eucl.max(), 1))
ess_sex = pg[(pg.design == 'sex') & (pg.method == WCP)].ess_cal
put("pat.sex.essmin", f(ess_sex.min(), 1))
put("pat.random.ratio.wcp.eu", f(G.loc[('random', WCP), 'area'] / G.loc[('random', 'EU'), 'area'], 1))

# =========================================================================================
# 6. Other data sets (notebook 05)
# =========================================================================================
od = read("other_datasets/results_all_reps.csv")
check_reps(od, "other_datasets")
O = summ(od, ['dataset', 'method', 'k'])
rows = []
for m in BASE + ['MID', WCP, EUC]:
    if m == 'MID':
        rows.append("\\midrule")
        continue
    a, b = O.loc[('enb', m, 6)], O.loc[('bias', m, 6)]
    rows.append(f"{pname(m)} & {f(a.coverage, 2)} & {f(a.area, 1)} & {f(b.coverage, 2)} & {f(b.area, 1)}\\\\")
write("tab_other.tex", "\n".join(rows) + "\n")
unw = ['SCP-L2-LR', 'EU', 'OTCP', 'GRCP']
for ds in ['enb', 'bias']:
    put(f"oth.{ds}.unw.covmax", f(O.xs((ds, 6), level=('dataset', 'k')).loc[unw, 'coverage'].max(), 1))
    for m in BASE + [WCP, EUC]:
        key = {LC: 'lc', WCP: 'wcp', EUC: 'euc'}.get(m, m.replace(' ', '').replace('+', ''))
        put(f"oth.{ds}.{key}.area", f(O.loc[(ds, m, 6), 'area'], 1))
        put(f"oth.{ds}.{key}.cov", f(O.loc[(ds, m, 6), 'coverage'], 1))
    net = O.xs((ds, 6), level=('dataset', 'k')).loc[[LC, WCP, EUC], 'area']
    put(f"oth.{ds}.net.areamin", f(net.min(), 1))
    put(f"oth.{ds}.net.areamax", f(net.max(), 1))
    ours = O.xs((ds, 6), level=('dataset', 'k')).loc[[WCP, EUC], 'area']
    put(f"oth.{ds}.ours.areamin", f(ours.min(), 1))
    put(f"oth.{ds}.ours.areamax", f(ours.max(), 1))

# =========================================================================================
# 7. Ablations: resampling scheme (notebook 02), density-ratio variants (notebook 08),
#    variants of the proposed methods (notebook 09)
# =========================================================================================
cs = read("covariate_shift/results_all_reps.csv")
check_reps(cs, "covariate_shift")
C = summ(cs, ['method', 'k'])
put("abl.alg2lit.cov", f(C.loc[('EUc-LR, Algorithm 2 literal', 7), 'coverage'], 1))
put("abl.alg2lit.area", f"{C.loc[('EUc-LR, Algorithm 2 literal', 7), 'area']:.0f}")
put("abl.euclr.cov", f(C.loc[('EUc-LR', 7), 'coverage'], 1))
put("abl.euclr.area", f"{C.loc[('EUc-LR', 7), 'area']:.0f}")

ra = read("ratio_ablation/results_all_reps.csv")
check_reps(ra, "ratio_ablation")
RA = summ(ra, ['setting', 'variant', 'method'])
vlab = [('logistic', 'logistic'), ('ridge10', 'ridge 10'), ('clip99', 'cap at 99\\%'), ('clip95', 'cap at 95\\%'),
        ('clipauto', 'cap if ESS $<0.1n_{\\rm tr}$'), ('ulsif', 'uLSIF'), ('mlp', 'neural network')]
rows = []
for v, lab in vlab:
    cells = []
    for st in ['tilt:7', 'patient:sex']:
        r = RA.loc[(st, v, WCP)]
        ess = r.ess_cal
        cells += [f"{f(r.coverage, 2)} / {area(r.area)}", f(r.pct_infinite, 2) if r.pct_infinite > 0 else "0",
                  f"{ess:.1f}" if ess < 100 else f"{ess:.0f}"]
    rows.append(lab + " & " + " & ".join(cells) + "\\\\")
write("tab_clip.tex", "\n".join(rows) + "\n")
for st, sk in [('tilt:7', 'tilt'), ('patient:sex', 'sex'), ('patient:age', 'age')]:
    for v, _ in vlab:
        for m, mk in [(WCP, 'wcp'), (EUC, 'euc'), ('EUc-LR', 'euclr'), (LC, 'lc')]:
            if (st, v, m) in RA.index:
                r = RA.loc[(st, v, m)]
                put(f"rat.{sk}.{v}.{mk}.cov", f(r.coverage, 1))
                put(f"rat.{sk}.{v}.{mk}.area", area(r.area))
                put(f"rat.{sk}.{v}.{mk}.unb", f(r.pct_infinite, 2))
                e = r.ess_cal
                put(f"rat.{sk}.{v}.{mk}.ess", f"{e:.1f}" if e < 100 else f"{e:.0f}")
# paired effect of capping on unbounded regions (tilt, k = 7)
a = ra[(ra.setting == 'tilt:7') & (ra.method == WCP)]
x = a[a.variant == 'clip99'].set_index('rep').pct_infinite - a[a.variant == 'logistic'].set_index('rep').pct_infinite
put("rat.tilt.cap.unb.p", pval(stats.ttest_1samp(x, 0).pvalue))
# how often the data-driven rule gave the same calibration weights as the 99% cap (equal effective sample size)
for st, sk in [('tilt:7', 'tilt'), ('patient:sex', 'sex'), ('patient:age', 'age')]:
    a = ra[(ra.setting == st) & (ra.variant == 'clipauto') & (ra.method == WCP)].set_index('rep').ess_cal
    b = ra[(ra.setting == st) & (ra.variant == 'clip99') & (ra.method == WCP)].set_index('rep').ess_cal
    put(f"rat.{sk}.clipauto.share", f"{100 * np.isclose(a, b.loc[a.index]).mean():.0f}")

th = read("theory_checks/parkinsons_all_reps.csv")
check_reps(th, "theory_checks parkinsons")
T = summ(th, ['setting', 'method'])
vrows = [(LC, 'Deep-LC'), (WCP, 'Deep-LC + WCP'), ('Deep-LocalCov + WCP, cross-fit ratio', '\\quad cross-fitted ratio'),
         ('Deep-LocalCov + WCP-max', '\\quad max weight'), ('Deep-LocalCov + WCP-max, clipped 99%', '\\quad max weight, capped 99\\%'),
         (EUC, 'Deep-LC + EUc'), ('Deep-LocalCov + EUc-shrink', '\\quad shrunk $S_c$'),
         ('Deep-LocalCov + EUc, patient resampling', '\\quad patient resampling'),
         ('Deep-LocalCov + EUc, patient resampling, unit weights', '\\quad patient resampling, unit weights')]
rows = []
for m, lab in vrows:
    cells = []
    for st in ['tilt:7', 'patient:age', 'patient:sex']:
        if (st, m) not in T.index:
            cells.append("--")
            continue
        r = T.loc[(st, m)]
        c = f"{f(r.coverage, 1)} / {area(r.area)}"
        if r.pct_infinite > 0.05:
            c += f" ({f(r.pct_infinite, 1)})"
        cells.append(c)
    rows.append(lab + " & " + " & ".join(cells) + "\\\\")
rows.append("\\midrule")
rows.append("ESS of the weights (of $\\approx$500) & " + " & ".join(f"{T.loc[(st, WCP), 'ess_cal']:.0f}" for st in ['tilt:7', 'patient:age', 'patient:sex']) + "\\\\")
write("tab_variants.tex", "\n".join(rows) + "\n")
sets = ['tilt:0', 'tilt:4', 'tilt:7', 'patient:age', 'patient:sex']
mx = [paired(th, {'setting': s}, 'Deep-LocalCov + WCP-max', WCP, 'coverage') for s in sets]
put("var.max.dmin", f(min(d for d, _ in mx), 1))
put("var.max.dmax", f(max(d for d, _ in mx), 1))
put("var.max.pmax", pval(max(p for _, p in mx)))
for st, sk in [('tilt:7', 'k7'), ('patient:age', 'age'), ('patient:sex', 'sex'), ('tilt:0', 'k0'), ('tilt:4', 'k4')]:
    for m, mk in [(LC, 'lc'), (WCP, 'wcp'), ('Deep-LocalCov + WCP-max', 'max'), ('Deep-LocalCov + WCP-max, clipped 99%', 'maxcap'),
                  ('Deep-LocalCov + WCP, cross-fit ratio', 'xfit'), (EUC, 'euc'), ('Deep-LocalCov + EUc-shrink', 'shrink'),
                  ('Deep-LocalCov + EUc, patient resampling', 'patres')]:
        if (st, m) in T.index:
            put(f"var.{sk}.{mk}.cov", f(T.loc[(st, m), 'coverage'], 1))
            put(f"var.{sk}.{mk}.area", area(T.loc[(st, m), 'area']))
            put(f"var.{sk}.{mk}.unb", f(T.loc[(st, m), 'pct_infinite'], 1))
for st, sk in [('tilt:0', 'k0'), ('tilt:4', 'k4'), ('tilt:7', 'k7'), ('patient:age', 'age'), ('patient:sex', 'sex')]:
    e = th[(th.setting == st) & (th.method == WCP)]
    put(f"var.{sk}.ess", f"{e.ess_cal.mean():.0f}")
    put(f"var.{sk}.essxfit", f"{e.ess_cal_crossfit.mean():.0f}")
xf = [paired(th, {'setting': s}, 'Deep-LocalCov + WCP, cross-fit ratio', WCP, 'coverage') for s in ['tilt:0', 'tilt:4', 'tilt:7']]
put("var.xfit.tilt.dmaxabs", f(max(abs(d) for d, _ in xf), 1))
put("var.xfit.tilt.dmin", f(min(d for d, _ in xf), 1))
put("var.xfit.tilt.dmax", f(max(d for d, _ in xf), 1))
put("var.xfit.tilt.pmax", pval(max(p for _, p in xf)))
d, p = paired(th, {'setting': 'patient:age'}, 'Deep-LocalCov + EUc, patient resampling', EUC, 'coverage')
put("var.patres.age.d", f(d, 1))
put("var.patres.age.p", pval(p))
put("var.patres.age.areafac", f(T.loc[('patient:age', 'Deep-LocalCov + EUc, patient resampling'), 'area'] / T.loc[('patient:age', EUC), 'area'], 1))
sh = [paired(th, {'setting': s}, 'Deep-LocalCov + EUc-shrink', EUC, 'volume_median') for s in ['tilt:0', 'tilt:4', 'tilt:7']]
put("var.shrink.areamin", f"{min(-d for d, _ in sh):.0f}")
put("var.shrink.areamax", f"{max(-d for d, _ in sh):.0f}")
put("var.shrink.pmax", pval(max(p for _, p in sh)))
d, p = paired(th, {'setting': 'tilt:7'}, 'Deep-LocalCov + EUc-shrink', EUC, 'coverage')
put("var.shrink.k7.dcov", f(d, 1).replace('-', '$-$'))
put("var.shrink.k7.p", pval(p))
# synthetic part of notebook 09
for sc in ['S1', 'S2']:
    for m, mk in [('Deep-LocalCov + WCP-max', 'max'), ('Deep-LocalCov + WCP-max, clipped 99%', 'maxcap'), (WCP, 'wcp'),
                  ('Deep-LocalCov + WCP, cross-fit ratio', 'xfit'), (EUC, 'euc'), ('Deep-LocalCov + EUc-shrink', 'shrink')]:
        put(f"var.{sc}.{mk}.cov", f(TS.loc[(sc, m, 1.5), 'coverage'], 1))
        put(f"var.{sc}.{mk}.unb", f(TS.loc[(sc, m, 1.5), 'pct_infinite'], 1))
xs = []
for sc in ['S1', 'S2']:
    for c in [0.0, 0.5, 1.0, 1.5]:
        xs.append(abs(TS.loc[(sc, 'Deep-LocalCov + WCP, cross-fit ratio', c), 'coverage'] - TS.loc[(sc, WCP, c), 'coverage']))
for c in [0.0, 0.5, 1.0, 1.5]:
    xs.append(abs(E.loc[('S3', 1000, 'Deep-LocalCov + WCP, cross-fit ratio', c), 'coverage'] - E.loc[('S3', 1000, WCP, c), 'coverage']))
put("var.xfit.syn.dmaxabs", f(max(xs), 1))
sh = []
for sc in ['S1', 'S2']:
    for c in [0.0, 0.5, 1.0, 1.5]:
        sh.append(abs(TS.loc[(sc, 'Deep-LocalCov + EUc-shrink', c), 'coverage'] - TS.loc[(sc, EUC, c), 'coverage']))
put("var.shrink.syn.dmaxabs", f(max(sh), 1))

# =========================================================================================
# 8. Rows and diagnostics added for the 2000-replication run
# =========================================================================================
def mcse(v):
    v = np.asarray(v, float)
    return v.std(ddof=1) / np.sqrt(len(v))


# randomized weighted quantile, exact level F_E(Q_E), coverage of bounded regions, max weight
for sc in ['S1', 'S2']:
    for c in [0.0, 1.5]:
        ck = 'c0' if c == 0 else 'c15'
        d = syn[(syn.scenario == sc) & (syn['shift'] == c)]
        for m, mk in [(WCP, 'wcp'), (ORW, 'wcptrue'), (RND, 'rand'), (RND + ', oracle r', 'randtrue'), (MAXW, 'max'), (EUC, 'euc')]:
            v = d[d.method == m]
            put(f"{sc}.{ck}.{mk}.cov", f(v.coverage.mean(), 1))
            put(f"{sc}.{ck}.{mk}.covtwo", f(v.coverage.mean(), 2))
            put(f"{sc}.{ck}.{mk}.se", f(mcse(v.coverage), 2))
            put(f"{sc}.{ck}.{mk}.unb", f(v.pct_infinite.mean(), 1))
        for m, mk in [(WCP, 'wcp'), (ORW, 'wcptrue')]:
            v = d[d.method == m]
            put(f"{sc}.{ck}.{mk}.lev", f(v.bag_level.mean(), 1))
            put(f"{sc}.{ck}.{mk}.covfin", f(v.cov_finite.mean(), 1))
        put(f"{sc}.{ck}.ess", f"{d[d.method == WCP].ess_cal.mean():.0f}")
        put(f"{sc}.{ck}.disc", f(d[d.method == WCP].coverage.mean() - d[d.method == RND].coverage.mean(), 1))
    put(f"{sc}.c15.capremoved", f(sync[(sync.scenario == sc) & (sync['shift'] == 1.5) & (sync.method == WCP)].cap_removed.mean(), 1))
all_se = [mcse(g.coverage) for _, g in syn.groupby(['scenario', 'shift', 'method'])]
put("syn.se.max", f(max(all_se), 2))

# Parkinson's (notebook 06): randomized rule and decomposition of the excess at k = 7
for k in [0, 4, 7]:
    d = wb[wb.k == k]
    for m, mk in [(WCP, 'wcp'), (RND, 'rand'), (MAXW, 'max'), (EUC, 'euc')]:
        v = d[d.method == m]
        put(f"park.{mk}.k{k}.covtwo", f(v.coverage.mean(), 2))
        put(f"park.{mk}.k{k}.cov", f(v.coverage.mean(), 1))
        put(f"park.{mk}.k{k}.se", f(mcse(v.coverage), 2))
        put(f"park.{mk}.k{k}.unb", f(v.pct_infinite.mean(), 1))
    w = d[d.method == WCP]
    put(f"park.wcp.k{k}.lev", f(w.bag_level.mean(), 1))
    put(f"park.wcp.k{k}.covfin", f(w.cov_finite.mean(), 1))
    put(f"park.k{k}.ess", f"{w.ess_cal.mean():.0f}")
    put(f"park.k{k}.disc", f(w.coverage.mean() - d[d.method == RND].coverage.mean(), 1))
    put(f"park.k{k}.over", f(w.coverage.mean() - 90, 1))
    put(f"park.k{k}.rest", f(d[d.method == RND].coverage.mean() - 90, 1))
    dd, pp = paired(wb, {'k': k}, WCP, RND, 'coverage')
    put(f"park.k{k}.disc.p", pval(pp))
put("park.se.max", f(max(mcse(g.coverage) for _, g in wb.groupby(['k', 'method'])), 2))

# stronger shifts (notebook 12): randomized rule and exact level
for k in [7, 20]:
    d = dg[dg.k == k]
    for m, mk in [('Deep-LC + WCP', 'wcp'), ('Deep-LC + WCP, randomized', 'rand'),
                  ('Deep-LC + WCP, oracle r', 'wcporacle'), ('Deep-LC + WCP, randomized, oracle r', 'randoracle')]:
        put(f"str.{mk}.k{k}.cov", f(d[d.method == m].coverage.mean(), 1))
    put(f"str.bag.k{k}", f(d[d.method == 'Deep-LC + WCP'].bag_level.mean(), 1))
    put(f"str.bagoracle.k{k}", f(d[d.method == 'Deep-LC + WCP, oracle r'].bag_level.mean(), 1))
    put(f"str.covfin.k{k}", f(d[d.method == 'Deep-LC + WCP'].cov_finite.mean(), 1))

# patient designs (notebook 07, grouped calibration): patient resampling with and without weights, randomized rule
for dsg in ['random', 'age', 'sex']:
    for m, mk in [(PRS, 'patres'), (PRU, 'patresu'), (RND, 'rand'), (MAXW, 'max')]:
        put(f"pat.{dsg}.{mk}.cov", f(G.loc[(dsg, m), 'coverage'], 1))
        put(f"pat.{dsg}.{mk}.area", area(G.loc[(dsg, m), 'area']))
        put(f"pat.{dsg}.{mk}.unb", f(G.loc[(dsg, m), 'pct_infinite'], 1))
    put(f"pat.{dsg}.patres.fac", f(G.loc[(dsg, PRS), 'area'] / G.loc[(dsg, EUC), 'area'], 1))
    v = pg[(pg.design == dsg) & (pg.method == WCP)]
    put(f"pat.{dsg}.essmed", f(v.ess_cal.median(), 1))
    put(f"pat.{dsg}.ess105", f"{100 * (v.ess_cal <= 1.05).mean():.0f}")
    put(f"pat.{dsg}.nsrc", f"{pg[pg.design == dsg].n_src_patients.mean():.0f}")
    put(f"pat.{dsg}.ntgt", f"{pg[pg.design == dsg].n_tgt_patients.mean():.0f}")
    mx = pg[(pg.design == dsg) & (pg.method == MAXW)]
    put(f"pat.{dsg}.max.allunb", f"{100 * (mx.pct_infinite >= 99.999).mean():.0f}")

# logistic ratio with squared inputs and the deviance test (notebooks 09, 10)
from scipy.stats import chi2
for sc, df_ in [('S1', tsy), ('S2', tsy), ('S2-quad', ext)]:
    sk = sc.replace('-', '')
    d = df_[(df_.scenario == sc) & (df_.method == LC)]
    if 'n_train' in d.columns and sc == 'S2-quad':
        d = d[d.n_train == 1000]
    for c in [0.0, 0.5, 1.0, 1.5]:
        v = d[d['shift'] == c]
        ck = {0.0: 'c0', 0.5: 'c05', 1.0: 'c10', 1.5: 'c15'}[c]
        put(f"lrt.{sk}.{ck}.rej", f"{100 * (v.lrt_stat > chi2.ppf(0.95, v.lrt_df)).mean():.0f}")
        put(f"lrt.{sk}.{ck}.essquad", f"{v.ess_cal_quad.mean():.0f}")
        put(f"lrt.{sk}.{ck}.esstrue", f"{v.ess_cal_oracle.mean():.0f}")
        put(f"lrt.{sk}.{ck}.ess", f"{v.ess_cal.mean():.0f}")
sq = ext[(ext.scenario == 'S2-quad') & (ext.n_train == 1000) & (ext['shift'] == 1.5)]
for m, mk in [(WCP, 'wcp'), ('Deep-LocalCov + WCP, quadratic ratio', 'wcpquad'), (ORW, 'wcptrue'),
              (EUC, 'euc'), ('Deep-LocalCov + EUc, quadratic ratio', 'eucquad'), (ORE, 'euctrue'), (RND, 'rand')]:
    v = sq[sq.method == m]
    put(f"quad.{mk}.cov", f(v.coverage.mean(), 1))
    put(f"quad.{mk}.unb", f(v.pct_infinite.mean(), 1))
    put(f"quad.{mk}.area", f"{v.volume_median.median():.0f}")

# two Parkinson's runs on the same splits (notebooks 04 and 06): largest difference of mean coverage
bp = read("benchmark_parkinsons/results_all_reps.csv")
check_reps(bp, "benchmark_parkinsons")
cm = bp.groupby(['k', 'method']).coverage.mean().to_frame('a').join(wb.groupby(['k', 'method']).coverage.mean().to_frame('b'), how='inner')
put("repro.maxdiff", f"{(cm.a - cm.b).abs().max():.2f}")
put("repro.nmethods", f"{cm.index.get_level_values('method').nunique()}")
d_row = bp.merge(wb, on=['rep', 'k', 'method'], suffixes=('_a', '_b'))
put("repro.identical", f"{100 * np.isclose(d_row.coverage_a, d_row.coverage_b, rtol=0, atol=1e-9).mean():.0f}")

# heterogeneity term by Monte Carlo (notebook 09; Deep-LC rows), percentage points
for sc in ['S1', 'S2']:
    d = tsy[(tsy.scenario == sc) & (tsy.method == LC)]
    for c in [0.0, 0.5, 1.0, 1.5]:
        v = d[d['shift'] == c]
        ck = {0.0: 'c0', 0.5: 'c05', 1.0: 'c10', 1.5: 'c15'}[c]
        put(f"het.{sc}.{ck}.dks", f(v.dks_mc.mean(), 1))
        put(f"het.{sc}.{ck}.dtv", f(v.dhet_mc_split.mean(), 1))
        put(f"het.{sc}.{ck}.loss", f(90 - v.coverage.mean(), 1).replace('-', '$-$'))
        put(f"het.{sc}.{ck}.losspop", f(v.loss_pop.mean(), 1).replace('-', '$-$'))
        put(f"het.{sc}.{ck}.tau", f(v.tau_mc.mean(), 1))
        put(f"het.{sc}.{ck}.delta", f(v.EP_delta.mean() + v.EQ_delta.mean(), 0))

# =========================================================================================
# write numbers.tex
# =========================================================================================
lines = [f"% Generated by make_tables.py from the results of {NREPS} replications. Do not edit.",
         "\\makeatletter",
         "\\newcommand{\\res}[1]{\\ifcsname R@#1\\endcsname\\csname R@#1\\endcsname\\else\\errmessage{number #1 not generated}\\fi}"]
for k in sorted(N):
    lines.append(f"\\expandafter\\def\\csname R@{k}\\endcsname{{{N[k]}}}")
lines.append("\\makeatother")
write("numbers.tex", "\n".join(lines) + "\n")
print(f"wrote {len(N)} numbers and the tables to {OUT}")
