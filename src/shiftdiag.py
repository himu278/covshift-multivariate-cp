"""Stronger tilting shifts and diagnostics of the over-coverage at large k (notebook 12).

Requested at the group meeting of Nov 20, 2026:
  (1) explain why the proposed methods over-cover at k = 7 (91.0-91.7%) while the other methods under-cover;
  (2) increase the shift beyond k = 7 (e.g. k = 10, 15, 20) and report what changes.

Everything here reuses the code of notebooks 04 and 09; nothing in cpshift / experiment is changed.
"""
import time

import numpy as np
import pandas as pd

import cpshift as cp
import hpc


def sampling_diagnostics(sampler, X_all, pool, k, m, rng, n_pairs=5):
    """How the test sample behaves as k grows (no labels used).

    ESS_pool:    effective sample size of the sampling probabilities over the pool.
    top_m_share: share of a draw that lies among the m records with the largest tilt w(x)
                 (close to 1 = the draw is nearly the same fixed set of records every time).
    overlap:     mean share of records shared by two independent draws (Jaccard-type: |A n B| / m).
    """
    p = sampler.probs(X_all, pool, k)
    top = set(pool[np.argsort(-p)[:m]])
    shares, overlaps = [], []
    for _ in range(n_pairs):
        a = sampler.sample(X_all, pool, k, m, rng, replace=False)
        b = sampler.sample(X_all, pool, k, m, rng, replace=False)
        shares.append(np.mean([i in top for i in a]))
        overlaps.append(len(np.intersect1d(a, b)) / m)
    return dict(k=k, ESS_pool=1 / np.sum(p ** 2), top_m_share=np.mean(shares), overlap=np.mean(overlaps))


def weight_diagnostics(s_cal, r_cal, r_test, s_test, alpha):
    """Weighted calibration (Eq. wcp) seen point by point.

    p_test:      mean of p_{n+1}(x), the mass at +infinity.
    p_max:       mean of max_i p_i(x), the largest calibration weight.
    level:       mean realised level sum_{i: S_i <= q(x)} p_i(x) over test points with a finite
                 threshold; it is >= 1 - alpha by construction and the excess is the discreteness of the
                 weighted quantile. [my choice] diagnostic, not a bound.
    pct_inf:     % of test points with an unbounded region (they count as covered).
    cov_finite:  coverage among test points with a bounded region.
    cov_no_inf:  coverage if unbounded regions were counted as misses.
    """
    thr = cp.weighted_quantile_inf(s_cal, r_cal, r_test, alpha)
    tot = r_cal.sum() + r_test
    fin = np.isfinite(thr)
    order = np.argsort(s_cal)
    s_sorted, cw = s_cal[order], np.cumsum(r_cal[order])
    idx = np.searchsorted(s_sorted, thr[fin], side='right')       # number of S_i <= q(x)
    below = np.where(idx > 0, cw[np.maximum(idx - 1, 0)], 0.0)
    level = below / tot[fin]                                     # weighted CDF at q(x), >= 1 - alpha
    cov = s_test <= thr
    return dict(p_test=float(np.mean(r_test / tot)), p_max=float(np.mean(r_cal.max() / tot)),
                level=float(np.mean(level)) if fin.any() else np.nan,
                pct_inf=100 * float(np.mean(~fin)),
                cov_finite=100 * float(np.mean(cov[fin])) if fin.any() else np.nan,
                cov_no_inf=100 * float(np.mean(cov & fin)))


def run_stronger_shift(X_all, Y_all, cfg, k_values, deep_module, log=print):
    """Deep-LC variants and the two linear / EL baselines named in the meeting, for each k.

    One network per split (as notebook 04: 1000 training records, record-level splits), then for every
    k a fresh test sample of 1000 records drawn without replacement from the remaining pool.
    'oracle r' uses the sampling tilt exp(k * sum s(X_j)) normalised on the training inputs; it is the
    exact density ratio only for sampling WITH replacement (see cpshift.ShiftSampler), so at large k it
    is itself an approximation. [my choice]
    """
    a, rows, srows = cfg['ALPHA'], [], []
    sampler = cp.ShiftSampler(X_all)
    t0 = time.time()
    for rep in hpc.reps(cfg):
        rng = np.random.default_rng([cfg['SEED'], rep, 12])
        perm = rng.permutation(len(Y_all))
        tr, pool = perm[:cfg['N_TRAIN']], perm[cfg['N_TRAIN']:]
        Xtr, Ytr = X_all[tr], Y_all[tr]
        net = deep_module.DeepLocalCov(Xtr, Ytr, cfg, rng, cfg['SEED'] + rep)
        scp = cp.SplitL2LR(Xtr, Ytr, rng, cfg['SCP_FIT_FRAC'])
        Xc = Xtr[net.cal_idx]
        cal = net.outputs(Xc, Ytr[net.cal_idx])
        s_cal = (cp.whiten(cal['mu'], cal['L'], cal['Y']) ** 2).sum(1)
        for k in k_values:
            if rep == 0:
                srows.append(sampling_diagnostics(sampler, X_all, pool, k, cfg['N_TEST'], rng))
            te = sampler.sample(X_all, pool, k, cfg['N_TEST'], rng, replace=False)
            Xte, Yte = X_all[te], Y_all[te]
            test = net.outputs(Xte, Yte)
            s_te = (cp.whiten(test['mu'], test['L'], test['Y']) ** 2).sum(1)
            r_hat = cp.fit_density_ratio(Xtr, Xte)
            r_or = sampler.oracle_ratio(Xtr, k)
            rng_euc = np.random.default_rng([cfg['SEED'], rep, k, 1])
            res = {
                'SCP-L2-LR': scp.unweighted(Xte, Yte, a),
                'WCP-L2-LR': scp.weighted(Xte, Yte, a, r_hat),
                'EUc-LR': cp.EUcLR(Xtr, Ytr, r_hat, a, cfg['B'], rng_euc, 'text').predict(Xte, Yte),
                'Deep-LC': cp.deep_split(cal, test, a, net.ys),
                'Deep-LC + WCP': cp.deep_weighted(cal, test, a, net.ys, r_hat(Xc), r_hat(Xte)),
                'Deep-LC + WCP, oracle r': cp.deep_weighted(cal, test, a, net.ys, r_or(Xc), r_or(Xte)),
                'Deep-LC + EUc': cp.deep_euc(cal, test, a, net.ys, r_hat(Xc), cfg['B'], rng_euc),
                'Deep-LC + EUc, oracle r': cp.deep_euc(cal, test, a, net.ys, r_or(Xc), cfg['B'], rng_euc),
            }
            diag = {'est': weight_diagnostics(s_cal, r_hat(Xc), r_hat(Xte), s_te, a),
                    'oracle': weight_diagnostics(s_cal, r_or(Xc), r_or(Xte), s_te, a)}
            # added for the 2000-replication run (generator of its own; the rows above are unchanged):
            # randomized weighted quantile, and the exact level F_E(Q_E) of the weighted quantile
            u = cp.extra_rng(cfg['SEED'], 'randomized', rep, int(round(100 * k)), 12).uniform(size=len(Xte))
            res['Deep-LC + WCP, randomized'] = cp.deep_weighted_randomized(cal, test, a, net.ys,
                                                                           r_hat(Xc), r_hat(Xte), u)
            res['Deep-LC + WCP, randomized, oracle r'] = cp.deep_weighted_randomized(cal, test, a, net.ys,
                                                                                     r_or(Xc), r_or(Xte), u)
            diag['est']['bag_level'] = 100 * float(np.mean(
                cp.weighted_bag_level(s_cal, r_hat(Xc), s_te, r_hat(Xte), a)))
            diag['oracle']['bag_level'] = 100 * float(np.mean(
                cp.weighted_bag_level(s_cal, r_or(Xc), s_te, r_or(Xte), a)))
            for m, r in res.items():
                v = r['vol']
                row = dict(rep=rep, k=k, method=m, coverage=100 * r['covered'].mean(),
                           volume_median=np.median(v), pct_infinite=100 * np.mean(~np.isfinite(v)))
                if m in ('Deep-LC + WCP', 'Deep-LC + WCP, oracle r'):
                    d = diag['oracle' if 'oracle' in m else 'est']
                    row.update(d)
                    row['ess_cal'] = cp.ess(r_or(Xc) if 'oracle' in m else r_hat(Xc))
                row.update(r.get('diag', {}))
                rows.append(row)
        log(f"rep {rep + 1}/{cfg['N_REPS']} | epochs {len(net.hist)} | elapsed {time.time() - t0:.0f}s")
    return pd.DataFrame(rows), pd.DataFrame(srows)


def summarize(df):
    agg = dict(coverage=('coverage', 'mean'), coverage_sd=('coverage', 'std'),
               area=('volume_median', 'median'), pct_infinite=('pct_infinite', 'mean'))
    extra = ['p_test', 'p_max', 'level', 'cov_finite', 'cov_no_inf', 'ess_cal', 'bag_level', 'pct_empty']
    agg.update({c: (c, 'mean') for c in extra if c in df.columns})
    return df.groupby(['method', 'k']).agg(**agg).round(3).reset_index()
