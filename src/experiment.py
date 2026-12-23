"""Experiment code shared by notebooks 03 (synthetic), 04 (Parkinson's benchmark) and 05 (other data).

FittedMethods fits every method once on a training set; evaluate() then gives, for any test set and
density-ratio function, the coverage indicator and region size of every method. run() is the loop
over random splits and shift intensities used by notebooks 04 and 05.
"""
import time

import numpy as np
import pandas as pd

import cpshift as cp
import hpc
import otgeo


METHODS = ['SCP-L2-LR', 'WCP-L2-LR', 'EU', 'EUc-LR', 'OTCP', 'GRCP',
           'Deep-LocalCov', 'Deep-LocalCov + WCP (ours)', 'Deep-LocalCov + EUc (ours)']

# [my choice] shift-corrected versions of the two exchangeable baselines: the same OTCP / GRCP
# scores, calibrated with the weighted quantile of [TBCR] instead of the plain split quantile.
# The OT map and the rank estimator are still fitted on unweighted hold-out data.
WEIGHTED_BASELINES = ['OTCP + WCP', 'GRCP + WCP']
METHODS_ALL = METHODS + WEIGHTED_BASELINES

# Rows added for the 2000-replication run (December 2026). They are computed after the earlier rows and
# every random number they need comes from a generator of their own (cpshift.extra_rng), so the earlier
# rows of every result file are unchanged.
WCP, EUC = 'Deep-LocalCov + WCP (ours)', 'Deep-LocalCov + EUc (ours)'
WCP_ORACLE, EUC_ORACLE = 'Deep-LocalCov + WCP, oracle r', 'Deep-LocalCov + EUc, oracle r'
WCP_MAX = 'Deep-LocalCov + WCP-max'                    # max-weight calibration (Proposition 1), as in notebooks 09 / 10
WCP_RAND = 'Deep-LocalCov + WCP, randomized'           # randomized weighted quantile (cpshift.weighted_quantile_rand)
WCP_RAND_ORACLE = WCP_RAND + ', oracle r'
WCP_QUAD = 'Deep-LocalCov + WCP, quadratic ratio'      # logistic ratio with squared inputs (cpshift.fit_density_ratio_quad)
EUC_QUAD = 'Deep-LocalCov + EUc, quadratic ratio'
EUC_PAT = 'Deep-LocalCov + EUc, patient resampling'    # as in notebook 09, here on the splits of notebook 07
EUC_PAT_UNIT = EUC_PAT + ', unit weights'              # the same resampling without the density-ratio weights
# Rows added for the 5000-replication run (December 2026, after the comments of the group members). As before,
# every random number they need comes from cpshift.extra_rng, so the earlier rows are unchanged.
WCP_N250 = 'Deep-LocalCov + WCP, calibration 250'      # weighted calibration on the calibration points of OTCP / GRCP only
WCP_EBAL = 'Deep-LocalCov + WCP, balancing weights'    # cpshift.fit_density_ratio_ebal in place of the logistic ratio
WCP_EBAL_QUAD = 'Deep-LocalCov + WCP, balancing weights, quadratic'
EUC_EBAL_QUAD = 'Deep-LocalCov + EUc, balancing weights, quadratic'
ORACLE_SCORE = 'Oracle score'                          # true conditional mean and covariance: a pivotal score
WRONG_R = ', wrong r'                                  # ratio of a shift twice as large (deliberately misspecified)
EXTRA_METHODS = [WCP_MAX, WCP_RAND, WCP_RAND_ORACLE, EUC_PAT, EUC_PAT_UNIT, WCP_N250, WCP_EBAL]
PATIENT_DESIGN_ID = dict(random=0, age=1, sex=2, tilt4=14, tilt7=17)
PATIENT_TILT = dict(tilt4=4, tilt7=7)                  # random patient halves + tilting shift of the test records
MATCH_LEVEL = 0.9                                      # marginal coverage at which WSC_at90 is computed


def matched_wsc(res, names, Xs, dirs, cc):
    """Worst-slab coverage after every method is put at the same marginal coverage on this test set
    (cpshift.matched_coverage): {method: (coverage in %, WSC in %)}; methods without 'rho' are left out."""
    have = [m for m in names if 'rho' in res[m]]
    cov = [cp.matched_coverage(res[m]['rho'], MATCH_LEVEL).astype(float) for m in have]
    w = cp.wsc(Xs, cov, dirs, cc['WSC_DELTA'], cc['WSC_GRID']) if have else []
    return {m: dict(cov_at90=100 * c.mean(), WSC_at90=100 * wv) for m, c, wv in zip(have, cov, w)}


def _ratio_with_cap(Xtr, Xte, cfg):
    """The density ratio used by run() / run_patient_shift() and, if the weights are capped
    (cfg['RATIO_CLIP']), the share (%) of the test mass that the cap removes: the mean over the test
    inputs of 1 - min{r, cap} / r."""
    r_hat = cp.fit_density_ratio(Xtr, Xte)          # from the unlabeled test inputs
    if not cfg.get('RATIO_CLIP'):
        return r_hat, np.nan
    r_cap = cp.clip_ratio(r_hat, Xtr, cfg['RATIO_CLIP'])     # weight clipping (notebook 08), all weighted methods
    return r_cap, 100 * float(np.mean(1 - r_cap(Xte) / r_hat(Xte)))


class FittedMethods:
    def __init__(self, Xtr, Ytr, cfg, rng, deep_module, seed, groups=None):
        """groups: optional patient id per training record. If given, every split (SCP fit/cal,
        EU jackknife, EUc-LR resampling, network train/early-stop/cal, OTCP/GRCP hold-out/cal) keeps
        each patient on one side only (notebook 07). None = record-level splits (notebooks 01-06)."""
        a = self.alpha = cfg['ALPHA']
        self.cfg, self.Xtr, self.Ytr, self.groups = cfg, Xtr, Ytr, groups
        if groups is None:
            self.scp = cp.SplitL2LR(Xtr, Ytr, rng, cfg['SCP_FIT_FRAC'])
            self.eu = cp.EUJackknife(Xtr, Ytr, a)
            self.net = deep_module.DeepLocalCov(Xtr, Ytr, cfg, rng, seed)
        else:
            self.scp = cp.SplitL2LR(Xtr, Ytr, rng, cfg['SCP_FIT_FRAC'], groups=groups)
            self.eu = cp.EUJackknife(Xtr, Ytr, a, groups=groups)
            self.net = deep_module.DeepLocalCov(Xtr, Ytr, cfg, rng, seed, groups=groups)
        self.Xc = Xtr[self.net.cal_idx]
        self.cal = self.net.outputs(self.Xc, Ytr[self.net.cal_idx])

        # OTCP / GRCP: [my choice] the deep calibration half is split again into hold-out (map /
        # rank estimation) and calibration -- the three-way split of Klein et al. Sec. 3.1.
        Zc = self.cal['Y'] - self.cal['mu']
        if groups is None:
            nh = len(self.net.cal_idx) // 2
            Xh, Zh, Xc2, Zc2 = self.Xc[:nh], Zc[:nh], self.Xc[nh:], Zc[nh:]
            self.c2 = np.arange(nh, len(self.net.cal_idx))
        else:
            h, c2 = cp.split_indices_grouped(groups[self.net.cal_idx], 0.5, rng)
            Xh, Zh, Xc2, Zc2 = self.Xc[h], Zc[h], self.Xc[c2], Zc[c2]
            self.c2 = np.asarray(c2)
        self.ot = otgeo.OTCP(Zh, rng, m=cfg['OT_M'], eps_rel=cfg['OT_EPS'])
        self.Xc2 = Xc2
        self.s_ot = self.ot.score(Zc2)
        self.q_ot = cp.split_quantile(self.s_ot, a)
        self.gr = otgeo.GRCP(Xh, Zh)
        self.s_gr = self.gr.score(Xc2, Zc2)
        self.q_gr = cp.split_quantile(self.s_gr, a)
        self.G, self.cell, self.edge = otgeo.residual_grid(Zh, cfg['GRID_SIDE'])
        self.ot_G = self.ot.score(self.G)                     # OT scores of the grid (do not depend on x)
        self.ot_G_sorted = np.sort(self.ot_G)
        self.ot_G_edge_min = self.ot_G[self.edge].min()
        self.ot_area, self.ot_edge = otgeo.area_from_mask(self.ot_G <= self.q_ot, self.cell, self.edge)
        self.yscale = np.prod(self.net.ys)

    def evaluate(self, Xte, Yte, r_fn, rng, vol_idx, oracle_r=None, u=None, stream=None, ratio_inputs=None):
        """vol_idx: indices of test inputs whose GRCP region area is computed on the grid.
        u, stream: if u is given, the rows added for the 2000-replication run are computed as well (_extras).
        ratio_inputs: (training inputs, test inputs) from which r_fn was fitted; if given, the same inputs
        give the balancing weights of the row WCP_EBAL."""
        a, cfg, net = self.alpha, self.cfg, self.net
        test = net.outputs(Xte, Yte)
        Zt = test['Y'] - test['mu']
        gr_grid = [self.gr.score_grid(Xte[i], self.G) for i in vol_idx]
        gr = [otgeo.area_from_mask(g <= self.q_gr, self.cell, self.edge) for g in gr_grid]

        s_ot_te = self.ot.score(Zt)
        s_gr_te = self.gr.score(Xte, Zt)

        # weighted (shift-corrected) OTCP / GRCP thresholds, one per test point
        r_te = r_fn(Xte)
        r_c2 = r_fn(self.Xc2)
        q_wot = cp.weighted_quantile_inf(self.s_ot, r_c2, r_te, a)
        q_wgr = cp.weighted_quantile_inf(self.s_gr, r_c2, r_te, a)
        fin = np.isfinite(q_wot)
        wot_area = np.full(len(Zt), np.inf)
        wot_area[fin] = np.searchsorted(self.ot_G_sorted, q_wot[fin], side='right') * self.cell * self.yscale
        wot_edge = float(np.mean(self.ot_G_edge_min <= q_wot))
        wgr = [(np.inf, True) if not np.isfinite(q_wgr[i]) else
               otgeo.area_from_mask(g <= q_wgr[i], self.cell, self.edge) for i, g in zip(vol_idx, gr_grid)]
        res = {
            'SCP-L2-LR': self.scp.unweighted(Xte, Yte, a),
            'WCP-L2-LR': self.scp.weighted(Xte, Yte, a, r_fn),
            'EU': self.eu.predict(Xte, Yte),
            'EUc-LR': (cp.EUcLR(self.Xtr, self.Ytr, r_fn, a, cfg['B'], rng, 'text').predict(Xte, Yte)
                       if self.groups is None else
                       cp.EUcLR(self.Xtr, self.Ytr, r_fn, a, cfg['B'], rng, 'text', groups=self.groups).predict(Xte, Yte)),
            'OTCP': dict(covered=s_ot_te <= self.q_ot, rho=cp.score_ratio(s_ot_te, self.q_ot),
                         vol=np.full(len(Zt), self.ot_area * self.yscale), edge=float(self.ot_edge)),
            'GRCP': dict(covered=s_gr_te <= self.q_gr, rho=cp.score_ratio(s_gr_te, self.q_gr),
                         vol=np.array([g[0] for g in gr]) * self.yscale,
                         edge=float(np.mean([g[1] for g in gr]))),
            'Deep-LocalCov': cp.deep_split(self.cal, test, a, net.ys),
            'Deep-LocalCov + WCP (ours)': cp.deep_weighted(self.cal, test, a, net.ys, r_fn(self.Xc), r_fn(Xte)),
            'Deep-LocalCov + EUc (ours)': cp.deep_euc(self.cal, test, a, net.ys, r_fn(self.Xc), cfg['B'], rng, 'text'),
            'OTCP + WCP': dict(covered=s_ot_te <= q_wot, rho=cp.score_ratio(s_ot_te, q_wot), vol=wot_area, edge=wot_edge),
            'GRCP + WCP': dict(covered=s_gr_te <= q_wgr, rho=cp.score_ratio(s_gr_te, q_wgr),
                               vol=np.array([g[0] for g in wgr]) * self.yscale,
                               edge=float(np.mean([g[1] for g in wgr]))),
        }
        if oracle_r is not None:
            res['Deep-LocalCov + WCP, oracle r'] = cp.deep_weighted(self.cal, test, a, net.ys,
                                                                    oracle_r(self.Xc), oracle_r(Xte))
            res['Deep-LocalCov + EUc, oracle r'] = cp.deep_euc(self.cal, test, a, net.ys, oracle_r(self.Xc),
                                                               cfg['B'], rng, 'text')
        if u is not None:
            self._extras(res, test, Xte, r_fn, oracle_r, u, stream)
            # rows added for the 5000-replication run (no random numbers)
            cal2 = {k: v[self.c2] for k, v in self.cal.items()}
            res[WCP_N250] = cp.deep_weighted(cal2, test, a, net.ys, r_fn(self.Xc)[self.c2], r_te)
            if ratio_inputs is not None:
                r_b = cp.fit_density_ratio_ebal(*ratio_inputs)
                res[WCP_EBAL] = cp.deep_weighted(self.cal, test, a, net.ys, r_b(self.Xc), r_b(Xte))
                res[WCP_EBAL]['diag'] = dict(ess_ebal=cp.ess(r_b(self.Xc)), ebal_imbalance=r_b.imbalance)
        return res

    def _extras(self, res, test, Xte, r_fn, oracle_r, u, stream):
        """Rows and diagnostics added for the 2000-replication run; nothing here draws from the generator
        of the replication. u: one uniform per test row (the rows of one test input share it).
        stream = (seed, replication, setting ids ...) for cpshift.extra_rng."""
        a, cfg, net = self.alpha, self.cfg, self.net
        rc, rt = r_fn(self.Xc), r_fn(Xte)
        res[WCP]['diag'] = cp.deep_weighted_diag(self.cal, test, a, rc, rt)
        res[WCP_MAX] = cp.deep_weighted(self.cal, test, a, net.ys, rc, rt, max_weight=True)
        res[WCP_RAND] = cp.deep_weighted_randomized(self.cal, test, a, net.ys, rc, rt, u)
        if oracle_r is not None:
            ro_c, ro_t = oracle_r(self.Xc), oracle_r(Xte)
            res[WCP_ORACLE]['diag'] = cp.deep_weighted_diag(self.cal, test, a, ro_c, ro_t)
            res[WCP_RAND_ORACLE] = cp.deep_weighted_randomized(self.cal, test, a, net.ys, ro_c, ro_t, u)
        if self.groups is not None:
            g = self.groups[net.cal_idx]
            res[EUC_PAT] = cp.deep_euc(self.cal, test, a, net.ys, rc, cfg['B'],
                                       cp.extra_rng(stream[0], 'patient', *stream[1:]), groups=g)
            res[EUC_PAT_UNIT] = cp.deep_euc(self.cal, test, a, net.ys, np.ones(len(rc)), cfg['B'],
                                            cp.extra_rng(stream[0], 'patient_unit', *stream[1:]), groups=g)


def run(X_all, Y_all, sampler, cfg, cc, deep_module, log=print, methods=METHODS):
    rows = []
    a, N = cfg['ALPHA'], len(Y_all)
    t0 = time.time()
    for rep in hpc.reps(cfg):
        rng = np.random.default_rng(cfg['SEED'] + rep)
        perm = rng.permutation(N)
        tr, pool = perm[:cfg['N_TRAIN']], perm[cfg['N_TRAIN']:]
        Xtr, Ytr = X_all[tr], Y_all[tr]
        fm = FittedMethods(Xtr, Ytr, cfg, rng, deep_module, cfg['SEED'] + rep)
        centers = cp.kmeanspp(cp.standardize_from(Xtr, Xtr), cc['CEC_J'], rng)

        for k in cfg['K_VALUES']:
            te = sampler.sample(X_all, pool, k, min(cfg['N_TEST'], len(pool)), rng, replace=False)
            Xte, Yte = X_all[te], Y_all[te]
            r_hat, cap_removed = _ratio_with_cap(Xtr, Xte, cfg)
            vol_idx = rng.choice(len(Xte), size=min(cfg['GRCP_VOL_POINTS'], len(Xte)), replace=False)
            sid = (cfg['SEED'], rep, int(round(100 * k)))
            u = cp.extra_rng(sid[0], 'randomized', *sid[1:]).uniform(size=len(Xte))
            res = fm.evaluate(Xte, Yte, r_hat, rng, vol_idx, u=u, stream=sid, ratio_inputs=(Xtr, Xte))
            names = list(methods) + [m for m in EXTRA_METHODS if m in res and m not in methods]
            ess_cal = cp.ess(r_hat(fm.Xc))

            Xs = cp.standardize_from(Xtr, Xte)
            dirs = cp.random_directions(cc['WSC_N_DIR'], Xte.shape[1], rng)
            w = cp.wsc(Xs, [res[m]['covered'].astype(float) for m in names], dirs, cc['WSC_DELTA'], cc['WSC_GRID'])
            w90 = matched_wsc(res, names, Xs, dirs, cc)
            lab = cp.assign(Xs, centers)
            for m, wv in zip(names, w):
                v = res[m]['vol']
                fin = np.isfinite(v)
                rows.append(dict(rep=rep, k=k, method=m, n_test=len(Yte),
                                 coverage=100 * res[m]['covered'].mean(),
                                 volume_median=np.median(v),
                                 volume_mean_finite=v[fin].mean() if fin.any() else np.nan,
                                 pct_infinite=100 * (1 - fin.mean()),
                                 WSC=100 * wv,
                                 CEC_X=1e4 * cp.cec_x(lab, res[m]['covered'].astype(float), cc['CEC_J'], a),
                                 grid_edge_hit=res[m].get('edge', 0.0),
                                 ess_cal=ess_cal, cap_removed=cap_removed, **res[m].get('diag', {}),
                                 **w90.get(m, {})))
        log(f"rep {rep + 1}/{cfg['N_REPS']} done | deep epochs={len(fm.net.hist)} | elapsed {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def summarize(df, order=METHODS, keys=('method', 'k')):
    order = [m for m in order if m in set(df.method)] + [m for m in METHODS_ALL + EXTRA_METHODS
                                                         if m in set(df.method) and m not in order]
    """Volume: median over splits of the per-split median area (robust); the mean is kept too."""
    by_k = (df.groupby(list(keys))
            .agg(coverage=('coverage', 'mean'), coverage_sd=('coverage', 'std'),
                 volume=('volume_median', 'median'), volume_mean=('volume_median', 'mean'),
                 pct_infinite=('pct_infinite', 'mean'), WSC=('WSC', 'mean'), WSC_sd=('WSC', 'std'),
                 CEC_X=('CEC_X', 'mean'), grid_edge_hit=('grid_edge_hit', 'mean'))
            .round(2).reset_index())
    tables = {col: by_k.pivot(index='method', columns='k', values=col).reindex(order)
              for col in ['coverage', 'volume', 'WSC', 'CEC_X']}
    return by_k, tables


# ----------------------------------------------------------------------------------------------
# Notebook 07: real (patient-level) shifts. Training and test records come from DIFFERENT patients.
# ----------------------------------------------------------------------------------------------
def patient_groups(df, design, rng):
    """Return (source_patients, target_patients) for one split.

    design = 'random' : patients split at random into two halves (no systematic shift; measures
                        the effect of testing on new patients only)
             'age'    : source = patients younger than the median patient age, target = the others
             'sex'    : source = sex 0, target = sex 1 (UCI coding: 0 = male, 1 = female [my reading])
             'tilt4', 'tilt7' : patients split at random as in 'random'; the test records are then drawn
                        from the target patients with the tilting shift of notebook 04 (k = 4, 7), so that
                        the shift of Gan & Liu is combined with new patients (run_patient_shift)
    """
    pat = df.groupby('subject#')[['age', 'sex']].first()
    ids = pat.index.to_numpy()
    if design == 'random' or design in PATIENT_TILT:
        perm = rng.permutation(ids)
        return perm[:len(ids) // 2], perm[len(ids) // 2:]
    if design == 'age':
        med = np.median(pat['age'])
        return ids[pat['age'].to_numpy() < med], ids[pat['age'].to_numpy() >= med]
    if design == 'sex':
        return ids[pat['sex'].to_numpy() == 0], ids[pat['sex'].to_numpy() == 1]
    raise ValueError(design)


def run_patient_shift(df, X_all, Y_all, designs, cfg, cc, deep_module, log=print, methods=METHODS_ALL,
                      grouped_cal=False):
    """grouped_cal=True: all internal splits keep each patient on one side (FittedMethods(groups=...))."""
    """Like run(), but training records come from source patients and test records from target patients."""
    for c in ['subject#', 'age', 'sex']:
        if c not in df.columns:
            raise KeyError(f"column '{c}' not found -- use the original UCI file parkinsons_updrs.data")
    rows, t0 = [], time.time()
    a = cfg['ALPHA']
    subj = df['subject#'].to_numpy()
    sampler = cp.ShiftSampler(X_all)
    for design in designs:
        for rep in hpc.reps(cfg):
            rng = np.random.default_rng(cfg['SEED'] + rep)
            src, tgt = patient_groups(df, design, rng)
            src_idx = np.flatnonzero(np.isin(subj, src))
            tgt_idx = np.flatnonzero(np.isin(subj, tgt))
            tr = rng.choice(src_idx, size=min(cfg['N_TRAIN'], len(src_idx)), replace=False)
            if design in PATIENT_TILT:
                te = sampler.sample(X_all, tgt_idx, PATIENT_TILT[design], min(cfg['N_TEST'], len(tgt_idx)), rng,
                                    replace=False)
            else:
                te = rng.choice(tgt_idx, size=min(cfg['N_TEST'], len(tgt_idx)), replace=False)
            Xtr, Ytr, Xte, Yte = X_all[tr], Y_all[tr], X_all[te], Y_all[te]
            fm = FittedMethods(Xtr, Ytr, cfg, rng, deep_module, cfg['SEED'] + rep,
                               groups=subj[tr] if grouped_cal else None)
            r_hat, cap_removed = _ratio_with_cap(Xtr, Xte, cfg)
            rc = r_hat(fm.Xc)
            ess = rc.sum() ** 2 / (rc ** 2).sum()          # effective sample size of calibration weights
            vol_idx = rng.choice(len(Xte), size=min(cfg['GRCP_VOL_POINTS'], len(Xte)), replace=False)
            sid = (cfg['SEED'], rep, 100_000 + PATIENT_DESIGN_ID[design])
            u = cp.extra_rng(sid[0], 'randomized', *sid[1:]).uniform(size=len(Xte))
            res = fm.evaluate(Xte, Yte, r_hat, rng, vol_idx, u=u, stream=sid, ratio_inputs=(Xtr, Xte))
            names = list(methods) + [m for m in EXTRA_METHODS if m in res and m not in methods]

            Xs = cp.standardize_from(Xtr, Xte)
            centers = cp.kmeanspp(cp.standardize_from(Xtr, Xtr), cc['CEC_J'], rng)
            dirs = cp.random_directions(cc['WSC_N_DIR'], Xte.shape[1], rng)
            w = cp.wsc(Xs, [res[m]['covered'].astype(float) for m in names], dirs, cc['WSC_DELTA'], cc['WSC_GRID'])
            w90 = matched_wsc(res, names, Xs, dirs, cc)
            lab = cp.assign(Xs, centers)
            for m, wv in zip(names, w):
                v = res[m]['vol']
                fin = np.isfinite(v)
                rows.append(dict(design=design, grouped_cal=grouped_cal, rep=rep, method=m,
                                 n_train=len(tr), n_test=len(te),
                                 n_src_patients=len(src), n_tgt_patients=len(tgt), ess_cal=ess,
                                 n_cal=len(rc), coverage=100 * res[m]['covered'].mean(),
                                 volume_median=np.median(v),
                                 volume_mean_finite=v[fin].mean() if fin.any() else np.nan,
                                 pct_infinite=100 * (1 - fin.mean()), WSC=100 * wv,
                                 CEC_X=1e4 * cp.cec_x(lab, res[m]['covered'].astype(float), cc['CEC_J'], a),
                                 grid_edge_hit=res[m].get('edge', 0.0),
                                 cap_removed=cap_removed, **res[m].get('diag', {}), **w90.get(m, {}),
                                 # coverage per test patient (the test records of one patient are a group)
                                 **cp.group_coverage(res[m]['covered'], subj[te])))
            log(f"{design} rep {rep + 1}/{cfg['N_REPS']} | patients {len(src)}->{len(tgt)} | "
                f"ESS {ess:.0f}/{len(rc)} | elapsed {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Notebook 08: density-ratio ablation (weight clipping, stronger ridge). Each split is fitted once and
# evaluated with every ratio variant, so differences between variants are paired.
# ----------------------------------------------------------------------------------------------
ABLATION_METHODS = ['WCP-L2-LR', 'EUc-LR', 'OTCP + WCP', 'GRCP + WCP', 'Deep-LocalCov',
                    'Deep-LocalCov + WCP (ours)', 'Deep-LocalCov + EUc (ours)']


def run_ratio_ablation(df, X_all, Y_all, settings, variants, cfg, cc, deep_module, log=print,
                       methods=ABLATION_METHODS):
    """settings: list of ('tilt', k) [Gan & Liu shift, record-level splits as notebook 04] or
    ('patient', design) [notebook 07 designs, patient-grouped calibration]."""
    rows, t0 = [], time.time()
    subj = df['subject#'].to_numpy() if 'subject#' in df.columns else None
    sampler = cp.ShiftSampler(X_all)
    for kind, val in settings:
        tag = f"{kind}:{val}"
        for rep in hpc.reps(cfg):
            rng = np.random.default_rng(cfg['SEED'] + rep)
            if kind == 'tilt':
                perm = rng.permutation(len(Y_all))
                tr, pool = perm[:cfg['N_TRAIN']], perm[cfg['N_TRAIN']:]
                te = sampler.sample(X_all, pool, val, cfg['N_TEST'], rng, replace=False)
                groups = None
            elif kind == 'patient':
                if subj is None:
                    raise KeyError("column 'subject#' not found -- use the original UCI file")
                src, tgt = patient_groups(df, val, rng)
                src_idx, tgt_idx = np.flatnonzero(np.isin(subj, src)), np.flatnonzero(np.isin(subj, tgt))
                tr = rng.choice(src_idx, size=min(cfg['N_TRAIN'], len(src_idx)), replace=False)
                te = rng.choice(tgt_idx, size=min(cfg['N_TEST'], len(tgt_idx)), replace=False)
                groups = subj[tr]
            else:
                raise ValueError(kind)
            Xtr, Ytr, Xte, Yte = X_all[tr], Y_all[tr], X_all[te], Y_all[te]
            fm = FittedMethods(Xtr, Ytr, cfg, rng, deep_module, cfg['SEED'] + rep, groups=groups)
            vol_idx = rng.choice(len(Xte), size=min(cfg['GRCP_VOL_POINTS'], len(Xte)), replace=False)
            dirs = cp.random_directions(cc['WSC_N_DIR'], Xte.shape[1], rng)
            Xs = cp.standardize_from(Xtr, Xte)
            for vname, r_fn in cp.ratio_variants(Xtr, Xte, variants).items():
                rc = r_fn(fm.Xc)
                ess = rc.sum() ** 2 / (rc ** 2).sum()
                res = fm.evaluate(Xte, Yte, r_fn, rng, vol_idx)
                w = cp.wsc(Xs, [res[m]['covered'].astype(float) for m in methods], dirs,
                           cc['WSC_DELTA'], cc['WSC_GRID'])
                for m, wv in zip(methods, w):
                    v = res[m]['vol']
                    rows.append(dict(setting=tag, variant=vname, rep=rep, method=m, ess_cal=ess,
                                     n_cal=len(rc), coverage=100 * res[m]['covered'].mean(),
                                     volume_median=np.median(v), pct_infinite=100 * np.mean(~np.isfinite(v)),
                                     WSC=100 * wv))
            log(f"{tag} rep {rep + 1}/{cfg['N_REPS']} | elapsed {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Notebooks 09 and 10: variants of the proposed methods only (the network is the expensive part, so
# the baselines are not refitted here). Added Nov 12, 2026, after the theory revision (journal draft
# Section 4, v1).
#   WCP-max        : max-weight calibration (Proposition 1) -- test weight = largest of all weights.
#                    With heavy weights the largest weight dominates and the region is unbounded, so
#                    'WCP-max, clipped 99%' applies it to weights capped at the 99% quantile [my choice];
#                    Proposition 1 still holds, with Delta_w computed for the clipped weights
#   cross-fit ratio: the density ratio is fitted on the network-training inputs (never used for
#                    calibration) and on one half of the test inputs, and used for the other half,
#                    so that the weights do not depend on the calibration or the test point
#                    (the "fixed weights" assumption of Theorem 1; Remark 2) [my choice]
#   EUc-shrink     : S_c shrunk towards I_q (whitened residuals) [my choice of lambda = EUC_SHRINK]
#   EUc (patient resampling): Algorithm 1 with patient-level resampling (grouped data only)
# ----------------------------------------------------------------------------------------------
VARIANT_METHODS = ['Deep-LocalCov', 'Deep-LocalCov + WCP (ours)', 'Deep-LocalCov + WCP-max',
                   'Deep-LocalCov + WCP-max, clipped 99%',
                   'Deep-LocalCov + WCP, cross-fit ratio', 'Deep-LocalCov + WCP-max, cross-fit ratio',
                   'Deep-LocalCov + EUc (ours)', 'Deep-LocalCov + EUc-shrink']


def crossfit_ratio_weights(X_ref, Xc, Xte, rng, fit=None):
    """Cross-fitted density ratio [my choice]. Test inputs are split in two halves A, B; r_A is fitted
    on (X_ref, Xte[A]) and gives the calibration and test weights for the test points in B, and vice
    versa. Returns (list of (test indices, r_cal, r_test)), one entry per half."""
    fit = cp.fit_density_ratio if fit is None else fit
    perm = rng.permutation(len(Xte))
    A, B = perm[:len(perm) // 2], perm[len(perm) // 2:]
    out = []
    for fit_idx, use_idx in ((A, B), (B, A)):
        r = fit(X_ref, Xte[fit_idx])
        out.append((use_idx, r(Xc), r(Xte[use_idx])))
    return out


def _merge_halves(parts, n):
    covered, vol = np.zeros(n, bool), np.zeros(n)
    for idx, res in parts:
        covered[idx], vol[idx] = res['covered'], res['vol']
    return dict(covered=covered, vol=vol)


def deep_variant_results(net, Xtr, Ytr, Xte, Yte, cfg, r_hat, rng_cf, rng_euc, groups=None,
                         oracle_r=None, u=None, stream=None):
    """All Deep-LC variants for one test set. r_hat: the usual ratio (fitted on Xtr and Xte).
    rng_cf / rng_euc: generators for the cross-fit split and the resampling (kept separate so that
    adding a variant does not change the others). groups: patient id per training record.
    u, stream: if u is given (one uniform per test row), the rows added for the 2000-replication run are
    computed too, with generators of their own (cpshift.extra_rng with stream = (seed, replication, ids))."""
    a, ys = cfg['ALPHA'], net.ys
    Xc = Xtr[net.cal_idx]
    cal, test = net.outputs(Xc, Ytr[net.cal_idx]), net.outputs(Xte, Yte)
    rc, rt = r_hat(Xc), r_hat(Xte)
    rcl = cp.clip_ratio(r_hat, Xtr, 0.99)       # [my choice] bounded weights keep WCP-max regions finite
    lam = cfg.get('EUC_SHRINK', 0.5)
    res = {
        'Deep-LocalCov': cp.deep_split(cal, test, a, ys),
        'Deep-LocalCov + WCP (ours)': cp.deep_weighted(cal, test, a, ys, rc, rt),
        'Deep-LocalCov + WCP-max': cp.deep_weighted(cal, test, a, ys, rc, rt, max_weight=True),
        'Deep-LocalCov + WCP-max, clipped 99%': cp.deep_weighted(cal, test, a, ys, rcl(Xc), rcl(Xte),
                                                                 max_weight=True),
        'Deep-LocalCov + EUc (ours)': cp.deep_euc(cal, test, a, ys, rc, cfg['B'], rng_euc),
        'Deep-LocalCov + EUc-shrink': cp.deep_euc(cal, test, a, ys, rc, cfg['B'], rng_euc, shrink=lam),
    }
    halves = crossfit_ratio_weights(Xtr[net.tr_idx], Xc, Xte, rng_cf)
    for name, mw in (('Deep-LocalCov + WCP, cross-fit ratio', False),
                     ('Deep-LocalCov + WCP-max, cross-fit ratio', True)):
        parts = []
        for idx, rc_h, rt_h in halves:
            sub = {k: v[idx] for k, v in test.items()}
            parts.append((idx, cp.deep_weighted(cal, sub, a, ys, rc_h, rt_h, max_weight=mw)))
        res[name] = _merge_halves(parts, len(Yte))
    if groups is not None:
        res['Deep-LocalCov + EUc, patient resampling'] = cp.deep_euc(
            cal, test, a, ys, rc, cfg['B'], rng_euc, groups=groups[net.cal_idx])
    if oracle_r is not None:
        ro_c, ro_t = oracle_r(Xc), oracle_r(Xte)
        res['Deep-LocalCov + WCP, oracle r'] = cp.deep_weighted(cal, test, a, ys, ro_c, ro_t)
        res['Deep-LocalCov + WCP-max, oracle r'] = cp.deep_weighted(cal, test, a, ys, ro_c, ro_t,
                                                                    max_weight=True)
    diag = dict(ess_cal=cp.ess(rc), n_cal=len(rc),
                ess_cal_crossfit=float(np.mean([cp.ess(h[1]) for h in halves])))
    if u is not None:
        res[WCP]['diag'] = cp.deep_weighted_diag(cal, test, a, rc, rt)
        res[WCP_RAND] = cp.deep_weighted_randomized(cal, test, a, ys, rc, rt, u)
        if groups is not None:
            res[EUC_PAT_UNIT] = cp.deep_euc(cal, test, a, ys, np.ones(len(rc)), cfg['B'],
                                            cp.extra_rng(stream[0], 'patient_unit', *stream[1:]),
                                            groups=groups[net.cal_idx])
    return res, diag


def delta_bound(net, X, f_true, T_true):
    """delta(x) of Proposition 2(b) for a known location-scale model (Gaussian W).
    f_true(X): (n, q) true mean; T_true(X): (n, q, q) with Cov(Y | x) = T T^T. Works in the network's
    standardized-Y units (the score is invariant to that rescaling)."""
    out = net.outputs(X, f_true(X))                 # 'Y' = standardized true mean
    L, ys = out['L'], net.ys
    a = np.linalg.solve(L, (out['Y'] - out['mu'])[..., None])[..., 0]
    Ts = T_true(X) / ys[None, :, None]               # covariance in standardized units
    M = np.linalg.solve(L, Ts)                       # L^{-1} T
    Sig = M @ np.swapaxes(M, 1, 2)
    q = Sig.shape[1]
    kl2 = np.trace(Sig, axis1=1, axis2=2) - q - np.linalg.slogdet(Sig)[1] + (a ** 2).sum(1)
    return 0.5 * np.sqrt(np.maximum(kl2, 0.0))


def heterogeneity_mc(net, scen, beta, c, alpha, rng, n=200_000, bins=40, n_delta=20_000):
    """Monte Carlo value of Delta_het = d_TV(F_P, F_Q) (manuscript, Eq. (dhet)) for a fitted network.
    F_P and F_Q are the laws of the score s(X, Y) for X ~ P_X (no shift) and X ~ Q_X (shift c), with
    Y | X from the design; n pairs are drawn from each. Returned in percentage points:
      dks_mc         sup_t {F_P(t) - F_Q(t)} (one-sided Kolmogorov distance): not larger than Delta_het,
                     and it already bounds the coverage loss in the proof of Theorem 1(b)
      dhet_mc        total variation on `bins` cells of equal pooled mass (biased upwards by sampling noise)
      dhet_mc_split  the cells where F_P has more mass are chosen on one half of the draws and the
                     difference of the masses is taken on the other half (biased downwards)
      loss_pop       F_P(q) - F_Q(q) at the (1 - alpha)-quantile q of F_P: the coverage loss of unweighted
                     calibration with an infinite calibration sample
      tau_mc         d_TV(P_X, Q_X) = E_P {1 - w(X)}_+ with the true ratio w
      EP_delta, EQ_delta   E delta(X) under P_X and under Q_X (Proposition 2(b); Gaussian designs only),
                     from the first n_delta inputs of each law."""
    def draw(cc):
        X = scen.draw_X(n, cc, rng)
        out = net.outputs(X, scen.draw_Y(X, beta, rng))
        return X, (cp.whiten(out['mu'], out['L'], out['Y']) ** 2).sum(1)
    XP, sP = draw(0.0)
    XQ, sQ = draw(c)
    pooled = np.sort(np.r_[sP, sQ])
    FP = np.searchsorted(np.sort(sP), pooled, side='right') / n
    FQ = np.searchsorted(np.sort(sQ), pooled, side='right') / n
    edges = np.quantile(pooled, np.linspace(0, 1, bins + 1)[1:-1])
    h = n // 2

    def hist(s):
        return np.bincount(np.searchsorted(edges, s), minlength=bins) / len(s)
    more = hist(sP[:h]) > hist(sQ[:h])
    q = np.quantile(sP, 1 - alpha)
    out = dict(dks_mc=100 * float(np.max(FP - FQ)),
               dhet_mc=100 * 0.5 * float(np.abs(hist(sP) - hist(sQ)).sum()),
               dhet_mc_split=100 * float(hist(sP[h:])[more].sum() - hist(sQ[h:])[more].sum()),
               loss_pop=100 * float(np.mean(sP <= q) - np.mean(sQ <= q)),
               tau_mc=100 * float(np.mean(np.clip(1 - scen.oracle_ratio(c)(XP), 0, None))))
    if getattr(scen, 'gaussian', False) and hasattr(scen, 'T'):
        out['EP_delta'] = 100 * float(delta_bound(net, XP[:n_delta], lambda X: scen.f(X, beta), scen.T).mean())
        out['EQ_delta'] = 100 * float(delta_bound(net, XQ[:n_delta], lambda X: scen.f(X, beta), scen.T).mean())
    return out


def run_synthetic_variants(scen, cfg, deep_module, settings, log=print):
    """Synthetic designs with exact conditional coverage (Monte Carlo over Y | X), Deep-LC variants only.

    scen: object with draw_beta(rng), draw_X(n, c, rng), draw_Y(X, beta, rng), oracle_ratio(c) and,
          optionally, f(X, beta) and T(X) (location-scale with Gaussian W, for the delta bound).
    settings: list of dicts, each with keys 'c' (shift) and optionally 'n_train' and 'tag'."""
    a = cfg['ALPHA']
    rows, t0, nets = [], time.time(), {}
    for rep in hpc.reps(cfg):
        for s in settings:
            n_train = s.get('n_train', cfg['N_TRAIN'])
            # one network per (rep, n_train); the seed does not depend on the shift
            rng = np.random.default_rng([cfg['SEED'], rep, n_train])
            beta = scen.draw_beta(rng)
            Xtr = scen.draw_X(n_train, 0.0, rng)
            Ytr = scen.draw_Y(Xtr, beta, rng)
            if (rep, n_train) not in nets:                 # one network per (rep, n_train) in this call
                nets.clear()
                nets[(rep, n_train)] = deep_module.DeepLocalCov(Xtr, Ytr, cfg, rng, cfg['SEED'] + rep)
            net = nets[(rep, n_train)]
            # the entry 1 keeps this key from ending in 0: NumPy's SeedSequence ignores trailing zeros, so
            # [SEED, rep, n_train, 0] would give the same stream as the training generator above at c = 0
            rng_s = np.random.default_rng([cfg['SEED'], rep, n_train, 1, int(round(100 * s['c']))])
            Xu = scen.draw_X(cfg['N_UNLABELED'], s['c'], rng_s)
            r_hat = cp.fit_density_ratio(Xtr, Xu)
            Xte = scen.draw_X(cfg['N_TEST_X'], s['c'], rng_s)
            M = cfg['M_Y']
            Xrep = np.repeat(Xte, M, axis=0)
            Yrep = scen.draw_Y(Xrep, beta, rng_s)
            # the ratio is estimated from Xu, so the cross-fit uses Xu halves as well: pass Xu-based
            # fits through a closure on the test inputs [my choice]
            # added rows and diagnostics: generators of their own (cp.extra_rng), nothing drawn from rng / rng_s
            sid = (cfg['SEED'], rep, n_train, int(round(100 * s['c'])))
            u = np.repeat(cp.extra_rng(sid[0], 'randomized', *sid[1:]).uniform(size=len(Xte)), M)
            # oracle score: the true conditional mean and scale matrix in the network's standardized units
            # (location-scale designs only); the whitened residual is then W itself, so the score is pivotal
            oracle_score = None
            if hasattr(scen, 'T'):
                def oracle_score(X, Y, net=net, beta=beta):
                    return dict(Y=net._sy(Y), mu=net._sy(scen.f(X, beta)), L=scen.T(X) / net.ys[None, :, None])
            res, diag = _synthetic_variant_results(net, Xtr, Ytr, Xu, Xrep, Yrep, cfg, r_hat, rng_s,
                                                   scen.oracle_ratio(s['c']), u=u, stream=sid,
                                                   wrong_r=scen.oracle_ratio(2 * s['c']), oracle_score=oracle_score)
            het = heterogeneity_mc(net, scen, beta, s['c'], a, cp.extra_rng(sid[0], 'het', *sid[1:]),
                                   n=cfg.get('HET_N', 200_000))
            # quantities of the replication and setting, not of a method: written once, in the row of
            # 'Deep-LocalCov' (empty in the other rows), to keep the result files small
            for key in ('ess_cal_quad', 'ess_cal_oracle', 'lrt_stat', 'lrt_df'):
                het[key] = diag.pop(key)
            dbar = np.nan
            if hasattr(scen, 'T'):
                d_te = delta_bound(net, Xte, lambda X: scen.f(X, beta), scen.T)
                d_tr = delta_bound(net, Xtr[net.cal_idx], lambda X: scen.f(X, beta), scen.T)
                dbar = d_te.mean() + d_tr.mean()          # E[delta(X) + delta(X')] >= E d_TV(F_X, F_X')
            for m, r in res.items():
                cc = r['covered'].reshape(-1, M).mean(1)
                v = r['vol'].reshape(-1, M)[:, 0]
                rows.append(dict(tag=s.get('tag', ''), rep=rep, shift=s['c'], n_train=n_train, method=m,
                                 coverage=100 * cc.mean(),
                                 cond_dev=100 * np.mean(np.abs(cc - (1 - a))),
                                 pct_below_80=100 * np.mean(cc < 0.8),
                                 volume_median=np.median(v), pct_infinite=100 * np.mean(~np.isfinite(v)),
                                 delta_het_bound=100 * 2 * dbar, **diag,
                                 **(het if m == 'Deep-LocalCov' else {}), **r.get('diag', {})))
        log(f"rep {rep + 1}/{cfg['N_REPS']} | elapsed {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def _synthetic_variant_results(net, Xtr, Ytr, Xu, Xte, Yte, cfg, r_hat, rng, oracle_r, u=None, stream=None,
                               wrong_r=None, oracle_score=None):
    """As deep_variant_results, but the ratio is estimated from a separate unlabeled sample Xu
    (as in notebook 03), so the cross-fit splits Xu instead of the test inputs: half of Xu with the
    network-training inputs gives one ratio, the other half another; test points use them alternately.
    Neither depends on the calibration or test points."""
    a, ys = cfg['ALPHA'], net.ys
    Xc = Xtr[net.cal_idx]
    cal, test = net.outputs(Xc, Ytr[net.cal_idx]), net.outputs(Xte, Yte)
    rc, rt = r_hat(Xc), r_hat(Xte)
    rcl = cp.clip_ratio(r_hat, Xtr, 0.99)       # [my choice] bounded weights keep WCP-max regions finite
    lam = cfg.get('EUC_SHRINK', 0.5)
    rng_euc = np.random.default_rng(rng.integers(2 ** 32))
    res = {
        'Deep-LocalCov': cp.deep_split(cal, test, a, ys),
        'Deep-LocalCov + WCP (ours)': cp.deep_weighted(cal, test, a, ys, rc, rt),
        'Deep-LocalCov + WCP-max': cp.deep_weighted(cal, test, a, ys, rc, rt, max_weight=True),
        'Deep-LocalCov + WCP-max, clipped 99%': cp.deep_weighted(cal, test, a, ys, rcl(Xc), rcl(Xte),
                                                                 max_weight=True),
        'Deep-LocalCov + EUc (ours)': cp.deep_euc(cal, test, a, ys, rc, cfg['B'], rng_euc),
        'Deep-LocalCov + EUc-shrink': cp.deep_euc(cal, test, a, ys, rc, cfg['B'], rng_euc, shrink=lam),
    }
    perm = rng.permutation(len(Xu))
    halves = [cp.fit_density_ratio(Xtr[net.tr_idx], Xu[perm[:len(perm) // 2]]),
              cp.fit_density_ratio(Xtr[net.tr_idx], Xu[perm[len(perm) // 2:]])]
    M = cfg['M_Y']
    use = (np.arange(len(Yte)) // M) % 2                  # alternate test inputs between the halves
    for name, mw in (('Deep-LocalCov + WCP, cross-fit ratio', False),
                     ('Deep-LocalCov + WCP-max, cross-fit ratio', True)):
        parts = []
        for h in (0, 1):
            idx = np.flatnonzero(use == h)
            sub = {k: v[idx] for k, v in test.items()}
            parts.append((idx, cp.deep_weighted(cal, sub, a, ys, halves[h](Xc), halves[h](Xte[idx]),
                                                max_weight=mw)))
        res[name] = _merge_halves(parts, len(Yte))
    ro_c, ro_t = oracle_r(Xc), oracle_r(Xte)
    res['Deep-LocalCov + WCP, oracle r'] = cp.deep_weighted(cal, test, a, ys, ro_c, ro_t)
    res['Deep-LocalCov + WCP-max, oracle r'] = cp.deep_weighted(cal, test, a, ys, ro_c, ro_t, max_weight=True)
    diag = dict(ess_cal=cp.ess(rc), n_cal=len(rc))
    if u is not None:
        # rows added for the 2000-replication run: randomized weighted quantile; logistic ratio with squared
        # inputs (weighted and resampling calibration); resampling calibration with the true ratio;
        # deviance statistic of the log-linear ratio model against the model with squares
        r_q = cp.fit_density_ratio_quad(Xtr, Xu)
        rq_c, rq_t = r_q(Xc), r_q(Xte)
        res[WCP]['diag'] = cp.deep_weighted_diag(cal, test, a, rc, rt)
        res[WCP_ORACLE]['diag'] = cp.deep_weighted_diag(cal, test, a, ro_c, ro_t)
        res[WCP_RAND] = cp.deep_weighted_randomized(cal, test, a, ys, rc, rt, u)
        res[WCP_RAND_ORACLE] = cp.deep_weighted_randomized(cal, test, a, ys, ro_c, ro_t, u)
        res[WCP_QUAD] = cp.deep_weighted(cal, test, a, ys, rq_c, rq_t)
        res[WCP_QUAD]['diag'] = cp.deep_weighted_diag(cal, test, a, rq_c, rq_t)
        res[EUC_QUAD] = cp.deep_euc(cal, test, a, ys, rq_c, cfg['B'], cp.extra_rng(stream[0], 'quad', *stream[1:]))
        res[EUC_ORACLE] = cp.deep_euc(cal, test, a, ys, ro_c, cfg['B'],
                                      cp.extra_rng(stream[0], 'euc_oracle', *stream[1:]))
        diag.update(ess_cal_quad=cp.ess(rq_c), ess_cal_oracle=cp.ess(ro_c),
                    lrt_stat=cp.ratio_deviance(Xtr, Xu, r_hat, r_q), lrt_df=Xtr.shape[1])
        # rows added for the 5000-replication run: balancing weights (moment matching) with and without
        # squared inputs; weights of a shift twice as large (wrong_r); the oracle score (cal_o, test_o)
        r_b, r_bq = cp.fit_density_ratio_ebal(Xtr, Xu), cp.fit_density_ratio_ebal(Xtr, Xu, quad=True)
        res[WCP_EBAL] = cp.deep_weighted(cal, test, a, ys, r_b(Xc), r_b(Xte))
        res[WCP_EBAL_QUAD] = cp.deep_weighted(cal, test, a, ys, r_bq(Xc), r_bq(Xte))
        res[EUC_EBAL_QUAD] = cp.deep_euc(cal, test, a, ys, r_bq(Xc), cfg['B'],
                                         cp.extra_rng(stream[0], 'ebal_quad', *stream[1:]))
        res[WCP_EBAL]['diag'] = dict(ess_ebal=cp.ess(r_b(Xc)), ebal_imbalance=r_b.imbalance)
        res[WCP_EBAL_QUAD]['diag'] = dict(ess_ebal=cp.ess(r_bq(Xc)), ebal_imbalance=r_bq.imbalance)
        if wrong_r is not None:
            rw_c, rw_t = wrong_r(Xc), wrong_r(Xte)
            res[WCP + WRONG_R] = cp.deep_weighted(cal, test, a, ys, rw_c, rw_t)
            res[WCP_MAX + WRONG_R] = cp.deep_weighted(cal, test, a, ys, rw_c, rw_t, max_weight=True)
            res[WCP + WRONG_R]['diag'] = dict(ess_wrong=cp.ess(rw_c))
            if oracle_score is not None:
                cal_o, test_o = oracle_score(Xc, Ytr[net.cal_idx]), oracle_score(Xte, Yte)
                res[ORACLE_SCORE] = cp.deep_split(cal_o, test_o, a, ys)
                for lab, (wc, wt) in (('oracle r', (ro_c, ro_t)), ('wrong r', (rw_c, rw_t))):
                    res[f'{ORACLE_SCORE} + WCP, {lab}'] = cp.deep_weighted(cal_o, test_o, a, ys, wc, wt)
                    res[f'{ORACLE_SCORE} + WCP-max, {lab}'] = cp.deep_weighted(cal_o, test_o, a, ys, wc, wt,
                                                                             max_weight=True)
    return res, diag


def run_real_variants(df, X_all, Y_all, settings, cfg, cc, deep_module, log=print):
    """Parkinson's: Deep-LC variants under the tilting shift (record-level splits, as notebook 04) and
    the patient designs of notebook 07 (patient-grouped splits). settings as run_ratio_ablation.
    The random draws differ from notebooks 04 / 07 (the baselines are not fitted here), so the
    Deep-LC numbers are comparable to theirs but not identical."""
    rows, t0 = [], time.time()
    subj = df['subject#'].to_numpy() if 'subject#' in df.columns else None
    sampler = cp.ShiftSampler(X_all)
    for kind, val in settings:
        tag = f"{kind}:{val}"
        for rep in hpc.reps(cfg):
            rng = np.random.default_rng(cfg['SEED'] + rep)
            if kind == 'tilt':
                perm = rng.permutation(len(Y_all))
                tr, pool = perm[:cfg['N_TRAIN']], perm[cfg['N_TRAIN']:]
                groups = None
            else:
                src, tgt = patient_groups(df, val, rng)
                src_idx, tgt_idx = np.flatnonzero(np.isin(subj, src)), np.flatnonzero(np.isin(subj, tgt))
                tr = rng.choice(src_idx, size=min(cfg['N_TRAIN'], len(src_idx)), replace=False)
                te = rng.choice(tgt_idx, size=min(cfg['N_TEST'], len(tgt_idx)), replace=False)
                groups = subj[tr]
            Xtr, Ytr = X_all[tr], Y_all[tr]
            net = deep_module.DeepLocalCov(Xtr, Ytr, cfg, rng, cfg['SEED'] + rep, groups=groups)
            if kind == 'tilt':
                te = sampler.sample(X_all, pool, val, cfg['N_TEST'], rng, replace=False)
            Xte, Yte = X_all[te], Y_all[te]
            r_hat = cp.fit_density_ratio(Xtr, Xte)
            sub_rng = np.random.default_rng([cfg['SEED'], rep, 9])
            sid = (cfg['SEED'], rep, int(round(100 * val)) if kind == 'tilt' else 100_000 + PATIENT_DESIGN_ID[val])
            u = cp.extra_rng(sid[0], 'randomized', *sid[1:]).uniform(size=len(Xte))
            res, diag = deep_variant_results(net, Xtr, Ytr, Xte, Yte, cfg, r_hat,
                                             np.random.default_rng(sub_rng.integers(2 ** 32)),
                                             np.random.default_rng(sub_rng.integers(2 ** 32)), groups=groups,
                                             u=u, stream=sid)
            names = list(res)
            Xs = cp.standardize_from(Xtr, Xte)
            w = cp.wsc(Xs, [res[m]['covered'].astype(float) for m in names],
                       cp.random_directions(cc['WSC_N_DIR'], Xte.shape[1], sub_rng), cc['WSC_DELTA'], cc['WSC_GRID'])
            for m, wv in zip(names, w):
                v = res[m]['vol']
                rows.append(dict(setting=tag, rep=rep, method=m, coverage=100 * res[m]['covered'].mean(),
                                 volume_median=np.median(v), pct_infinite=100 * np.mean(~np.isfinite(v)),
                                 WSC=100 * wv, **diag, **res[m].get('diag', {})))
            log(f"{tag} rep {rep + 1}/{cfg['N_REPS']} | ESS {diag['ess_cal']:.0f}/{diag['n_cal']} | "
                f"elapsed {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)
