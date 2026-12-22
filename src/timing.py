"""Wall-clock cost of every method (notebook 11; journal revision, Section 6.5) [my choice].

For one data split, every method is run once from the raw training data to the prediction regions
of all test points, and three parts are timed separately:

  network : training the mean/Cholesky network (shared by Deep-LC, its two shift-robust versions,
            OTCP and GRCP, which use the network's mean as in notebooks 03-05);
  ratio   : fitting the density ratio (shared by every weighted method; the cross-fitted ratio fits
            two logistic regressions);
  method  : everything else -- the method's own fit (regression, jackknife, transport map, rank
            estimator), its calibration (threshold), and scoring the test points.

Region AREAS of OTCP and GRCP (a grid evaluation used only to report sizes) are not timed: deciding
whether y is in the region only needs the score. The network part is synchronized on the GPU, so
the time is the real elapsed time.
"""
import os
import platform
import time

import numpy as np
import pandas as pd

import cpshift as cp
import otgeo

# methods in table order; which shared parts each one uses
USES = {
    'SCP-L2-LR': (),
    'WCP-L2-LR': ('ratio',),
    'EU': (),
    'EUc-LR': ('ratio',),
    'OTCP': ('network',),
    'GRCP': ('network',),
    'OTCP + WCP': ('network', 'ratio'),
    'GRCP + WCP': ('network', 'ratio'),
    'Deep-LC': ('network',),
    'Deep-LC + WCP': ('network', 'ratio'),
    'Deep-LC + WCP, max weight': ('network', 'ratio'),
    'Deep-LC + WCP, cross-fitted ratio': ('network', 'ratio_cf'),
    'Deep-LC + EUc': ('network', 'ratio'),
}
METHODS = list(USES)


def _sync_fn(deep_module):
    torch = getattr(deep_module, 'torch', None)
    dev = str(getattr(deep_module, 'DEVICE', 'cpu'))
    if torch is not None and dev.startswith('cuda'):
        return torch.cuda.synchronize
    return lambda: None


def _tic(sync):
    sync()
    return time.perf_counter()


def _toc(t0, sync):
    sync()
    return time.perf_counter() - t0


def time_split(Xtr, Ytr, Xu, Xte, Yte, cfg, deep_module, rng, seed):
    """Time every method on one split. Xu: unlabeled test inputs used to fit the ratio (the test
    inputs themselves on the real data, a separate sample in the simulations, as in the paper).
    Returns (dict part -> seconds for the shared parts, dict method -> seconds of its own part,
    number of training epochs)."""
    a, B = cfg['ALPHA'], cfg['B']
    sync = _sync_fn(deep_module)
    shared, own = {}, {}

    t = _tic(sync)
    net = deep_module.DeepLocalCov(Xtr, Ytr, cfg, rng, seed)
    shared['network'] = _toc(t, sync)

    t = _tic(sync)
    r_fn = cp.fit_density_ratio(Xtr, Xu)
    shared['ratio'] = _toc(t, sync)

    # cross-fitted ratio as in experiment.crossfit_ratio_weights: two fits on the network-training
    # inputs plus one half of the unlabeled test inputs each
    Xref = Xtr[net.tr_idx]
    half = rng.permutation(len(Xu))
    t = _tic(sync)
    r_cf = [cp.fit_density_ratio(Xref, Xu[half[:len(half) // 2]]),
            cp.fit_density_ratio(Xref, Xu[half[len(half) // 2:]])]
    shared['ratio_cf'] = _toc(t, sync)

    # --- linear baselines --------------------------------------------------------------------
    t = _tic(sync)
    scp = cp.SplitL2LR(Xtr, Ytr, rng, cfg['SCP_FIT_FRAC'])
    scp.unweighted(Xte, Yte, a)
    own['SCP-L2-LR'] = _toc(t, sync)

    t = _tic(sync)
    scp = cp.SplitL2LR(Xtr, Ytr, rng, cfg['SCP_FIT_FRAC'])
    scp.weighted(Xte, Yte, a, r_fn)
    own['WCP-L2-LR'] = _toc(t, sync)

    t = _tic(sync)
    cp.EUJackknife(Xtr, Ytr, a).predict(Xte, Yte)
    own['EU'] = _toc(t, sync)

    t = _tic(sync)
    cp.EUcLR(Xtr, Ytr, r_fn, a, B, rng, 'text').predict(Xte, Yte)
    own['EUc-LR'] = _toc(t, sync)

    # --- network-based: OTCP / GRCP use the network mean (experiment.FittedMethods) ----------
    Xc, Yc = Xtr[net.cal_idx], Ytr[net.cal_idx]

    def residuals():
        cal = net.outputs(Xc, Yc)
        test = net.outputs(Xte, Yte)
        return cal, test, cal['Y'] - cal['mu'], test['Y'] - test['mu']

    nh = len(net.cal_idx) // 2
    for name in ('OTCP', 'OTCP + WCP'):
        t = _tic(sync)
        _, _, Zc, Zt = residuals()
        ot = otgeo.OTCP(Zc[:nh], rng, m=cfg['OT_M'], eps_rel=cfg['OT_EPS'])
        s_c, s_t = ot.score(Zc[nh:]), ot.score(Zt)
        thr = (cp.split_quantile(s_c, a) if name == 'OTCP' else
               cp.weighted_quantile_inf(s_c, r_fn(Xc[nh:]), r_fn(Xte), a))
        _ = s_t <= thr
        own[name] = _toc(t, sync)

    for name in ('GRCP', 'GRCP + WCP'):
        t = _tic(sync)
        _, _, Zc, Zt = residuals()
        gr = otgeo.GRCP(Xc[:nh], Zc[:nh])
        s_c, s_t = gr.score(Xc[nh:], Zc[nh:]), gr.score(Xte, Zt)
        thr = (cp.split_quantile(s_c, a) if name == 'GRCP' else
               cp.weighted_quantile_inf(s_c, r_fn(Xc[nh:]), r_fn(Xte), a))
        _ = s_t <= thr
        own[name] = _toc(t, sync)

    # --- Deep-LC and the proposed methods -------------------------------------------------------
    ys = net.ys
    t = _tic(sync)
    cal, test, _, _ = residuals()
    cp.deep_split(cal, test, a, ys)
    own['Deep-LC'] = _toc(t, sync)

    t = _tic(sync)
    cal, test, _, _ = residuals()
    cp.deep_weighted(cal, test, a, ys, r_fn(Xc), r_fn(Xte))
    own['Deep-LC + WCP'] = _toc(t, sync)

    t = _tic(sync)
    cal, test, _, _ = residuals()
    cp.deep_weighted(cal, test, a, ys, r_fn(Xc), r_fn(Xte), max_weight=True)
    own['Deep-LC + WCP, max weight'] = _toc(t, sync)

    t = _tic(sync)
    cal, test, _, _ = residuals()
    # each half of the test points is calibrated with one of the two cross-fitted ratios
    tperm = rng.permutation(len(Xte))
    for r, idx in zip(r_cf, (tperm[:len(tperm) // 2], tperm[len(tperm) // 2:])):
        sub = {k: v[idx] for k, v in test.items()}
        cp.deep_weighted(cal, sub, a, ys, r(Xc), r(Xte[idx]))
    own['Deep-LC + WCP, cross-fitted ratio'] = _toc(t, sync)

    t = _tic(sync)
    cal, test, _, _ = residuals()
    cp.deep_euc(cal, test, a, ys, r_fn(Xc), B, rng, 'text')
    own['Deep-LC + EUc'] = _toc(t, sync)

    return shared, own, len(net.hist)


def run_timing(settings, cfg, deep_module, log=print):
    """settings: list of (name, draw) where draw(rep, rng) returns (Xtr, Ytr, Xu, Xte, Yte)."""
    rows = []
    for name, draw in settings:
        for rep in range(cfg['N_REPS']):
            rng = np.random.default_rng([cfg['SEED'], rep])
            Xtr, Ytr, Xu, Xte, Yte = draw(rep, rng)
            shared, own, epochs = time_split(Xtr, Ytr, Xu, Xte, Yte, cfg, deep_module, rng,
                                             cfg['SEED'] + rep)
            for m in METHODS:
                net = shared['network'] if 'network' in USES[m] else 0.0
                rat = sum(shared[p] for p in USES[m] if p.startswith('ratio'))
                rows.append(dict(setting=name, rep=rep, method=m, network=net, ratio=rat,
                                 method_own=own[m], total=net + rat + own[m], epochs=epochs,
                                 n_train=len(Ytr), n_test=len(Yte)))
            log(f"{name}: rep {rep + 1}/{cfg['N_REPS']} | network {shared['network']:.2f}s "
                f"({epochs} epochs) | ratio {shared['ratio']:.3f}s")
    return pd.DataFrame(rows)


def machine_info(deep_module):
    torch = getattr(deep_module, 'torch', None)
    dev = str(getattr(deep_module, 'DEVICE', 'cpu'))
    info = dict(platform=platform.platform(), processor=platform.processor() or platform.machine(),
                cpu_count=os.cpu_count(), device=dev)
    if torch is not None:
        info['torch'] = torch.__version__
        if dev.startswith('cuda'):
            info['gpu'] = torch.cuda.get_device_name(0)
    return info


# ----------------------------------------------------------------------------------------------
# LaTeX output for the manuscript (journal/tab_timing.tex)
# ----------------------------------------------------------------------------------------------
LABEL = {'Deep-LC + WCP, max weight': r'\quad max weight',
         'Deep-LC + WCP, cross-fitted ratio': r'\quad cross-fitted ratio'}
ORDER = ['SCP-L2-LR', 'WCP-L2-LR', 'EU', 'EUc-LR', 'OTCP', 'GRCP', 'OTCP + WCP', 'GRCP + WCP',
         'Deep-LC', 'Deep-LC + WCP', 'Deep-LC + WCP, max weight', 'Deep-LC + WCP, cross-fitted ratio',
         'Deep-LC + EUc']


def _fmt(x):
    if x == 0:
        return '--'
    if x < 0.01:
        return '$<$0.01'
    if x < 10:
        return f'{x:.2f}'
    return f'{x:.1f}'


def summarize(df):
    """Medians over splits. Accepts the per-split results or an already summarized table."""
    if 'rep' not in df.columns:
        return df
    return (df.groupby(['setting', 'method'])[['network', 'ratio', 'method_own', 'total', 'epochs']]
              .median().reset_index())


def latex_table(df, settings, info, n_rep=None, caption_extra=''):
    """Median seconds over splits: network | ratio | own part | total, for each setting."""
    s = summarize(df)
    n_rep = n_rep or df.rep.nunique()
    head = ' & '.join([r'\multicolumn{4}{c}{%s}' % name for name in settings])
    cm = ''.join([r'\cmidrule(lr){%d-%d}' % (2 + 4 * i, 5 + 4 * i) for i in range(len(settings))])
    sub = ' & '.join(['Net. & Ratio & Own & Total'] * len(settings))
    lines = [r'\begin{table}[t]', r'\centering\small',
             r'\caption{Computational cost: median wall-clock time in seconds over %d splits, from the '
             r'training data to the regions of all test points. Net.: training the network; Ratio: '
             r'fitting the density ratio; Own: the method\textquoteright s own fit, calibration and '
             r"scoring; Total: median of the per-split totals, which need not equal the sum of the "
             r"three medians; ``--'': not used. %s}\label{tab:timing}" % (n_rep, caption_extra),
             r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{l' + 'cccc' * len(settings) + '}', r'\toprule',
             ' & ' + head + r'\\', cm, 'Method & ' + sub + r'\\', r'\midrule']
    for m in ORDER:
        cells = []
        for name in settings:
            r = s[(s.setting == name) & (s.method == m)].iloc[0]
            cells += [_fmt(r.network), _fmt(r.ratio), _fmt(r.method_own), _fmt(r.total)]
        if m == 'Deep-LC + WCP':
            lines.append(r'\midrule')
        lines.append(LABEL.get(m, m) + ' & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def _ms(x):
    return f'{1000 * x:.1f}\\,ms' if x < 1 else f'{x:.2f}\\,s'


def _pct(x):
    return f'{x:.1f}' if x >= 99 else f'{x:.0f}'


PHRASE = {"S2, $c=1.5$": "S2 at $c=1.5$", "Parkinson's, $k=7$": "the Parkinson's data at $k=7$"}


def latex_paragraph(df, settings, info):
    """Data-driven sentences for the manuscript; every number is read from df."""
    s = summarize(df)
    gpu = info.get('gpu', '')
    gpu = gpu if gpu.upper().endswith('GPU') else (gpu + ' GPU' if gpu else '')
    cpu = f"a CPU ({info.get('processor', '')}, {info.get('cpu_count')} cores)"
    hw = f"{cpu}; the network was trained on an {gpu}" if gpu else cpu
    out = []
    for name in settings:
        d = s[s.setting == name].set_index('method')
        net, ep = d.loc['Deep-LC', 'network'], d.loc['Deep-LC', 'epochs']
        wcp, euc, mw = d.loc['Deep-LC + WCP'], d.loc['Deep-LC + EUc'], d.loc['Deep-LC + WCP, max weight']
        out.append(
            f"On {PHRASE.get(name, name)}, training the network took a median of {_ms(net)} ({ep:.0f} epochs), "
            f"whereas fitting the density ratio took {_ms(wcp.ratio)}, the weighted calibration "
            f"{_ms(wcp.method_own)} (max-weight calibration {_ms(mw.method_own)}; unweighted Deep-LC "
            f"{_ms(d.loc['Deep-LC', 'method_own'])}) and the resampling calibration of Deep-LC + EUc "
            f"{_ms(euc.method_own)}; the network thus accounted for {_pct(100 * net / wcp.total)}\\% "
            f"of the total time of Deep-LC + WCP and {_pct(100 * net / euc.total)}\\% of that of "
            f"Deep-LC + EUc. Among the baselines, the jackknife of EU took {_ms(d.loc['EU', 'method_own'])}, "
            f"the resampled regressions of EUc-LR {_ms(d.loc['EUc-LR', 'method_own'])} and the transport "
            f"map and scores of OTCP {_ms(d.loc['OTCP', 'method_own'])}."
        )
    out.append(f"Times were measured on {hw}.")
    return ' '.join(out) + '\n'
