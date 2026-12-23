"""Check the first chunk of a rerun against the collected results of the earlier run.

  python scripts/check_rerun.py --n-reps 5000 --chunk 10 --ref backup_2000/results

For every experiment in hpc/experiments.txt the per-replication files of chunk 0 (replications 0-9) are
compared, replication by replication, with the same replications of the earlier run:

  * numbers that do not involve the network (the methods with a linear mean; effective sample sizes; shares
    of unbounded regions) must be IDENTICAL: the data splits and all random numbers are then the same as
    before, so the rows added for this run have not disturbed the earlier ones;
  * numbers that involve the network are reported only. Training is not bit-reproducible from one machine
    to another (the earlier runs already differ from each other in single replications), so differences
    there are expected; their means over the replications are printed next to each other.

The rows added for this run are checked for internal consistency. The last line is the verdict.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

IDS = ['block', 'scenario', 'dataset', 'design', 'setting', 'variant', 'tag', 'rep', 'k', 'shift', 'n_train',
       'method', 'grouped_cal', 'group']
NO_NETWORK = {'SCP-L2-LR', 'WCP-L2-LR', 'EU', 'EUc-LR', 'EU-LR', 'SCP-M-LR', 'EUc-LR, Algorithm 2 literal'}
NO_NETWORK_COLS = ['ess_cal', 'n_cal', 'ess_cal_crossfit', 'n_test', 'n_train', 'n_src_patients',
                   'n_tgt_patients', 'p_test', 'p_max', 'pct_infinite', 'pct_inf']
WCP = ['Deep-LocalCov + WCP (ours)', 'Deep-LC + WCP']


def experiments(root):
    out = []
    for line in open(os.path.join(root, 'hpc', 'experiments.txt')):
        if line.startswith('#') or not line.strip():
            continue
        name, nb, sets = [s.strip() for s in line.split('|')]
        stem = os.path.splitext(os.path.basename(nb))[0]
        tag = stem + ''.join('__' + s for s in sets.replace('--set', '').split())
        out.append((name, tag))
    return out


def same(x, y):
    """Equal up to the last digits (relative 1e-6): the same computation gives areas that differ in about the
    8th digit from one type of compute node to another; coverages and counts are equal exactly."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    with np.errstate(invalid='ignore'):
        return (x == y) | (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=1e-6, atol=1e-9)


def keyed(df, keys):
    df = df.copy()
    for c in keys:
        if df[c].dtype.kind in 'OSU' or str(df[c].dtype).startswith('str'):
            df[c] = df[c].fillna('')
        elif df[c].isna().any():
            df[c] = df[c].fillna(-1)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n-reps', type=int, default=5000)
    p.add_argument('--chunk', type=int, default=10)
    p.add_argument('--ref', default='backup_2000/results')
    # files whose earlier rows are expected to change: the synthetic designs of notebooks 09 and 10 use new
    # random numbers since the seed correction of December 22, 2026 (src/experiment.py, run_synthetic_variants)
    p.add_argument('--changed', default='theory_checks/synthetic_all_reps.csv,extra_simulations/results_all_reps.csv')
    p.add_argument('--results', default='results')
    a = p.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    chunk_name = f"reps_{0:04d}_{a.chunk}"
    problems, notes = [], []

    # 1. did chunk 0 of every experiment finish?
    exps = experiments(root)
    missing = [n for n, tag in exps
               if not os.path.exists(f"{a.results}/_chunks_done/{tag}__n{a.n_reps}__0_{a.chunk}.done")]
    print(f"chunk 0 finished for {len(exps) - len(missing)} of {len(exps)} experiments")
    for n in missing:
        logs = sorted(glob.glob(f"logs/cp_{n}_*_0.out"), key=os.path.getmtime)
        print(f"  NOT FINISHED: {n}" + (f"   (last lines of {logs[-1]}:)" if logs else "   (no log file found)"))
        if logs:
            for line in open(logs[-1], errors='replace').read().strip().split('\n')[-6:]:
                print("      " + line[:200])
    if missing:
        problems.append(f"{len(missing)} experiment(s) did not finish chunk 0: {', '.join(missing)}")

    # 2. compare with the earlier run
    files = sorted(glob.glob(f"{a.results}/*_chunks/{chunk_name}/*all_reps*.csv"))
    print(f"\n{len(files)} result files of chunk 0 found; earlier results in {a.ref}")
    for f in files:
        folder = os.path.basename(os.path.dirname(os.path.dirname(f)))[:-len('_chunks')]
        name = f"{folder}/{os.path.basename(f)}"
        new = pd.read_csv(f)
        ref_path = os.path.join(a.ref, folder, os.path.basename(f))
        if not os.path.exists(ref_path) and os.path.exists(ref_path + '.gz'):
            ref_path += '.gz'
        print(f"\n--- {name}: {len(new)} rows, replications {sorted(new.rep.unique())[0]}-{sorted(new.rep.unique())[-1]}")
        if not os.path.exists(ref_path):
            problems.append(f"{name}: no earlier file {ref_path}")
            print("    NO EARLIER FILE to compare with")
            continue
        old = pd.read_csv(ref_path)
        if name in a.changed.split(','):
            print('    earlier rows are expected to differ here (seed correction): not compared; the checks of the'
                  ' added rows follow')
            old = old.iloc[0:0]
        keys = [c for c in IDS if c in old.columns and c in new.columns]
        old, new_k = keyed(old[old.rep.isin(new.rep.unique())], keys), keyed(new, keys)
        if old.duplicated(keys).any() or new_k.duplicated(keys).any():
            problems.append(f"{name}: rows are not unique for {keys}")
            continue
        m = old.merge(new_k, on=keys, how='left', suffixes=('_old', '_new'), indicator=True)
        lost = int((m['_merge'] != 'both').sum())
        if lost:
            problems.append(f"{name}: {lost} earlier rows have no counterpart in the new file")
        m = m[m['_merge'] == 'both']
        vals = [c for c in old.columns if c not in keys and c in new.columns and old[c].dtype.kind in 'fiub']
        gone = [c for c in old.columns if c not in new.columns]
        if gone:
            problems.append(f"{name}: columns missing in the new file: {gone}")
        # the density ratio of the variant 'mlp' (notebook 08) is itself a network trained with PyTorch
        torch_ratio = (m['variant'] == 'mlp').to_numpy() if 'variant' in m.columns else np.zeros(len(m), bool)
        lin = m.method.isin(NO_NETWORK).to_numpy() & ~torch_ratio
        # (a) numbers without the network
        n_anchor = bad_anchor = 0
        for c in vals:
            rows = ~torch_ratio if c in NO_NETWORK_COLS else lin
            if c == 'pct_infinite' or c == 'pct_inf':        # resampling regions are bounded; areas of the
                rows = lin | (m.method.isin(WCP).to_numpy() & ~torch_ratio)   # network score: unbounded by the weights alone
            ok = same(m[c + '_old'], m[c + '_new'])
            if c.startswith('volume'):     # areas from ill-conditioned least squares differ in the 3rd-4th digit
                with np.errstate(invalid='ignore'):   # between CPU types (seen in the 2000-replication run)
                    ok = ok | np.isclose(m[c + '_old'].astype(float), m[c + '_new'].astype(float), rtol=5e-3)
            n_anchor += int(rows.sum())
            bad_anchor += int((rows & ~ok).sum())
            for _, r in m[rows & ~ok].head(3).iterrows():
                print(f"      differs: {c} | " + ", ".join(f"{k}={r[k]}" for k in keys)
                      + f" | earlier {r[c + '_old']!r}, now {r[c + '_new']!r}")
        print(f"    numbers without the network: {n_anchor} compared, {bad_anchor} differ"
              + ("" if n_anchor else "   (none in this file)"))
        if bad_anchor:
            problems.append(f"{name}: {bad_anchor} of {n_anchor} numbers that do not involve the network differ")
        # (b) numbers with the network
        net = ~lin
        if net.any() and 'coverage' in vals:
            ok = same(m['coverage_old'], m['coverage_new'])[net]
            d = (m['coverage_new'] - m['coverage_old'])[net]
            print(f"    coverage of the methods with a network: identical in {100 * ok.mean():.0f}% of {int(net.sum())} rows; "
                  f"mean difference {d.mean():+.2f}, mean |difference| {d.abs().mean():.2f} points")
            g = m[net].groupby('method')[['coverage_old', 'coverage_new']].mean().round(2)
            for meth, r in g.iterrows():
                print(f"        {meth:<45s} earlier {r.coverage_old:6.2f}   now {r.coverage_new:6.2f}")
            if d.abs().mean() > 5:
                notes.append(f"{name}: network methods differ by {d.abs().mean():.1f} points on average (look at this)")
        # (c) rows added for this run
        added = sorted(set(new.method) - set(old.method))
        print(f"    rows added: {added if added else 'none'}")
        piv = new_k.pivot_table(index=[k for k in keys if k != 'method'], columns='method', values='coverage')
        for w in WCP:
            if w not in piv.columns:
                continue
            for r_name in [w + ', randomized', w.replace(' (ours)', '') + ', randomized']:
                if r_name in piv.columns and (piv[r_name] > piv[w] + 1e-9).any():
                    problems.append(f"{name}: a randomized region covers more than the deterministic one")
            mx = 'Deep-LocalCov + WCP-max'
            if mx in piv.columns and (piv[mx] < piv[w] - 1e-9).any():
                problems.append(f"{name}: max-weight calibration covers less than weighted calibration")
        for c in ['bag_level']:
            if c in new.columns and (new[c].dropna() < 90 - 1e-6).any():
                problems.append(f"{name}: {c} below 90")
        for c in ['coverage', 'lrt_stat', 'dks_mc', 'dhet_mc', 'loss_pop', 'tau_mc', 'ess_cal']:
            if c in new.columns and not np.isfinite(new[c].dropna()).all():
                problems.append(f"{name}: column {c} has infinite values")
        if 'coverage' in new.columns and new.coverage.isna().any():
            problems.append(f"{name}: coverage missing in {int(new.coverage.isna().sum())} rows")
        if {'dks_mc', 'dhet_mc'} <= set(new.columns) and (new.dks_mc > new.dhet_mc + 1.0).any():
            notes.append(f"{name}: the Kolmogorov distance exceeds the binned total variation by more than 1 point")

    print("\n" + "=" * 78)
    for n in notes:
        print("NOTE: " + n)
    if problems:
        for pr in problems:
            print("PROBLEM: " + pr)
        print("VERDICT: STOP. Do not submit the full run. Send this output (logs/check_rerun.txt) to be looked at.")
        sys.exit(1)
    print("VERDICT: OK. The numbers that do not involve the network are identical to the earlier run "
          "and the added rows are consistent. The full run can be submitted: bash hpc/rerun.sh submit")


if __name__ == '__main__':
    main()
