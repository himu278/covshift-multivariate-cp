"""Numerical check of Proposition 4 (equivariance to linear maps of the responses), paper Section 4.4.

No network is needed: the fitted model is replaced by a known heteroscedastic mean mu(x) and Cholesky
factor L(x), and the responses are drawn from N(mu(x), L(x) L(x)^T). For a map g(y) = A y + m the data and
the fitted model are transformed (mu -> A mu + m, Sigma -> A Sigma A^T), the methods are run again with the
same resampling seed, and the script reports, per whitening rule and family of A,
  - the share of test points whose coverage indicator changes (0 means: same region up to g), and
  - the largest relative error of vol(g-region) / (|det A| vol(region)) - 1.
Deep-LC + WCP must give 0 for every A and rule; Deep-LC + EUc must give 0 for A in G_W
(Cholesky: lower-triangular; symmetric: c * orthogonal; correlation: monomial) and in general not otherwise.
Run from the repository root:  python scripts/equivariance_check.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import cpshift as cp  # noqa: E402

ALPHA, B, N_CAL, N_TEST, Q, N_REP = 0.1, 500, 500, 500, 3, 5


def model(X):
    """Heteroscedastic mean and Cholesky factor (q = 3), as in design S3 of the paper but simplified."""
    mu = np.c_[np.sin(X[:, 0]), X[:, 1] ** 2, X[:, 0] * X[:, 2]]
    L = np.zeros((len(X), Q, Q))
    L[:, 0, 0] = 0.5 + 0.5 * np.abs(X[:, 0])
    L[:, 1, 1] = 0.5 + 0.5 * np.abs(X[:, 1])
    L[:, 2, 2] = 0.5 + 0.5 * np.abs(X[:, 3])
    L[:, 1, 0] = 0.8 * np.tanh(X[:, 2] / 2)
    L[:, 2, 0] = 0.5 * np.tanh(X[:, 4] / 2)
    L[:, 2, 1] = 0.3 * np.tanh(X[:, 1])
    return mu, L


def transform(d, A, m):
    S = d['L'] @ np.swapaxes(d['L'], 1, 2)
    return dict(mu=d['mu'] @ A.T + m, L=np.linalg.cholesky(A @ S @ A.T), Y=d['Y'] @ A.T + m)


def families(rng):
    P = np.eye(Q)[rng.permutation(Q)]
    while np.allclose(P, np.eye(Q)):
        P = np.eye(Q)[rng.permutation(Q)]
    Om, _ = np.linalg.qr(rng.normal(size=(Q, Q)))
    lam = rng.uniform(0.3, 3.0, Q) * rng.choice([-1, 1], Q)
    Lt = np.tril(rng.normal(size=(Q, Q))) + 2 * np.eye(Q)
    return {
        'permutation': P,
        'units and signs': np.diag(lam),
        'monomial': P @ np.diag(lam),
        'c x rotation': -1.7 * Om,
        'lower-triangular': Lt,
        'general': rng.normal(size=(Q, Q)) + np.eye(Q),
    }


def main():
    rows = []
    for rep in range(N_REP):
        rng = np.random.default_rng(1000 + rep)
        Xc, Xt = 2 * rng.normal(size=(N_CAL, 5)), 2 * rng.normal(size=(N_TEST, 5)) + 0.5
        d = {}
        for name, X in [('cal', Xc), ('test', Xt)]:
            mu, L = model(X)
            d[name] = dict(mu=mu, L=L, Y=mu + np.einsum('nij,nj->ni', L, rng.normal(size=(len(X), Q))))
        r_cal = np.exp(0.25 * Xc[:, 0])
        r_test = np.exp(0.25 * Xt[:, 0])
        ys = np.ones(Q)
        for fam, A in families(rng).items():
            m = rng.normal(size=Q)
            tc, tt = transform(d['cal'], A, m), transform(d['test'], A, m)
            dA = abs(np.linalg.det(A))
            res = {}
            for rule in ['cholesky', 'sym', 'cor']:
                o = cp.deep_euc(d['cal'], d['test'], ALPHA, ys, r_cal, B, np.random.default_rng(7), whitening=rule)
                g = cp.deep_euc(tc, tt, ALPHA, ys, r_cal, B, np.random.default_rng(7), whitening=rule)
                res[f'EUc-{rule}'] = (np.mean(o['covered'] != g['covered']),
                                      np.max(np.abs(g['vol'] / (dA * o['vol']) - 1)))
            o = cp.deep_weighted(d['cal'], d['test'], ALPHA, ys, r_cal, r_test)
            g = cp.deep_weighted(tc, tt, ALPHA, ys, r_cal, r_test)
            fin = np.isfinite(o['vol'])
            res['WCP'] = (np.mean(o['covered'] != g['covered']),
                          np.max(np.abs(g['vol'][fin] / (dA * o['vol'][fin]) - 1)) if fin.any() else 0.0)
            for k, (a, b) in res.items():
                rows.append((fam, k, a, b))
    import pandas as pd
    df = pd.DataFrame(rows, columns=['family', 'method', 'share_changed', 'vol_relerr'])
    out = df.groupby(['family', 'method']).agg(share_changed=('share_changed', 'max'),
                                               vol_relerr=('vol_relerr', 'max')).unstack('method')
    pd.set_option('display.width', 200)
    print(f"max over {N_REP} replications; q = {Q}, n = {N_CAL}, B = {B}")
    print(out.round(6).to_string())


if __name__ == '__main__':
    main()
