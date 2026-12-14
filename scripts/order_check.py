"""Does Deep-LC + EUc depend on the order of the responses? Uses the paper's own code (src/).
Usage: python order_check.py <path-to-src> <first_rep> <last_rep_exclusive> <out.csv>"""
import sys, time
import numpy as np
import pandas as pd
SRC = sys.argv[1]; R0, R1 = int(sys.argv[2]), int(sys.argv[3]); OUT = sys.argv[4]
sys.path.insert(0, SRC)
import cpshift as cp, deep
cp.det_L = lambda L: np.abs(np.linalg.det(L))   # valid for triangular and symmetric roots
CFG = dict(SEED=2026, ALPHA=0.10, B=1000, N_TRAIN=1000, N_UNLABELED=1000, N_TEST_X=300, M_Y=200,
           DEEP_CAL_FRAC=0.5, DEEP_VAL_FRAC=0.2, HIDDEN=64, N_LAYERS=2, LR=1e-3, WEIGHT_DECAY=1e-4,
           BATCH=64, MAX_EPOCHS=500, PATIENCE=30, EPS=1e-3)
MU0 = np.array([1., 1., -1., -1., 0.]); SDX = 2.0
def mean_fn(X, b):
    mu1 = 1/(1+np.exp(-(X@b[:,0]))); c = b[:,1]
    return np.c_[mu1, c[0]*X[:,0]**2+c[1]*X[:,1]**2+c[2]*X[:,2]**2+c[3]*X[:,3]+c[4]*X[:,4]]
def noise(X, rng):
    B = rng.normal(size=(len(X),2)); s1, s2 = .5+.5*abs(X[:,0]), .5+.5*abs(X[:,1]); rho = .8*np.tanh(X[:,2]/2)
    return np.c_[s1*B[:,0], s2*(rho*B[:,0]+np.sqrt(1-rho**2)*B[:,1])]
drawX = lambda n, c, rng: c*MU0 + SDX*rng.normal(size=(n,5))
P = np.array([[0.,1.],[1.,0.]])
def permuted(o):
    S = o['L'] @ np.swapaxes(o['L'],1,2); Sp = P @ S @ P.T
    return dict(mu=o['mu']@P.T, L=np.linalg.cholesky(Sp), Y=o['Y']@P.T)
def symroot(o):
    S = o['L'] @ np.swapaxes(o['L'],1,2); w, V = np.linalg.eigh(S)
    return dict(mu=o['mu'], L=V @ (np.sqrt(w)[...,None]*np.swapaxes(V,1,2)), Y=o['Y'])
rows = []
for rep in range(R0, R1):
    t0 = time.time()
    rng = np.random.default_rng(CFG['SEED'] + rep + 10_000)
    beta = rng.uniform(0, 1, size=(5,2))
    Xtr = drawX(1000, 0., rng); Ytr = mean_fn(Xtr, beta) + noise(Xtr, rng)
    net = deep.DeepLocalCov(Xtr, Ytr, CFG, rng, CFG['SEED'] + rep)
    Xc = Xtr[net.cal_idx]; cal = net.outputs(Xc, Ytr[net.cal_idx])
    for c in [0.0, 1.5]:
        Xu = drawX(1000, c, rng); r = cp.fit_density_ratio(Xtr, Xu)
        Xte = drawX(300, c, rng); Xrep = np.repeat(Xte, 200, 0); Yrep = mean_fn(Xrep, beta) + noise(Xrep, rng)
        test = net.outputs(Xrep, Yrep); rc, rt = r(Xc), r(Xrep)
        variants = {'chol_orig': (cal, test), 'chol_swapped': (permuted(cal), permuted(test)),
                    'sym_orig': (symroot(cal), symroot(test)),
                    'sym_swapped': (symroot(permuted(cal)), symroot(permuted(test)))}
        cov = {}
        for name, (a, b) in variants.items():
            g = np.random.default_rng(rep*7 + int(10*c))   # same resamples for every variant
            res = cp.deep_euc(a, b, .1, net.ys, rc, CFG['B'], g, 'text')
            cc = res['covered'].reshape(-1,200).mean(1); cov[name] = res['covered']
            rows.append(dict(rep=rep, c=c, variant=name, coverage=100*cc.mean(),
                             cond_dev=100*np.mean(np.abs(cc-.9)),
                             area=float(np.median(res['vol'].reshape(-1,200)[:,0]))))
        w0 = cp.deep_weighted(cal, test, .1, net.ys, rc, rt)['covered']
        w1 = cp.deep_weighted(*variants['chol_swapped'], .1, net.ys, rc, rt)['covered']
        rows.append(dict(rep=rep, c=c, variant='WCP_disagree_frac', coverage=float(np.mean(w0 != w1))))
        rows.append(dict(rep=rep, c=c, variant='EUc_chol_disagree_frac',
                         coverage=float(np.mean(cov['chol_orig'] != cov['chol_swapped']))))
        rows.append(dict(rep=rep, c=c, variant='EUc_sym_disagree_frac',
                         coverage=float(np.mean(cov['sym_orig'] != cov['sym_swapped']))))
    print(rep, round(time.time()-t0, 1), flush=True)
pd.DataFrame(rows).to_csv(OUT, index=False)
