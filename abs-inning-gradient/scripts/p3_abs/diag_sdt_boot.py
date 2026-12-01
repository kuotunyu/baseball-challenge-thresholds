"""Diagnostic: which S3 bootstrap replicates does L-BFGS-B flag as not converged after the tight-tolerance
fix, and are they at an optimum? Refits every replicate exactly as p3_sdt.py does (same seeds, same starts) and, for
flagged ones, also polishes with trust-exact + finite-difference Hessian. Writes work/p3_abs/sdt_boot_diag_from<START>.csv.
  python -I diag_sdt_boot.py"""
import os, sys, csv
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import p3_lib as P

SEED = 20261127
S = P.load_sample()
K, idx = P.aggregate(S)
games, gidx = np.unique(S.game_pk.values, return_inverse=True)
chal = S.chal.values.astype(float)
D = lambda v, n: (v[:, None] == np.arange(1, n)[None, :]).astype(float)
Z = np.hstack([D(K.cnt.values, 3), D(K.onb.values, 2), D(K.outs.values, 3), D(K.sg.values, 4), D(K.rem.values, 2)])
G = (K.ig.values[:, None] == np.arange(4)[None, :]).astype(float)
w = K.w.values.astype(float)
OPT = dict(maxiter=100000, maxfun=100000, ftol=1e-15, gtol=1e-9, maxcor=50)


def objective(r, n, y):
    s = K.role.values == r; Gs, Zs, ws, ns, ys = G[s], Z[s], w[s], n[s], y[s]
    keep = ns > 0; Gs, Zs, ws, ns, ys = Gs[keep], Zs[keep], ws[keep], ns[keep], ys[keep]

    def f(th):
        tau, lsig, la, beta = th[:4], th[4:8], th[8:12], th[12:]
        sig = np.exp(Gs @ lsig); a = 1 / (1 + np.exp(-(Gs @ la)))
        z = (ws - Gs @ tau - Zs @ beta) / sig
        Phi = norm.cdf(z); phi = norm.pdf(z)
        p = np.clip(a * Phi, 1e-12, 1 - 1e-12)
        ll = (ys * np.log(p) + (ns - ys) * np.log(1 - p)).sum()
        dp = ys / p - (ns - ys) / (1 - p)
        g_tau = dp * (-a * phi / sig); g_lsig = dp * (-a * phi * z); g_la = dp * (p * (1 - a))
        return -ll, -np.concatenate([Gs.T @ g_tau, Gs.T @ g_lsig, Gs.T @ g_la, Zs.T @ g_tau])
    return f, Zs.shape[1]


def fd_hess(f, x, h=1e-5):
    H = np.zeros((len(x), len(x)))
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = h
        H[:, i] = (f(x + e)[1] - f(x - e)[1]) / (2 * h)
    return (H + H.T) / 2


n0 = np.bincount(idx, minlength=len(K)).astype(float); y0 = np.bincount(idx, weights=chal, minlength=len(K))
starts = {}
for r in (0, 1):
    f, nz = objective(r, n0, y0)
    th0 = np.concatenate([np.full(4, 1.0), np.zeros(4), np.full(4, 1.0), np.zeros(nz)])
    starts[r] = minimize(f, th0, jac=True, method='L-BFGS-B', options=OPT).x
rows = []
REP0 = int(sys.argv[1]) if len(sys.argv) > 1 else 0   # optional start replicate, to resume an interrupted run
for rep in range(REP0, 2000):
    rng = np.random.default_rng([SEED, rep]); m = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)
    wrow = m[gidx]; n = np.bincount(idx, weights=wrow, minlength=len(K)); y = np.bincount(idx, weights=wrow * chal, minlength=len(K))
    for r in (0, 1):
        f, nz = objective(r, n, y)
        res = minimize(f, starts[r], jac=True, method='L-BFGS-B', options=OPT)
        row = dict(rep=rep, role=r, success=bool(res.success), message=str(res.message), nll=res.fun, gmax=float(np.abs(res.jac).max()),
                   tau_diff=res.x[3] - res.x[0], sigma_ratio=float(np.exp(res.x[7] - res.x[4])),
                   a_ratio=float((1 / (1 + np.exp(-res.x[11]))) / (1 / (1 + np.exp(-res.x[8])))))
        if not res.success:
            q = minimize(f, res.x, jac=True, method='trust-exact', hess=lambda x: fd_hess(f, x), options=dict(gtol=1e-8, maxiter=200))
            row.update(polish_nll=q.fun, polish_gmax=float(np.abs(q.jac).max()), polish_tau_diff=q.x[3] - q.x[0],
                       polish_sigma_ratio=float(np.exp(q.x[7] - q.x[4])),
                       polish_a_ratio=float((1 / (1 + np.exp(-q.x[11]))) / (1 / (1 + np.exp(-q.x[8])))),
                       min_eig=float(np.linalg.eigvalsh(fd_hess(f, q.x)).min()))
            print(row, flush=True)
        rows.append(row)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('rep', 'role'), k))
with open(os.path.join(P.OUT, 'sdt_boot_diag_from%04d.csv' % REP0), 'w', newline='', encoding='utf-8') as fh:
    wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(rows)
print('flagged', sum(not r['success'] for r in rows), 'max gmax among success', max(r['gmax'] for r in rows if r['success']))
