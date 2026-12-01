"""Diagnostic: is the S3 point estimate an exact optimum?
Refits p3_sdt's model per role with the default L-BFGS-B stopping rule and with tight tolerances, from several starts,
and reports the negative log-likelihood, gradient norm and summary for each. Point estimates only; nothing is written.
  python -I diag_sdt_converge.py"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import p3_lib as P

S = P.load_sample()
K, idx = P.aggregate(S)
chal = S.chal.values.astype(float)
D = lambda v, n: (v[:, None] == np.arange(1, n)[None, :]).astype(float)
Z = np.hstack([D(K.cnt.values, 3), D(K.onb.values, 2), D(K.outs.values, 3), D(K.sg.values, 4), D(K.rem.values, 2)])
G = (K.ig.values[:, None] == np.arange(4)[None, :]).astype(float)
w = K.w.values.astype(float)
n = np.bincount(idx, minlength=len(K)).astype(float); y = np.bincount(idx, weights=chal, minlength=len(K))


def make(r):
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


def summ(th):
    a = 1 / (1 + np.exp(-th[8:12]))
    return 'tau_diff %.6f  sigma_ratio %.6f  a_ratio %.6f  tau1-3 %.4f  a9 %.4f' % (th[3] - th[0], np.exp(th[7] - th[4]), a[3] / a[0], th[0], a[3])


for r in (0, 1):
    f, nz = make(r)
    th0 = np.concatenate([np.full(4, 1.0), np.zeros(4), np.full(4, 1.0), np.zeros(nz)])
    print('== role', ['offense', 'defense'][r])
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=2000))
    print('default    nll %.6f  |g| %.2e  nit %d  msg %s' % (res.fun, np.abs(res.jac).max(), res.nit, res.message)); print('   ', summ(res.x))
    tight = dict(maxiter=100000, maxfun=100000, ftol=1e-15, gtol=1e-9, maxcor=50)
    for lab, st in (('tight/default start', th0), ('tight/from default', res.x),
                    ('tight/start tau0', np.concatenate([np.zeros(4), np.zeros(4), np.full(4, 2.0), np.zeros(nz)])),
                    ('tight/start tau2', np.concatenate([np.full(4, 2.0), np.full(4, 0.5), np.zeros(4), np.zeros(nz)]))):
        q = minimize(f, st, jac=True, method='L-BFGS-B', options=tight)
        print('%-20s nll %.6f  |g| %.2e  nit %d  msg %s' % (lab, q.fun, np.abs(q.jac).max(), q.nit, q.message)); print('   ', summ(q.x))
    q2 = minimize(f, q.x, jac=True, method='BFGS', options=dict(gtol=1e-8, maxiter=20000))
    print('BFGS polish          nll %.6f  |g| %.2e  nit %d  msg %s' % (q2.fun, np.abs(q2.jac).max(), q2.nit, q2.message)); print('   ', summ(q2.x))
