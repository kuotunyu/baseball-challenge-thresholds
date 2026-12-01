"""Plan v2 S3: signal-detection model per role, P(challenge | w, c, g) = a_g * Phi((w - tau_g - x_c'beta) / sigma_g),
threshold tau, noise sigma and attention a free by inning group; state shifts beta shared. Descriptive only.
Reports tau_9 - tau_13, sigma_9 / sigma_13, a_9 / a_13 with game-bootstrap percentile intervals.
  python -I p3_sdt.py [B]   -> work/p3_abs/sdt.json"""
import os, sys, json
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


def fit(r, n, y, start=None):
    s = K.role.values == r; Gs, Zs, ws, ns, ys = G[s], Z[s], w[s], n[s], y[s]
    keep = ns > 0; Gs, Zs, ws, ns, ys = Gs[keep], Zs[keep], ws[keep], ns[keep], ys[keep]
    nz = Zs.shape[1]

    def f(th):
        tau, lsig, la, beta = th[:4], th[4:8], th[8:12], th[12:]
        sig = np.exp(Gs @ lsig); a = 1 / (1 + np.exp(-(Gs @ la)))
        z = (ws - Gs @ tau - Zs @ beta) / sig
        Phi = norm.cdf(z); phi = norm.pdf(z)
        p = np.clip(a * Phi, 1e-12, 1 - 1e-12)
        ll = (ys * np.log(p) + (ns - ys) * np.log(1 - p)).sum()
        dp = ys / p - (ns - ys) / (1 - p)
        g_tau = dp * (-a * phi / sig); g_lsig = dp * (-a * phi * z); g_la = dp * (p * (1 - a))
        grad = np.concatenate([Gs.T @ g_tau, Gs.T @ g_lsig, Gs.T @ g_la, Zs.T @ g_tau])
        return -ll, -grad
    th0 = start if start is not None else np.concatenate([np.full(4, 1.0), np.zeros(4), np.full(4, 1.0), np.zeros(nz)])
    # Tight stopping rule: with the default rule L-BFGS-B stopped with |gradient| ~ 0.3 on the flat
    # batting-side likelihood, at a point that depended on BLAS rounding (found in a replication test on a second computer).
    # With these tolerances four different starts reach the same optimum (diag_sdt_converge.py).
    res = minimize(f, th0, jac=True, method='L-BFGS-B', options=dict(maxiter=100000, maxfun=100000, ftol=1e-15, gtol=1e-9, maxcor=50))
    return res.x, bool(res.success)


def summarize(th):
    return dict(tau_diff=float(th[3] - th[0]), sigma_ratio=float(np.exp(th[7] - th[4])),
                a_ratio=float((1 / (1 + np.exp(-th[11]))) / (1 / (1 + np.exp(-th[8])))),
                tau=[float(x) for x in th[:4]], sigma=[float(np.exp(x)) for x in th[4:8]], a=[float(1 / (1 + np.exp(-x))) for x in th[8:12]])


def counts(m=None):
    wrow = np.ones(len(idx)) if m is None else m[gidx]
    return np.bincount(idx, weights=wrow, minlength=len(K)), np.bincount(idx, weights=wrow * chal, minlength=len(K))


Bn = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
n, y = counts(); out = {}; starts = {}
for r in (0, 1):
    th, ok = fit(r, n, y); starts[r] = th
    out[['offense', 'defense'][r]] = dict(point=summarize(th), converged=ok)
print(json.dumps(out, indent=1))
for r in (0, 1):
    reps, bad = [], 0
    for rep in range(Bn):
        rng = np.random.default_rng([SEED, rep]); m = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)
        nb, yb = counts(m); th, ok = fit(r, nb, yb, start=starts[r]); bad += (not ok); reps.append(summarize(th))
    o = out[['offense', 'defense'][r]]; o['B'] = Bn; o['nonconverged'] = bad
    for k in ('tau_diff', 'sigma_ratio', 'a_ratio'):
        v = np.array([q[k] for q in reps]); o[k + '_pct95'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
json.dump(out, open(os.path.join(P.OUT, 'sdt.json'), 'w'), indent=1)
print(json.dumps({k: {kk: v for kk, v in o.items() if kk.endswith('pct95') or kk == 'nonconverged'} for k, o in out.items()}, indent=1))
