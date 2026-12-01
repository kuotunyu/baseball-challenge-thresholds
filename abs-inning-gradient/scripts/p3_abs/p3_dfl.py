"""Plan v2 robustness 4: DFL reweighting (no functional form for the challenge propensity).
Weights make the ninth inning's pitches look like innings 1-3 in (role, state cell, w); applied to the ninth inning's
actual challenges they give the overturn rate with early-inning supply and ninth-inning propensity.
  propensity part = O_13 - O_9^DFL ; supply part (F1 + F2) = O_9^DFL - O_9 ; top 1% of weights trimmed (and untrimmed).
  python -I p3_dfl.py [B]   -> work/p3_abs/dfl.json (B game-bootstrap replicates, default 2000; seed as p3_estimate)"""
import os, sys, json
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import p3_lib as P

SEED = 20261127
S = P.load_sample(); S = S[S.ig.isin([0, 3])].reset_index(drop=True)
K, idx = P.aggregate(S)
early = (K.ig.values == 0).astype(float)
games, gidx = np.unique(S.game_pk.values, return_inverse=True)
chal = S.chal.values.astype(float)
X = {}
for r in (0, 1):
    s = K.role.values == r
    kn = P.knots_for(S.w.values[S.role.values == r])
    Kr = K[s]
    B = P.rcs_basis(Kr.w.values.astype(float), kn)
    D = lambda v, n: (v[:, None] == np.arange(1, n)[None, :]).astype(float)
    X[r] = np.hstack([np.ones((s.sum(), 1)), B, D(Kr.cnt.values, 3), D(Kr.onb.values, 2), D(Kr.outs.values, 3), D(Kr.sg.values, 4), D(Kr.rem.values, 2)])


def one(m=None):
    wrow = np.ones(len(idx)) if m is None else m[gidx]
    n = np.bincount(idx, weights=wrow, minlength=len(K)); y = np.bincount(idx, weights=wrow * chal, minlength=len(K))
    psi = np.zeros(len(K)); conv = True
    for r in (0, 1):
        s = K.role.values == r
        ne = np.bincount((K.ig.values[s] == 0).astype(int), weights=n[s], minlength=2)      # [ninth, early] counts
        b, ok = P.fit_logit(X[r], (n * early)[s], n[s]); conv &= ok
        pe = P.predict(X[r], b)
        dens = (pe / (1 - pe)) * (ne[0] / ne[1])                                           # f_13(x|r) / f_9(x|r)
        role_ratio = (ne[1] / n[early == 1].sum()) / (ne[0] / n[early == 0].sum())        # p_13(r) / p_9(r)
        psi[s] = dens * role_ratio
    nine = K.ig.values == 3; ov = K.ov.values
    O13 = (y[~nine] * ov[~nine]).sum() / y[~nine].sum(); O9 = (y[nine] * ov[nine]).sum() / y[nine].sum()
    out = dict(O13=O13, O9=O9, G=O13 - O9, converged=bool(conv))
    for trim in (False, True):
        w = psi[nine]
        if trim:
            cap = np.quantile(np.repeat(w, np.maximum(np.round(y[nine]).astype(int), 0)) if y[nine].sum() > 0 else w, 0.99)
            w = np.minimum(w, cap)
        O9d = (y[nine] * w * ov[nine]).sum() / (y[nine] * w).sum()
        k = 'trim' if trim else 'raw'
        out['O9_dfl_' + k] = O9d; out['prop_' + k] = O13 - O9d; out['supply_' + k] = O9d - O9
    if m is None:
        wch = np.repeat(psi[nine], np.round(y[nine]).astype(int))
        out['weight_quantiles_challenged'] = {str(q): float(np.quantile(wch, q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99, 1.0)}
    return out


Bn = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
pt = one(); print(json.dumps(pt, indent=1))
reps = []
for rep in range(Bn):
    rng = np.random.default_rng([SEED, rep]); m = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)
    reps.append(one(m))
for k in ('G', 'prop_raw', 'supply_raw', 'prop_trim', 'supply_trim'):
    v = np.array([r[k] for r in reps]); pt[k + '_pct95'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
pt['B'] = Bn; pt['nonconverged'] = sum(1 for r in reps if not r['converged'])
json.dump(pt, open(os.path.join(P.OUT, 'dfl.json'), 'w'), indent=1)
print({k: v for k, v in pt.items() if k.endswith('pct95')})
