"""Checks of the decomposition with SIMULATED challenge outcomes (no real challenge or overturn data used).
Real rows supply w, state cells, roles and inning groups; chal is drawn from a known model.
  (a) propensity independent of inning group           -> F3 should be ~0
  (b) inning groups randomly reassigned (same supply), propensity shifted late -> F1, F2 ~0, F3 ~ G
  python -I test_synthetic.py"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import p3_lib as P

S = P.load_sample()
print('sample rows', len(S), 'free GB %.1f' % P.free_gb())
rng = np.random.default_rng(1)
S = S.drop(columns=['chal', 'is_overturned', 'challenge_occurred', 'challenger_team_id'])   # never used here


def run(S, logit_fn, label):
    eta = logit_fn(S)
    S = S.assign(chal=(rng.random(len(S)) < 1 / (1 + np.exp(-eta))).astype(np.int8))
    K, idx = P.aggregate(S)
    n = np.bincount(idx, minlength=len(K)).astype(float); y = np.bincount(idx, weights=S.chal.values, minlength=len(K))
    Pr = {}
    for r in (0, 1):
        s = K.role.values == r
        kn = P.knots_for(S.w.values[S.role.values == r])
        b, ok = P.fit_logit(P.design(K[s], kn), y[s], n[s])
        Pr[r] = {g: np.zeros(len(K)) for g in (0, 3)}
        for g in (0, 3):
            Pr[r][g][s] = P.predict(P.design(K[s], kn, ig_override=g), b)
        print('  role', r, 'converged', ok)
    d = P.decompose(K, n, Pr); obs = P.observed_O(K, n, y)
    print('%s: observed G %.4f, model G %.4f, F1 %.4f, F2 %.4f, F3 %.4f, lost %s' % (
        label, obs[0] - obs[3], d['G_model'], d['F1_comp'], d['F2_wdist'], d['F3_prop'],
        {k: round(v, 4) for k, v in d['lost_support'].items()}))


base = lambda S: -4 + 2.5 * np.clip(S.w.values, -3, 3) + 0.3 * S.rem.values - 0.2 * S.sg.values
run(S, base, '(a) no inning effect')
S2 = S.copy(); S2['ig'] = rng.integers(0, 4, len(S2)).astype(np.int8)          # same supply in every group
run(S2, lambda S: base(S) + 0.8 * (S.ig.values == 3) + 0.4 * (S.ig.values == 2), '(b) same supply, late shift')
