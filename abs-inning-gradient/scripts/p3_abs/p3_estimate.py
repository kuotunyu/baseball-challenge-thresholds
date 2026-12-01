"""Point estimate and game bootstrap for plan v2, section 4 (P2 main; P1, S2 from the same fits).
  python -I p3_estimate.py point              -> work/p3_abs/<variant>/point.json
  python -I p3_estimate.py boot START END     -> work/p3_abs/<variant>/boot/rep_XXXXX.json (seeded by replicate number)
  python -I p3_estimate.py summ               -> work/p3_abs/<variant>/boot_summary.json
Variants (robustness) are selected with --variant (default main); run_all.py lists them."""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import p3_lib as P

SEED = 20261127


def prepare(S, interior=P.KNOTS_IN, extra=(), std=False):
    """Model fitted on the aggregated table (w rounded to 0.05 inch); decomposition on the original rows (plan section 3;
    an earlier version, corrected before any result was reported, decomposed on the aggregated table).
    Constant columns (e.g. a challenges-left dummy in a sample with two left only) are dropped.
    std=True: non-intercept columns divided by their standard deviation before the L2 penalty (post hoc robustness 9)."""
    K, idx = P.aggregate(S, extra)
    R = S.reset_index(drop=True)
    roles = [r for r in (0, 1) if (S.role.values == r).any()]
    kn = {r: P.knots_for(S.w.values[S.role.values == r], interior) for r in roles}
    X, Xr = {}, {}
    for r in roles:
        Xf = P.design(K[K.role.values == r], kn[r], extra=extra)
        keep = Xf.std(axis=0) > 0; keep[0] = True
        for j in range(1, Xf.shape[1]):                 # drop exact duplicates of an earlier kept column
            if keep[j] and any(keep[i] and np.array_equal(Xf[:, i], Xf[:, j]) for i in range(1, j)): keep[j] = False
        sc = np.ones(Xf.shape[1])
        if std: sc[1:] = np.where(keep[1:], Xf[:, 1:].std(axis=0), 1.0)
        X[r] = Xf[:, keep] / sc[keep]
        Rr = R[R.role.values == r]
        for g in (0, 3):
            Xr[(r, g)] = (P.design(Rr, kn[r], ig_override=g, extra=extra)[:, keep] / sc[keep]).astype(np.float32)
    games, gidx = np.unique(S.game_pk.values, return_inverse=True)
    return dict(K=K, idx=idx, R=R[['role', 'ig', 'cell', 'ov']], kn=kn, X=X, Xr=Xr, gidx=gidx, ng=len(games),
                chal=S.chal.values.astype(float))


def estimate(D, mgame=None):
    """mgame: bootstrap multiplicity of each game (None = original sample)."""
    K, idx, R = D['K'], D['idx'], D['R']
    wrow = np.ones(len(idx)) if mgame is None else mgame[D['gidx']]
    n = np.bincount(idx, weights=wrow, minlength=len(K)); y = np.bincount(idx, weights=wrow * D['chal'], minlength=len(K))
    Pr, conv = {r: {g: np.zeros(len(R)) for g in (0, 3)} for r in (0, 1)}, {}
    for r in (0, 1):
        s = K.role.values == r
        if not s.any(): continue                      # subgroup with one role only
        b, conv[r] = P.fit_logit(D['X'][r], y[s], n[s])
        sr = R.role.values == r
        for g in (0, 3):
            Pr[r][g][sr] = P.predict(D['Xr'][(r, g)].astype(float), b)
    d = P.decompose(R, wrow, Pr); obs = P.observed_O(R, wrow, wrow * D['chal'])
    O = d['O']
    res = dict(O_obs={P.IG_LABELS[g]: obs[g] for g in range(4)}, G_obs=obs[0] - obs[3], G_model=d['G_model'],
               F1_comp=d['F1_comp'], F2_wdist=d['F2_wdist'], F3_prop=d['F3_prop'],
               resid=(obs[0] - O[(0, 0, 0)]) - (obs[3] - O[(3, 3, 3)]),
               two_factor=dict(supply=O[(0, 0, 3)] - O[(3, 3, 3)], propensity=O[(0, 0, 0)] - O[(0, 0, 3)]),
               O_combos={'%s%s%s' % k: v for k, v in O.items()}, lost_support={'%s%s' % k: v for k, v in d['lost_support'].items()},
               converged={str(r): bool(conv[r]) for r in conv})
    if res['G_model'] != 0:
        for k in ('F1_comp', 'F2_wdist', 'F3_prop'): res[k + '_share'] = res[k] / res['G_model']
    return res


def asg_cut(S):
    """Robustness 8: the All-Star break = longest gap between consecutive game dates in July (dates only)."""
    d = np.sort(pd.to_datetime(pd.Series(S.game_date.unique()).astype(str)).unique())
    d = pd.Series(d); jul = d[d.dt.month == 7].reset_index(drop=True)
    gaps = jul.diff().dt.days; i = int(gaps.idxmax())
    return int(jul[i - 1].strftime('%Y%m%d')), int(jul[i].strftime('%Y%m%d'))


def variant(name):
    """Plan section 5. Returns (sample, interior knots, extra covariates)."""
    if name == 'boundary': return P.load_sample(include_boundary=True), P.KNOTS_IN, ()
    S = P.load_sample()
    if name == 'main': return S, P.KNOTS_IN, ()
    if name == 'isov':
        bad = (S.chal == 1) & (S.is_overturned.fillna(False).astype(bool) != (S.ov == 1))
        return S[~bad], P.KNOTS_IN, ()
    if name == 'knots05': return S, list(np.arange(-2.5, 2.51, 0.5)), ()
    if name == 'core': return S[(S.rem == 1) & (S.sg <= 2)], P.KNOTS_IN, ()
    if name == 'extra': return P.add_extra(S), P.KNOTS_IN, ('edge', 'ptc')
    if name == 's1': return P.add_theta(S), P.KNOTS_IN, ('thb',)
    if name == 'stdpen': return S, P.KNOTS_IN, ()                      # post hoc robustness 9 (std=True below)
    if name == 'ig79': return S.assign(ig=np.where(S.ig == 2, 3, S.ig).astype(np.int8)), P.KNOTS_IN, ()
    if name in ('asg_pre', 'asg_post'):
        a, b = asg_cut(S); print('All-Star break between', a, 'and', b)
        gd = pd.to_datetime(S.game_date.astype(str)).dt.strftime('%Y%m%d').astype(int)
        return (S[gd <= a] if name == 'asg_pre' else S[gd >= b]), P.KNOTS_IN, ()
    raise ValueError(name)


def subset(S, which):
    if which == 'all': return S
    if which in ('offense', 'defense'): return S[S.role == (which == 'defense')]
    if which in ('left1', 'left2'): return S[S.rem == (which == 'left2')]
    raise ValueError(which)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('a', nargs='?', type=int); ap.add_argument('b', nargs='?', type=int)
    ap.add_argument('--group', default='all'); ap.add_argument('--variant', default='main')
    a = ap.parse_args()
    tag = a.variant + ('' if a.group == 'all' else '_' + a.group)
    out = os.path.join(P.OUT, tag); os.makedirs(os.path.join(out, 'boot'), exist_ok=True)
    if a.mode == 'summ':
        return summarize(out)
    while P.free_gb() < float(os.environ.get('P3_MIN_FREE', 8)): time.sleep(30)   # thresholds passed by run_all.py
    S, interior, extra = variant(a.variant)
    S = subset(S, a.group)
    D = prepare(S, interior, extra, std=(a.variant == 'stdpen'))
    if a.mode == 'point':
        t0 = time.time(); r = estimate(D)
        r.update(n_rows=int(len(S)), n_games=int(D['ng']), n_challenges=int(S.chal.sum()), group=a.group,
                 knots={str(k): [round(x, 4) for x in v] for k, v in D['kn'].items()}, seconds=round(time.time() - t0, 1))
        ch = S[S.chal == 1]
        r['ov_mismatch_challenged'] = int(((ch.is_overturned.fillna(False).astype(bool)) != (ch.ov == 1)).sum())
        json.dump(r, open(os.path.join(out, 'point.json'), 'w'), indent=1)
        print(json.dumps({k: r[k] for k in ('G_obs', 'G_model', 'F1_comp', 'F2_wdist', 'F3_prop', 'resid', 'converged', 'seconds')}, indent=1))
    elif a.mode == 'boot':
        for rep in range(a.a, a.b):
            f = os.path.join(out, 'boot', 'rep_%05d.json' % rep)
            if os.path.exists(f): continue
            if P.free_gb() < float(os.environ.get('P3_STOP_FREE', 6)): sys.exit('free memory below the stop threshold; stopping before replicate %d' % rep)
            rng = np.random.default_rng([SEED, rep])
            m = np.bincount(rng.integers(0, D['ng'], D['ng']), minlength=D['ng']).astype(float)
            json.dump(estimate(D, m), open(f, 'w'))


def summarize(out):
    import glob
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, 'boot', 'rep_*.json')))]
    pt = json.load(open(os.path.join(out, 'point.json')))
    keys = ['G_obs', 'G_model', 'F1_comp', 'F2_wdist', 'F3_prop', 'F1_comp_share', 'F2_wdist_share', 'F3_prop_share', 'resid']
    summ = dict(B=len(R), nonconverged=sum(1 for r in R if not all(r['converged'].values())))
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in R], float); v = v[np.isfinite(v)]
        summ[k] = dict(est=pt.get(k), pct95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                       se=float(v.std(ddof=1)), n=int(len(v)))
    for part in ('supply', 'propensity'):
        v = np.array([r['two_factor'][part] for r in R]); summ['two_factor_' + part] = dict(
            est=pt['two_factor'][part], pct95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
    summ['share_reported'] = bool(summ['G_model']['pct95'][0] > 0.02)      # denominator guard (plan section 4)
    json.dump(summ, open(os.path.join(out, 'boot_summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
