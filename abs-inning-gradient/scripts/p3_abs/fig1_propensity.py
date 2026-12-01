"""Figure 1: challenge probability by distance w, innings 1-3 vs the ninth, by side.
Lines: fitted propensity averaged over the pooled situation mix of the two inning groups (so only the inning group
differs). Points: observed challenge rates in 0.25-inch bins of w. Model values.
  python -I fig1_propensity.py -> work/p3_abs/figures/fig1_propensity.png, .pdf, fig1_data.csv"""
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import p3_lib as P

S = P.load_sample(); K, idx = P.aggregate(S)
n = np.bincount(idx, minlength=len(K)).astype(float); y = np.bincount(idx, weights=S.chal.values, minlength=len(K))
grid = np.round(np.arange(-3, 4.001, 0.05), 2)
rows = []
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=300, sharey=True)
COL = {0: '#1d4ed8', 3: '#c2410c'}; LAB = {0: 'Innings 1–3', 3: 'Ninth inning'}
for r, ax in zip((0, 1), axes):
    s = K.role.values == r; Kr = K[s]
    kn = P.knots_for(S.w.values[S.role.values == r])
    Xf = P.design(Kr, kn); keep = Xf.std(axis=0) > 0; keep[0] = True
    b, ok = P.fit_logit(Xf[:, keep], y[s], n[s]); assert ok
    mix = S[(S.role == r) & S.ig.isin([0, 3])].groupby('cell').size(); mix = mix / mix.sum()
    cells = pd.DataFrame({'cell': mix.index.values}); c = cells.cell.values
    cells['rem'] = c % 2; cells['sg'] = (c // 2) % 4; cells['outs'] = (c // 8) % 3; cells['onb'] = (c // 24) % 2; cells['cnt'] = c // 48
    for g in (0, 3):
        curve = []
        for wv in grid:
            G = cells.assign(w=wv, ig=g)
            curve.append(float((P.predict(P.design(G, kn, ig_override=g)[:, keep], b) * mix.values).sum()))
        ax.plot(grid, curve, color=COL[g], lw=1.8, label=LAB[g])
        rows += [dict(side=r, ig=g, w=wv, fitted=v) for wv, v in zip(grid, curve)]
        Q = S[(S.role == r) & (S.ig == g) & (S.w.between(-3, 4))]
        bins = np.floor(Q.w / 0.25) * 0.25 + 0.125
        ob = Q.groupby(bins).chal.agg(['mean', 'size']); ob = ob[ob['size'] >= 30]
        ax.plot(ob.index, ob['mean'], 'o', ms=2.5, color=COL[g], alpha=0.55)
    ax.axvline(0, color='#9ca3af', lw=0.8, ls='--')
    ax.set_title(['(a) Batting side', '(b) Fielding side'][r], loc='left', fontsize=10)
    ax.grid(color='#e5e7eb', lw=0.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].set_ylabel('Probability of a challenge'); axes[0].legend(frameon=False, fontsize=8, loc='upper left')
fig.supxlabel('Distance from the zone boundary, w (inches; w > 0: the call would be reversed)', fontsize=9)
fig.tight_layout()
out = os.path.join(P.OUT, 'figures'); os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, 'fig1_propensity.png')); fig.savefig(os.path.join(out, 'fig1_propensity.pdf'))
pd.DataFrame(rows).to_csv(os.path.join(out, 'fig1_data.csv'), index=False)
print('saved')
