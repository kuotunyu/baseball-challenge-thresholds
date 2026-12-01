"""Plan v2 S1 metric: dS = F3(base) - F3(with theta) and dS / F3(base), paired by bootstrap replicate
(both runs use rng = default_rng([SEED, rep]), so replicate rep resamples the same games).
  python -I p3_s1_delta.py -> work/p3_abs/s1/delta.json"""
import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))  # package root
import os, sys, json, glob
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
W = _os.path.join(_ROOT, 'work', 'p3_abs')
rd = lambda p: json.load(open(p, encoding='utf-8'))
b, s = rd(os.path.join(W, 'main', 'point.json')), rd(os.path.join(W, 's1', 'point.json'))
d = []
for f in sorted(glob.glob(os.path.join(W, 'main', 'boot', 'rep_*.json'))):
    g = os.path.join(W, 's1', 'boot', os.path.basename(f))
    if not os.path.exists(g): continue
    x, y = rd(f), rd(g)
    if not (all(x['converged'].values()) and all(y['converged'].values())): continue
    d.append((x['F3_prop'] - y['F3_prop'], (x['F3_prop'] - y['F3_prop']) / x['F3_prop']))
d = np.array(d)
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
out = dict(n_pairs=len(d), F3_base=b['F3_prop'], F3_theta=s['F3_prop'],
           dS=b['F3_prop'] - s['F3_prop'], dS_pct95=pct(d[:, 0]),
           dS_rel=(b['F3_prop'] - s['F3_prop']) / b['F3_prop'], dS_rel_pct95=pct(d[:, 1]))
json.dump(out, open(os.path.join(W, 's1', 'delta.json'), 'w', encoding='utf-8'), indent=1)
print(json.dumps(out, indent=1))
