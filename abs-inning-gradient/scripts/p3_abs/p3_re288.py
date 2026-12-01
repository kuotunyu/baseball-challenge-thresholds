"""Plan v2 S1, step 1: RE288 (outs x bases x count -> mean runs to the end of the half-inning) from Retrosheet
2023-2025 regular-season event files, using the included parser (scripts/wp1_parser/retro.py). Innings 1-8 and the top of the ninth only.
  python -I p3_re288.py  -> work/p3_abs/re288.csv"""
import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))  # package root
import os, sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.join(_os.path.join(_ROOT, 'scripts'), 'wp1_parser'))
import numpy as np, pandas as pd
import retro

BALL, STRIKE, FOUL, END = set('BIPV'), set('CSTKMQAOL'), set('FR'), set('XHY')
NONPA = ('SB', 'CS', 'PO', 'WP', 'PB', 'BK', 'DI', 'OA', 'FLE', 'NP')
tot = np.zeros((3, 8, 4, 3)); cnt = np.zeros((3, 8, 4, 3))


def bcode(bases):
    return sum(1 << (b - 1) for b in bases if b in (1, 2, 3))


for year in (2023, 2024, 2025):
    ng = 0
    for raw in retro.read_games(year):
        g = retro.run_game(raw); ng += 1
        plays = [p for p in g['plays'] if not p.get('np') and 'outs0' in p]
        halfruns = {}
        for p in plays: halfruns[(p['inn'], p['half'])] = halfruns.get((p['inn'], p['half']), 0) + p['runs']
        done = {}; prev = None
        for p in plays:
            h = (p['inn'], p['half'])
            if h[0] > 9 or h == (9, 1): prev = None; continue
            seq = ''.join(c for c in (p['pitches'] or '') if c.isalpha())
            cont = prev is not None and prev['half_key'] == h and prev['batter'] == p['batter'] and prev['ev'].startswith(NONPA)
            start = len(prev['seq']) if cont and seq.startswith(prev['seq']) else 0
            b = s = 0
            for i, c in enumerate(seq):
                if i >= start and b <= 3 and s <= 2 and c not in 'NU':
                    before = done.get(h, 0)
                    o = min(p['outs0'], 2)
                    tot[o, bcode(p['bases0']), b, s] += halfruns[h] - before; cnt[o, bcode(p['bases0']), b, s] += 1
                if c in BALL: b += 1
                elif c in STRIKE: s += 1
                elif c in FOUL and s < 2: s += 1
            done[h] = done.get(h, 0) + p['runs']
            prev = dict(half_key=h, batter=p['batter'], ev=p['ev'], seq=seq)
    print(year, 'games', ng)
rows = [dict(outs=o, bases=bb, balls=b, strikes=s, n=int(cnt[o, bb, b, s]), re=tot[o, bb, b, s] / max(cnt[o, bb, b, s], 1))
        for o in range(3) for bb in range(8) for b in range(4) for s in range(3)]
R = pd.DataFrame(rows)
os.makedirs(os.path.join(_ROOT, 'work', 'p3_abs'), exist_ok=True)
R.to_csv(os.path.join(_os.path.join(_ROOT, 'work', 'p3_abs'), 're288.csv'), index=False)
print(R.n.describe()); print(R[(R.bases == 0) & (R.outs == 0)].to_string())
