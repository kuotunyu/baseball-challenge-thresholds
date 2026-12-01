"""Compare work/p3_abs (your run) with reference/p3_abs (the run behind the paper).

  python compare.py [--tol 1e-9]

Point estimates, the run-expectancy table and the figure data are compared in full. Bootstrap replicates are
compared one by one for every replicate present in both (a quick run with --boot 20 checks replicates 0-19).
Bootstrap summaries and intervals are compared only when your run used the same number of replicates (2000).
Every numeric value must agree within --tol (absolute, or relative for values above 1), except sdt.json (1e-4); timings are ignored."""
import argparse, csv, glob, json, math, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(ROOT, 'reference', 'p3_abs'); WRK = os.path.join(ROOT, 'work', 'p3_abs')
ap = argparse.ArgumentParser(); ap.add_argument('--tol', type=float, default=1e-9); TOL = ap.parse_args().tol
SKIP = {'seconds'}
SDT_TOL = 1e-4   # signal-detection model: iterative optimizer on a flat likelihood; agrees across computers to about 1e-7; compared with tolerance 1e-4
rows, bad, NOTE = [], [], []


def leaves(x, pre=''):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in SKIP: continue
            yield from leaves(v, pre + '/' + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from leaves(v, pre + '[%d]' % i)
    else:
        yield pre, x


def same(a, b, tol=None):
    tol = TOL if tol is None else tol
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    if isinstance(a, float) and math.isnan(a): return isinstance(b, float) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cmp(label, r, w, keys=None, tol=None):
    L = dict(leaves(r)); M = dict(leaves(w)); n = miss = 0
    for k, v in L.items():
        if keys and not any(k.startswith(p) for p in keys): continue
        n += 1
        if k not in M or not same(v, M[k], tol):
            miss += 1
            if len(bad) < 30: bad.append('%s %s: reference %r, yours %r' % (label, k, v, M.get(k, '<missing>')))
    rows.append((label, n, miss))


def load(p): return json.load(open(p, encoding='utf-8'))


def num(x):
    try: return float(x)
    except ValueError: return x


def csv_rows(p): return [[num(x) for x in r] for r in csv.reader(open(p))]


if not os.path.isdir(WRK): sys.exit('work/p3_abs not found: run run_all.py first')
for v in sorted(os.listdir(REF)):
    rv, wv = os.path.join(REF, v), os.path.join(WRK, v)
    if not os.path.isdir(rv) or v == 'figures': continue
    if not os.path.exists(os.path.join(wv, 'point.json')):
        rows.append((v + '/point.json', 0, 1)); bad.append(v + ': no point.json in your run'); continue
    cmp(v + '/point.json', load(os.path.join(rv, 'point.json')), load(os.path.join(wv, 'point.json')))
    reps = [f for f in sorted(glob.glob(os.path.join(rv, 'boot', 'rep_*.json'))) if os.path.exists(os.path.join(wv, 'boot', os.path.basename(f)))]
    if reps:
        n0 = len(bad); tot = mis = 0
        for f in reps:
            before = len(rows); cmp('x', load(f), load(os.path.join(wv, 'boot', os.path.basename(f)))); _, n, m = rows.pop(before)
            tot += n; mis += m
        rows.append(('%s/boot (%d replicates)' % (v, len(reps)), tot, mis))
    rb, wb = os.path.join(rv, 'boot_summary.json'), os.path.join(wv, 'boot_summary.json')
    if os.path.exists(rb) and os.path.exists(wb) and load(rb)['B'] == load(wb)['B']:
        cmp(v + '/boot_summary.json', load(rb), load(wb))
    rd, wd = os.path.join(rv, 'delta.json'), os.path.join(wv, 'delta.json')
    if os.path.exists(rd) and os.path.exists(wd):
        r, w = load(rd), load(wd)
        if r['n_pairs'] != w['n_pairs']:   # different B: compare the point values only
            r = {k: x for k, x in r.items() if not k.endswith('pct95') and k != 'n_pairs'}
            w = {k: x for k, x in w.items() if not k.endswith('pct95') and k != 'n_pairs'}
        cmp(v + '/delta.json', r, w)
for f in ('dfl.json', 'sdt.json'):
    if not os.path.exists(os.path.join(WRK, f)):
        rows.append((f, 0, 1)); bad.append(f + ' missing in your run'); continue
    r, w = load(os.path.join(REF, f)), load(os.path.join(WRK, f))
    if f == 'dfl.json':
        if r['B'] != w['B']:   # different B: compare the point estimates only
            r = {k: v for k, v in r.items() if not k.endswith('pct95') and k not in ('B', 'nonconverged')}
            w = {k: v for k, v in w.items() if not k.endswith('pct95') and k not in ('B', 'nonconverged')}
        cmp(f, r, w)
    else:
        sameB = all(r[s]['B'] == w[s]['B'] for s in r)
        # 'nonconverged' counts replicates where L-BFGS-B stopped with ABNORMAL_TERMINATION_IN_LNSRCH at the limit of
        # floating-point precision; which replicates do so depends on the computer, while their estimates agree to ~1e-7.
        # It is reported here for information and not compared.
        for s in r:
            NOTE.append('sdt.json %s nonconverged (information only): reference %s, yours %s' % (s, r[s].pop('nonconverged', None), w[s].pop('nonconverged', None)))
        cmp(f, r, w, None if sameB else ['/offense/point', '/defense/point', '/offense/converged', '/defense/converged'], tol=max(TOL, SDT_TOL))
for f in ('re288.csv', os.path.join('figures', 'fig1_data.csv')):
    pr, pw = os.path.join(REF, f), os.path.join(WRK, f)
    if not os.path.exists(pw): rows.append((f, 0, 1)); bad.append(f + ' missing in your run'); continue
    cmp(f, csv_rows(pr), csv_rows(pw))
w1 = max(len(r[0]) for r in rows)
for lab, n, m in rows: print('%-*s %7d values  %s' % (w1, lab, n, 'ok' if m == 0 else '%d DIFFER' % m))
if bad:
    print('\nFirst differences:'); print('\n'.join(bad))
if NOTE: print('\n' + '\n'.join(NOTE))
nm = sum(m for _, _, m in rows)
print('\n%s: %d values compared, %d differ (tolerance %g; sdt.json %g)' % ('ALL MATCH' if nm == 0 else 'DIFFERENCES FOUND', sum(n for _, n, _ in rows), nm, TOL, max(TOL, SDT_TOL)))
sys.exit(0 if nm == 0 else 1)
