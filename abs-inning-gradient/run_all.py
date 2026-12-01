"""Run every step of the analysis in order, from the public input files to the reported numbers.

  python run_all.py [--boot B] [--from STEP] [--only STEP] [--list]

--boot B   bootstrap replicates for every bootstrapped quantity (default 2000, as in the paper). A smaller B (for
           example 20) is a quick check: replicate r uses the same seed whatever B is, so replicates 0..B-1 must equal
           the reference replicates exactly (compare.py checks this).
Folders, relative to this file:
  data/whartonsabi-abs/data/analysis/pitch_ledger.parquet   and   data/whartonsabi-abs/results/state_values.csv
  data/retrosheet_events/<year>/                            Retrosheet event files for 2023-2025, unzipped
  work/p3_abs/                                              created; every output goes here
Each step runs in its own process. A step that has finished writes work/_done/<step>; rerunning skips it.
Memory guard: a step starts only with at least --min-free GB of free memory (default 8, waits up to 30 minutes),
and is stopped if free memory falls below --stop-free GB (default 6)."""
import argparse, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ('boundary', 'isov', 'knots05', 'core', 'extra', 'ig79', 'asg_pre', 'asg_post', 'stdpen')
GROUPS = ('offense', 'defense', 'left1', 'left2')


def steps(B):
    E = 'p3_abs/p3_estimate.py'
    st = [('re288', 'p3_abs/p3_re288.py', []), ('synthetic_test', 'p3_abs/test_synthetic.py', []),
          ('main_point', E, ['point']), ('main_boot', E, ['boot', '0', str(B)]), ('main_summ', E, ['summ'])]
    st += [('robust_' + v, E, ['point', '--variant', v]) for v in VARIANTS]
    for g in GROUPS:
        st += [('group_%s_point' % g, E, ['point', '--group', g]), ('group_%s_boot' % g, E, ['boot', '0', str(B), '--group', g]),
               ('group_%s_summ' % g, E, ['summ', '--group', g])]
    st += [('s1_point', E, ['point', '--variant', 's1']), ('s1_boot', E, ['boot', '0', str(B), '--variant', 's1']),
           ('s1_summ', E, ['summ', '--variant', 's1']), ('s1_delta', 'p3_abs/p3_s1_delta.py', []),
           ('dfl', 'p3_abs/p3_dfl.py', [str(B)]), ('sdt', 'p3_abs/p3_sdt.py', [str(B)]),
           ('figure1', 'p3_abs/fig1_propensity.py', [])]
    return st


def free_gb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def tree_rss(p):
    import psutil
    try:
        procs = [p] + p.children(recursive=True)
    except psutil.Error:
        return 0
    tot = 0
    for q in procs:
        try:
            tot += q.memory_info().rss
        except psutil.Error:
            pass
    return tot


def main():
    import psutil
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--from', dest='frm'); ap.add_argument('--only'); ap.add_argument('--list', action='store_true')
    ap.add_argument('--min-free', type=float, default=8.0); ap.add_argument('--stop-free', type=float, default=6.0)
    a = ap.parse_args()
    ST = steps(a.boot)
    for x in (a.frm, a.only):
        if x and x not in [n for n, _, _ in ST]: sys.exit('unknown step: %s (python run_all.py --list shows the steps)' % x)
    if a.list:
        for n, s, g in ST: print(n, s, ' '.join(g))
        return
    W = os.path.join(ROOT, 'work'); os.makedirs(os.path.join(W, '_done'), exist_ok=True); os.makedirs(os.path.join(W, 'p3_abs'), exist_ok=True)
    stp = os.path.join(W, 'run_all_status.json')
    status = json.load(open(stp)) if os.path.exists(stp) else {}
    if status.get('_boot') not in (None, a.boot) and not a.only:
        sys.exit('work/ was produced with --boot %s; delete work/ or rerun with the same --boot' % status['_boot'])
    status['_boot'] = a.boot
    logf = open(os.path.join(W, 'run_all.log'), 'a', encoding='utf-8')

    def say(msg):
        print(msg, file=logf, flush=True); print(time.strftime('%H:%M:%S'), msg, flush=True)
    names = [n for n, _, _ in ST]
    i0 = names.index(a.frm) if a.frm else 0
    say('run_all --boot %d' % a.boot)
    for n, script, args in ST[i0:]:
        if a.only and n != a.only: continue
        if os.path.exists(os.path.join(W, '_done', n)) and not a.only: continue
        t_wait = time.time()
        while free_gb() < a.min_free:
            if time.time() - t_wait > 1800:
                say('free memory below %.1f GB for 30 minutes; stopping before %s' % (a.min_free, n)); sys.exit(2)
            time.sleep(30)
        cmd = [sys.executable, '-I', os.path.join(ROOT, 'scripts', script)] + args
        say('== %s  %s  (free %.1f GB)' % (n, ' '.join(cmd[2:]), free_gb()))
        t0 = time.time(); peak = 0; stopped = None
        out = open(os.path.join(W, '_done', n + '.out'), 'w', encoding='utf-8')
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING='utf-8', P3_MIN_FREE=str(a.min_free), P3_STOP_FREE=str(a.stop_free)))
        pp = psutil.Process(p.pid)
        while p.poll() is None:
            peak = max(peak, tree_rss(pp))
            if free_gb() < a.stop_free:
                stopped = 'free memory below %.1f GB' % a.stop_free
                for q in pp.children(recursive=True) + [pp]:
                    try: q.kill()
                    except psutil.Error: pass
                break
            time.sleep(1)
        rc = p.wait(); out.close()
        rec = dict(script=script, args=args, seconds=round(time.time() - t0, 1), peak_mb=round(peak / 2 ** 20, 1), rc=rc)
        if stopped: rec['stopped'] = stopped
        status[n] = rec; json.dump(status, open(stp, 'w'), indent=1)
        say('   rc %s  %.0f s  peak %.0f MB%s' % (rc, rec['seconds'], rec['peak_mb'], ('  STOPPED: ' + stopped) if stopped else ''))
        if rc != 0 or stopped:
            say('step %s failed; see work/_done/%s.out' % (n, n)); sys.exit(1)
        open(os.path.join(W, '_done', n), 'w').close()
    say('all steps done; next: python compare.py')


if __name__ == '__main__':
    main()
