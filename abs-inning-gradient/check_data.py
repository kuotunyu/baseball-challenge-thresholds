"""Check that the input files are in place and are the versions used for the paper.

  python check_data.py

The two WhartonSABI files are checked by SHA-256. If the upstream repository has since updated them, the hashes
will differ and the results may differ slightly; the script says so but does not stop.
Retrosheet event files are checked by count (30 team files per season, 2023-2025)."""
import glob, hashlib, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
WS = {
    'data/whartonsabi-abs/data/analysis/pitch_ledger.parquet':
        '2534cc949cf2654c9fd26e34ca0026cef6531da36ba7a40cdc4e4611f6559364',
    'data/whartonsabi-abs/results/state_values.csv':
        'c1d166af2f2656c1d991e3bb2f1177ad950c14272ff3bbbcc4a503e5504cbb60',
}
ok = True
for rel, h in WS.items():
    p = os.path.join(ROOT, *rel.split('/'))
    if not os.path.exists(p):
        print('MISSING ', rel); ok = False; continue
    d = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    print(('ok      ' if d == h else 'DIFFERS ') + rel + ('' if d == h else '  (sha256 %s; the paper used %s)' % (d, h)))
for y in (2023, 2024, 2025):
    n = len(glob.glob(os.path.join(ROOT, 'data', 'retrosheet_events', str(y), '%d*.EV?' % y)))
    print(('ok      ' if n == 30 else 'MISSING ') + 'data/retrosheet_events/%d: %d event files (expected 30)' % (y, n))
    ok &= n == 30
try:
    import numpy, pandas, scipy, pyarrow, matplotlib, psutil  # noqa: F401
    print('ok      Python %s; numpy %s, pandas %s, scipy %s, pyarrow %s, matplotlib %s, psutil %s' % (sys.version.split()[0], numpy.__version__, pandas.__version__, scipy.__version__, pyarrow.__version__, matplotlib.__version__, psutil.__version__))
except Exception as e:
    print('MISSING Python package or broken installation:', repr(e)); ok = False
sys.exit(0 if ok else 1)
