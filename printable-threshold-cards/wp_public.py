"""Public replication, step 1: CPBL win-probability table and its two checks, from Rebas Open Data only.

Reproduces, without any restricted data or intermediate files from the authors' machine:
  N07  1,362 non-tied regular-season games (2023-2026)
  N08  390,489 pitches
  N16  leave-one-season-out Brier score 0.1568
  N17  constant home-win-rate baseline 0.2499
  N18  slope of (final outcome - pre-plate-appearance win probability) on modeled change
       along game paths, 0.968 (95% CI 0.943-0.993)

The logic is copied from the authors' working scripts without changes to the method:
  build_states.py (pitch states), c6_bootstrap_calibration.py part (2) (leave-one-season-out Brier),
  c12_review_checks.py part A (path slope). Only paths, input reading (directly from the release ZIPs)
  and output files differ.

Data: Rebas Open Data, https://github.com/rebas-tw/rebas.tw-open-data (ODC-By 1.0; attribute the source).
Use only the regular-season archives CPBL-<year>-*-OpenData.zip for 2023-2026; "Challenge" archives are the
post-season Challenge series and "TaiwanSeries" archives are the championship series - both are excluded.

Usage:
  python wp_public.py --data <folder with the release ZIPs> --out <empty output folder> [--compare <pitch_states.pkl>]
Outputs in --out:
  manifest.json      archives used (name, size, SHA-256) and environment versions
  pitch_states.csv.gz  one row per pitch before it is thrown
  results.json       all reported numbers, with full precision
  run.log            human-readable log
"""
import argparse, hashlib, io, json, os, platform, re, sys, zipfile
from functools import lru_cache
import numpy as np
import pandas as pd

SEED = 20261110
YEARS = (2023, 2024, 2025, 2026)
STRIKE = {"S", "SW", "FT", "TRY_BUNT"}
FOULS = {"F", "FOUL_BUNT"}
EXPECTED = {  # archives of the authors' run; a different SHA-256 means a different data version
    "CPBL-2023-G1-G150-OpenData.zip": "65f2f063010e6e0d8d2883af41a61eec30ba808f87cb07267bff40947eaf4b0d",
    "CPBL-2023-G151-G300-OpenData.zip": "08c92c86717ddc801b434145bb29540426deff330b8209f0f41734d090937f2c",
    "CPBL-2024-OpenData.zip": "1711009c9d3bac68ca13b2b68f409587fdce2deea3c9fbb5ad68131fccb1d19f",
    "CPBL-2025-OpenData.zip": "3b3289736082076ba825a2931cdd608ba0b9289308daf11a099969d8eb7718f2",
    "CPBL-2026-OpenData.zip": "5bd4de811edf9623460faf3c605866ec9ff02b1fa6fe8c69a31228a8ad0736b6",
}
COLS = ["year", "seq", "inning", "half", "outs", "bases", "diff", "balls", "strikes", "homewin", "rebasWE", "pitchCode", "runs_rest"]


def log(msg, fh):
    print(msg)
    fh.write(msg + "\n")
    fh.flush()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def regular_season_archives(folder):
    out = []
    for name in sorted(os.listdir(folder)):
        m = re.match(r"CPBL-(\d{4})-.*OpenData\.zip$", name)
        if not m or int(m.group(1)) not in YEARS:
            continue
        if "Challenge" in name or "TaiwanSeries" in name:
            continue
        out.append((int(m.group(1)), os.path.join(folder, name)))
    return out


def iter_games(archives):
    """Yield (year, game dict) for every regular-season game file, in a fixed order (year, archive, member)."""
    for y, path in archives:
        with zipfile.ZipFile(path) as z:
            for member in sorted(z.namelist()):
                if re.search(r"-G\d+\.json$", os.path.basename(member)):
                    yield y, json.load(io.TextIOWrapper(z.open(member), encoding="utf-8"))


def build_states(archives):
    """Same logic as build_states.py."""
    seen, pitches, games = set(), [], []
    # diagnostic only (does not change any state): compare the PA-level recorded count with the count
    # before and after the last pitch, and flag reconstructed pre-pitch counts outside 0-3 balls, 0-2 strikes
    chk = dict(plate_appearances=0, both=0, before_last_pitch_only=0, after_last_pitch_only=0, neither=0, illegal_prepitch_counts=0)
    ties = {y: 0 for y in YEARS}
    for y, g in iter_games(archives):
        key = (g.get("seasonId"), g.get("seq"))
        if key in seen:
            continue
        seen.add(key)
        a = sum(int(x) for x in g["awayScores"] if str(x).strip().lstrip("-").isdigit())
        h = sum(int(x) for x in g["homeScores"] if str(x).strip().lstrip("-").isdigit())
        if a == h:
            ties[y] += 1
            continue
        homewin = int(h > a)
        games.append(dict(year=y, seq=g["seq"], away=a, home=h))
        for half, lst in (("top", g["awayPAList"]), ("bot", g["homePAList"])):
            endscore = {}
            for pa in lst:
                k = pa["inning"]
                sc = pa["endAwayScores"] if half == "top" else pa["endHomeScores"]
                endscore[k] = max(endscore.get(k, 0), sc)
            for pa in lst:
                inn, outs, bases = pa["inning"], pa["outs"], pa["bases"]
                diff = -(pa["awayScores"] - pa["homeScores"])  # home minus away, before the plate appearance
                cur = pa["awayScores"] if half == "top" else pa["homeScores"]
                rest = endscore[inn] - cur
                b = s = 0
                pre = (0, 0)
                for ev in pa.get("events") or []:
                    if ev.get("type") != "PITCH":
                        continue
                    pre = (b, s)
                    chk["illegal_prepitch_counts"] += (b > 3 or s > 2)
                    pitches.append((y, g["seq"], inn, half, outs, bases, diff, b, s, homewin, pa["homeWE"], ev.get("pitchCode"), rest))
                    pc = ev.get("pitchCode")
                    if pc == "B":
                        b += 1
                    elif pc in STRIKE:
                        s += 1
                    elif pc in FOULS and s < 2:
                        s += 1
                rec = (pa["balls"], pa["strikes"])
                mb, ma = pre == rec, (b, s) == rec
                chk["plate_appearances"] += 1
                chk["both" if mb and ma else "before_last_pitch_only" if mb else "after_last_pitch_only" if ma else "neither"] += 1
    return pd.DataFrame(pitches, columns=COLS), pd.DataFrame(games), ties, chk


def build_we(T):
    """Win-probability function estimated on the pitch states T (same as c6 part 2 and c12 part A)."""
    POOL = T[~((T.half == "bot") & (T.inning >= 9))]
    RD = {k: tuple(x.clip(upper=8).value_counts(normalize=True).sort_index().items())
          for k, x in POOL[(POOL.balls == 0) & (POOL.strikes == 0)].groupby(["outs", "bases"]).runs_rest}
    ST = (T[(T.outs == 0) & (T.bases == 0) & (T.balls == 0) & (T.strikes == 0)]
          .drop_duplicates(["year", "seq", "inning", "half"]).groupby(["inning", "half", "sd"]).homewin.agg(["mean", "size"]))

    @lru_cache(None)
    def ws(inning, half, diff):
        inning = min(inning, 9)
        key = (inning, half, diff)
        if half == "bot" and inning >= 9 and diff > 0:
            return 1.0
        if key in ST.index and ST.loc[key, "size"] >= 30:
            return float(ST.loc[key, "mean"])
        if diff >= 6:
            return 0.995
        if diff <= -6:
            return 0.005
        m, k = (float(ST.loc[key, "mean"]), int(ST.loc[key, "size"])) if key in ST.index else (0.5, 0)
        nb = [ws(inning, half, diff + j) for j in (-1, 1) if abs(diff + j) < abs(diff) or diff == 0]
        return (m * k + (np.mean(nb) if nb else 0.5) * 30) / (k + 30)

    @lru_cache(None)
    def we(inning, half, outs, bases, diff):
        if outs >= 3:
            ni, nh = (inning, "bot") if half == "top" else (inning + 1, "top")
            if half == "bot" and inning >= 9:
                return 1.0 if diff > 0 else (0.0 if diff < 0 else ws(ni, nh, 0))
            if half == "top" and inning >= 9 and diff > 0:
                return 1.0
            return ws(ni, nh, diff)
        tot = 0.0
        for r, p in RD.get((outs, bases), ((0, 1.0),)):
            nd = diff - r if half == "top" else diff + r
            tot += p * (1.0 if (half == "bot" and inning >= 9 and nd > 0) else we(inning, half, 3, 0, nd))
        return tot
    return we


def brier_loyo(D):
    """c6 part (2): leave-one-season-out prediction at the start of each plate appearance (0-0 count), regulation."""
    PA = D[(D.balls == 0) & (D.strikes == 0) & (D.outs <= 2) & (D.inning <= 9)].drop_duplicates(
        ["year", "seq", "inning", "half", "outs", "bases", "sd"]).copy()
    PA["pred"] = np.nan
    for y in sorted(D.year.unique()):
        we = build_we(D[D.year != y])
        m = PA.year == y
        PA.loc[m, "pred"] = [we(i, h, o, b, int(np.clip(d, -8, 8))) for i, h, o, b, d in
                             zip(PA[m].inning, PA[m].half, PA[m].outs, PA[m].bases, PA[m].sd)]
    brier = float(((PA.pred - PA.homewin) ** 2).mean())
    base = float(((PA.homewin.mean() - PA.homewin) ** 2).mean())
    per_year = {int(y): float(((g.pred - g.homewin) ** 2).mean()) for y, g in PA.groupby("year")}
    pc = PA.pred.clip(1e-4, 1 - 1e-4)
    ll = float(-(PA.homewin * np.log(pc) + (1 - PA.homewin) * np.log(1 - pc)).mean())
    return dict(brier=brier, baseline_brier=base, skill=1 - brier / base, log_loss=ll, per_year_brier=per_year,
                n_states=int(len(PA)), n_games=int(PA[["year", "seq"]].drop_duplicates().shape[0]))


def path_slope(D):
    """c12 part A: slope through the origin of (final outcome - W_pre) on (W_next - W_pre), regulation, game bootstrap."""
    D = D.copy()
    D["ord"] = np.arange(len(D))
    D["hb"] = (D.half == "bot").astype(int)
    PA = D[(D.balls == 0) & (D.strikes == 0) & (D.outs <= 2)].drop_duplicates(
        ["year", "seq", "inning", "half", "outs", "bases", "sd"]).sort_values(["year", "seq", "inning", "hb", "ord"]).copy()
    PA["w0"] = np.nan
    for y in sorted(D.year.unique()):
        we = build_we(D[D.year != y])
        m = PA.year == y
        PA.loc[m, "w0"] = [we(min(i, 9), h, o, b, int(np.clip(d, -8, 8))) for i, h, o, b, d in
                           zip(PA[m].inning, PA[m].half, PA[m].outs, PA[m].bases, PA[m].sd)]
    gb = PA.groupby(["year", "seq"])
    PA["w1"] = gb.w0.shift(-1)
    PA["w1"] = PA.w1.fillna(PA.homewin)
    X = PA[PA.inning <= 9].copy()
    X["dx"] = (X.w1 - X.w0) * 100
    X["dy"] = (X.homewin - X.w0) * 100
    X["g"] = X.groupby(["year", "seq"]).ngroup()
    ng = int(X.g.max() + 1)
    sxx = np.bincount(X.g, X.dx * X.dx, ng)
    sxy = np.bincount(X.g, X.dx * X.dy, ng)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(1000):
        i = rng.integers(0, ng, ng)
        bs.append(sxy[i].sum() / sxx[i].sum())
    return dict(slope=float(sxy.sum() / sxx.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                n_games=ng, n_plate_appearances=int(len(X)), bootstrap_draws=1000, seed=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing the Rebas release ZIPs")
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    ap.add_argument("--compare", help="optional: authors' pitch_states.pkl, to check row-by-row equality")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, "run.log"), "w", encoding="utf-8")
    archives = regular_season_archives(a.data)
    found = {os.path.basename(p_) for _, p_ in archives}
    missing = sorted(set(EXPECTED) - found)
    if missing:
        sys.exit(f"missing required archives in {a.data}: {missing}")
    manifest = dict(
        source="Rebas Open Data, https://github.com/rebas-tw/rebas.tw-open-data (ODC-By 1.0)",
        archives=[dict(year=y, file=os.path.basename(p), bytes=os.path.getsize(p), sha256=sha256(p)) for y, p in archives],
        environment=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, platform=platform.platform()))
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    for x in manifest["archives"]:
        ok = EXPECTED.get(x["file"]) == x["sha256"]
        log(f"archive {x['file']}  {x['bytes']} bytes  sha256 {x['sha256']}  {'matches the authors run' if ok else 'WARNING: differs from the authors run (different data version?)'}", fh)

    states, games, ties, chk = build_states(archives)
    per_year = {int(y): dict(games=int((games.year == y).sum()), ties_excluded=int(ties[y]), pitches=int((states.year == y).sum())) for y in YEARS}
    log(f"games {len(games)} (ties excluded {sum(ties.values())}); pitches {len(states)}; per year {per_year}", fh)
    log(f"count diagnostic (no effect on outputs): PA-level recorded count equals the count before and after the last pitch in {chk['both']}, "
        f"before the last pitch only in {chk['before_last_pitch_only']}, after only in {chk['after_last_pitch_only']}, neither in {chk['neither']} "
        f"of {chk['plate_appearances']} plate appearances; reconstructed pre-pitch counts outside the legal range: {chk['illegal_prepitch_counts']}", fh)
    states.to_csv(os.path.join(a.out, "pitch_states.csv.gz"), index=False)

    if a.compare:
        ref = pd.read_pickle(a.compare)
        same = ref.shape == states.shape and all(ref[c].astype(str).tolist() == states[c].astype(str).tolist() for c in COLS)
        log(f"compare with {a.compare}: shape {ref.shape} vs {states.shape}; identical rows in identical order: {same}", fh)
        if not same:
            k = lambda d: d.groupby(["year", "seq"]).size()
            log(f"  per-game row counts identical: {k(ref).equals(k(states))}", fh)

    D = states.rename(columns={"diff": "sd"})
    b = brier_loyo(D)
    log(f"leave-one-season-out Brier {b['brier']:.6f}; constant home-win-rate baseline {b['baseline_brier']:.6f}; "
        f"skill {b['skill']:.4f}; log loss {b['log_loss']:.6f}; per year {b['per_year_brier']}; "
        f"{b['n_games']} games, {b['n_states']} plate-appearance states", fh)
    s = path_slope(D)
    log(f"path slope {s['slope']:.6f}, 95% CI {s['ci95'][0]:.6f}-{s['ci95'][1]:.6f} "
        f"({s['n_games']} games, {s['n_plate_appearances']} plate appearances, {s['bootstrap_draws']} game bootstrap draws, seed {s['seed']})", fh)

    res = dict(N07_games=len(games), N08_pitches=len(states), per_year=per_year, count_check=chk,
               N16_N17_brier=b, N18_path_slope=s)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    log("done", fh)


if __name__ == "__main__":
    main()
