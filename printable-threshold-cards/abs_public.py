"""Public replication, step 2: MLB 2026 ABS cross-league results (Section 5), from public data only.

Inputs (no restricted CPBL text and no intermediate file from the authors' machine is read):
  R  Rebas Open Data release ZIPs (same five archives as step 1)        -> CPBL win-probability model and CPBL pitches
  W  WhartonSABI/abs repository, data/analysis/pitch_ledger.parquet      -> MLB 2026 called pitches with known ABS calls
  G  WhartonSABI/abs repository, data/analysis/game_metadata.csv          -> which half-innings were played (rate denominator),
     inferred with the ledger (halfinnings_from_ledger); the authors' run used MLB StatsAPI playByPlay files instead
     (option --statsapi), with identical half-innings for all eligible games

Reproduces:
  N14  2,425 games with eligible called pitches; N15  354,722 eligible called pitches
  C table  challenge values C1, C2 by half-inning and score difference (authors' work/abs/c37_C_v2_base.csv)
  N62  the 108-number integer ABS card (authors' work/abs/c49_card108_int.csv)
  N34  108-number integer card vs simulated players, all games, extra innings included: +0.29 (95% CI 0.26-0.31)
  N35  "challenge only if more likely than not" vs simulated players: -0.65 (-0.69 to -0.60)
  N47  108-number integer card vs the value players actually recovered, regulation innings: +0.21 (0.13-0.29)
  N48a same as N47 under the literature-form perception model (196_recompute.py, "paper122"): +0.05
  N48b (with --context-params) same as N47 under the context-dependent perception model ("context170"): +0.07
  N49  card and C estimated on the first 1,212 games (by game number), scored on the last 1,213: +0.27 (0.23-0.31)
  optional (--card-compare): the card-method comparison of c54_abs_card_compare.py (N36-N39, N61), about 40 minutes
  per game split.
The parameter file of the context model (second value of N48) is an input, not fitted here: it is fitted on the
ledger alone by the authors' codex_n48/context.py (SHA-256 4c70f47b...6d55); see README.

The logic is copied from the authors' working scripts without changes to the method:
  we_model.py (win probability with counts), c16_flagship.py sections 1 and 3 (ledger, call values, perception),
  c21_rules_test.py (sim, draw, beh), c22_inning_card.py (KF, count classes), c22c_cpbl_inning_card.py (CPBL pitches),
  c45_abs_inputs.py "half" (half-innings played), c24_dp_diff.py (make_vd, run distribution), c37_abs_dp_v2.py
  (build, solve), c49_abs_card108_int.py (card and simulation), codex_193/196_recompute.py (holdout and paper122),
  c54_abs_card_compare.py (card-method comparison). Only paths, input reading and output files differ. The behaviour
  parameters KF of the simulated players are the published constants fitted in c21_rules_test.py (also used by c49).

Usage:
  python abs_public.py --rebas <folder with Rebas ZIPs> --ledger <pitch_ledger.parquet> --metadata <game_metadata.csv>
                       (or, as in the authors' run, --statsapi <folder with 2026 *.json.gz> instead of --metadata)
                       --out <output folder> [--seeds 24] [--context-params <context_parameters.csv>] [--card-compare [--split 20261122]] [--compare <authors' work folder>]
Requires numpy, pandas, scipy and pyarrow (to read the parquet file). wp_public.py (step 1) must be in the same folder.
Outputs in --out: manifest.json, halfinnings_2026.csv (plus statsapi_files.csv with --statsapi), c37_C_v2_base.csv, c37_C_v2_train.csv,
  card108_int.csv, results.json, run.log, and with --card-compare c54_abs_compare[_split<seed>].csv, c54_abs_cards[...].csv
"""
import argparse, glob, gzip, hashlib, json, os, platform, sys, time
from functools import lru_cache
import numpy as np
import pandas as pd

LEDGER_SHA = "2534cc949cf2654c9fd26e34ca0026cef6531da36ba7a40cdc4e4611f6559364"
KF = [2.705, 1.323, 0.252, 0.836]          # behaviour parameters of the simulated players (c22_inning_card.py; fitted in c21_rules_test.py)
SIG = {True: 2.51, False: 1.65}; STK = {True: -0.090, False: -0.042}; ATT = {True: 0.68, False: 0.86}
SH2 = {True: -3.33, False: -0.84}; SHL = {True: 0.44, False: 0.62}          # Pathak (2026) perception and behaviour, as in c16
GRID = np.arange(-25, 25.001, 0.02)
DS = np.arange(-8, 9)
EXPECTED = {  # authors' reported values (c49_abs_card108_int.log, 196_results.csv), for --compare
    "N34": (0.2855, 0.2592, 0.3121), "N35": (-0.6454, -0.6914, -0.6016), "N47": (0.2057, 0.1252, 0.2899),
    "N48a": (0.050490, -0.032668, 0.135789), "N48b": (0.069664, -0.016931, 0.153974), "N49": (0.266126, 0.227288, 0.305516)}


class Log:
    def __init__(self, path): self.fh = open(path, "w", encoding="utf-8"); self.t0 = time.time()
    def __call__(self, msg):
        print(msg, flush=True); self.fh.write(msg + "\n"); self.fh.flush()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- win probability with counts (we_model.py)
def make_we(D):
    POOL = D[~((D.half == "bot") & (D.inning >= 9))]
    START = D[(D.outs == 0) & (D.bases == 0) & (D.balls == 0) & (D.strikes == 0)].drop_duplicates(["year", "seq", "inning", "half"])
    _ST = START.groupby(["inning", "half", "sd"]).homewin.agg(["mean", "size"])

    @lru_cache(None)
    def rundist(outs, bases, b=0, s=0):
        x = POOL[(POOL.outs == outs) & (POOL.bases == bases) & (POOL.balls == b) & (POOL.strikes == s)]
        return tuple(x.runs_rest.clip(upper=8).value_counts(normalize=True).sort_index().items())

    @lru_cache(None)
    def we_start(inning, half, diff):
        inning = min(inning, 9)
        if half == "bot" and inning >= 9 and diff > 0: return 1.0
        if half == "top" and inning > 9: inning = 9
        key = (inning, half, diff)
        if key in _ST.index and _ST.loc[key, "size"] >= 30: return float(_ST.loc[key, "mean"])
        if diff >= 6: return 0.995
        if diff <= -6: return 0.005
        m, n = (float(_ST.loc[key, "mean"]), int(_ST.loc[key, "size"])) if key in _ST.index else (0.5, 0)
        if diff == 0: nb = [float(_ST.loc[(inning, half, k), "mean"]) for k in (-1, 1) if (inning, half, k) in _ST.index]
        else: nb = [we_start(inning, half, diff + k) for k in (-1, 1) if abs(diff + k) < abs(diff)]
        prior = np.mean(nb) if nb else 0.5
        return (m * n + prior * 30) / (n + 30)

    def next_half(inning, half):
        return (inning, "bot") if half == "top" else (inning + 1, "top")

    @lru_cache(None)
    def we(inning, half, outs, bases, diff, b=0, s=0):
        if outs >= 3:
            ni, nh = next_half(inning, half)
            if half == "bot" and inning >= 9:
                return 1.0 if diff > 0 else (0.0 if diff < 0 else we_start(ni, nh, 0))
            if half == "top" and inning >= 9 and diff > 0: return 1.0
            return we_start(ni, nh, diff)
        tot = 0.0
        for r, p in rundist(outs, bases, b, s):
            nd = diff - r if half == "top" else diff + r
            if half == "bot" and inning >= 9 and nd > 0: w = 1.0
            else: w = we(inning, half, 3, 0, nd)
            tot += p * w
        return tot
    return we, START


def force_add_batter(bases):
    b1, b2, b3 = bases & 1, bases >> 1 & 1, bases >> 2 & 1
    runs = 0
    if b1:
        if b2:
            if b3: runs = 1
            b3 = 1
        b2 = 1
    return 1 | (b2 << 1) | (b3 << 2), runs


def make_flip(we):
    """|WE(ball) - WE(strike)| for the home team (c16 / c22c)."""
    cl = lambda d: int(max(-8, min(8, d)))
    @lru_cache(None)
    def flip(i, h, o, bs, d, b, s):
        sg = 1 if h == "bot" else -1
        if b == 3: nb, r = force_add_batter(bs); wb = we(i, h, o, nb, cl(d + sg * r))
        else: wb = we(i, h, o, bs, cl(d), b + 1, s)
        ws_ = we(i, h, o + 1, bs, cl(d)) if s == 2 else we(i, h, o, bs, cl(d), b, s + 1)
        return abs(wb - ws_)
    return flip


# ---------------------------------------------------------------- MLB ledger, perception, simulation (c16, c21, c22)
class MLB:
    def __init__(self, ledger_path, flip):
        L = pd.read_parquet(ledger_path)
        L = L[(L.abs_eligible == True) & (L.geometry_available == True) & (L.outs_before <= 2) & (L.balls_before <= 3) & (L.strikes_before <= 2)].copy()
        L = L.sort_values(["game_pk", "pitch_order"]).reset_index(drop=True)
        off = (L.initial_call == "called_strike").values
        edge = L.edge_distance_inches.values
        L["w"] = np.where(off, edge, -edge)
        L["wrong"] = (L.initial_call != L.abs_call).values
        hf = np.where(L.is_top, "top", "bot"); bs = (L.on_1b.notna() * 1 + L.on_2b.notna() * 2 + L.on_3b.notna() * 4).values
        sd = np.where(L.is_top, L.fld_score - L.bat_score, L.bat_score - L.fld_score)
        L["v"] = [flip(int(i), h, int(o), int(b_), int(d), int(b), int(s)) * 100 for i, h, o, b_, d, b, s in
                  zip(L.inning, hf, L.outs_before, bs, sd, L.balls_before, L.strikes_before)]
        L["ad"] = np.abs(sd)
        self.L, self.off, self.bs = L, off, bs
        v = L.v.values
        self.smul = np.ones(len(L)); self.zst = np.zeros(len(L))
        for o in (True, False):
            m_ = off == o; z = (v[m_] - v[m_].mean()) / v[m_].std()
            self.smul[m_] = np.round(np.clip(1 + STK[o] * z, 0.6, 1.4) / 0.05) * 0.05
        for o in (True, False):
            m_ = off == o; self.zst[m_] = (v[m_] - v[m_].mean()) / v[m_].std()
        self.gid = L.game_pk.values; self.team = np.where(off, L.bat_team_id.values, L.fld_team_id.values); self.inn = L.inning.values
        self.wrong = L.wrong.values; self.v = v; self.two = (L.strikes_before == 2).values
        self.starts = np.r_[0, np.flatnonzero(self.gid[1:] != self.gid[:-1]) + 1, len(L)]
        self.G = len(self.starts) - 1; self.TG = 2 * self.G; self.N = len(L)
        b = L.balls_before.values.astype(int); s = L.strikes_before.values.astype(int)
        r1 = L.on_1b.notna().values; r2 = L.on_2b.notna().values; r3 = L.on_3b.notna().values
        self.pa = (L.game_pk.astype(str) + "_" + L.at_bat_number.astype(str)).factorize()[0]
        b3, s2 = b == 3, s == 2; full = b3 & s2; term = b3 | s2
        self.empty = ~(r1 | r2 | r3)
        self.innc = (5 - np.minimum(self.inn, 9)) / 4.0
        self.i9 = np.minimum(self.inn, 9); self.cc = np.select([full, term], [0, 1], 2)
        self._post = {}

    def post_table(self, o, sig):
        key = (o, sig)
        if key not in self._post:
            from scipy.stats import norm
            wv = np.clip(self.L.w.values[self.off == o], -20, 20); hist, e = np.histogram(wv, bins=np.arange(-20, 20.05, 0.05)); mid = (e[:-1] + e[1:]) / 2
            lik = norm.pdf((GRID[:, None] - mid[None, :]) / sig) * hist[None, :]
            self._post[key] = (lik[:, mid > 0].sum(1)) / lik.sum(1)
        return self._post[key]

    def sim(self, d1, d2, att, guard=False):
        starts, team, inn, pa, wrong, v = self.starts, self.team, self.inn, self.pa, self.wrong, self.v
        rec = np.zeros(self.G); nch = 0; nok = 0
        cand = np.flatnonzero(att & (d1 | d2)); gk = np.searchsorted(starts, cand, side="right") - 1
        cur = -1; inv = {}; last = {}; blocked = -1
        for i, k in zip(cand, gk):
            if k != cur: cur = k; inv = {}; last = {}; blocked = -1
            tm = team[i]; n = inv.get(tm, 2)
            if inn[i] >= 10 and last.get(tm) != inn[i]:
                last[tm] = inn[i]
                if n == 0: n = 1; inv[tm] = 1
            if n == 0 or (guard and pa[i] == blocked): continue
            if not (d1[i] if n == 1 else d2[i]): continue
            nch += 1
            if wrong[i]: rec[k] += v[i]; nok += 1; blocked = pa[i]
            else: inv[tm] = n - 1
        return rec, nch, nok

    def draw(self, seed):
        off, smul, N = self.off, self.smul, self.N
        rng = np.random.default_rng(seed)
        sig = np.where(off, SIG[True], SIG[False]) * smul
        r = self.L.w.values + rng.normal(0, 1, N) * sig; ph = np.empty(N)
        for o_ in (True, False):
            for m in np.unique(smul[off == o_]):
                x = (off == o_) & (smul == m); ph[x] = np.interp(r[x], GRID, self.post_table(o_, SIG[o_] * m))
        att = rng.random(N) < np.where(off, ATT[True], ATT[False])
        return r, ph, att

    def beh(self, r, kf):
        off = self.off
        kk = np.where(off, kf[0], kf[1]) + np.where(off, SH2[True], SH2[False]) * self.two - kf[2] * self.zst + (kf[3] if len(kf) > 3 else 0.0) * self.innc
        return r >= kk + np.where(off, SHL[True], SHL[False]), r >= kk


# ---------------------------------------------------------------- half-innings played (c45_abs_inputs.py "half")
def halfinnings(folder):
    rows, files = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*.json.gz"))):
        d = json.load(gzip.open(f, "rt", encoding="utf-8")); pk = int(os.path.basename(f).split(".")[0]); gt = "R"
        seen = {(p["about"]["inning"], bool(p["about"]["isTopInning"])) for p in d.get("allPlays", [])}
        rows += [dict(game_pk=pk, game_type=gt, inning=i, is_top=tp) for i, tp in sorted(seen)]
        files.append(dict(file=os.path.basename(f), bytes=os.path.getsize(f), sha256=sha256(f)))
    return pd.DataFrame(rows), pd.DataFrame(files)


# Half-innings played without the StatsAPI files: inferred from the ledger's called pitches and the
# ledger's game_metadata.csv. Rules: (1) every half-inning up to the last one with a called pitch was played;
# (2) a game that was not completed early ("Final") went at least through the top of the ninth;
# (3) the bottom of the ninth was played unless the home team led after the top of the ninth, judged from
#     the score at the last called pitch of the top of the ninth (checked against the StatsAPI files for 2026);
# (4) LEDGER_EXTRA lists half-innings that were played but contain no called pitch in the ledger
#     (2026: game 824807, completed early by rain, bottom of the 6th).
# With these rules the half-innings played in innings 1-9 of the 2,425 eligible games match the StatsAPI-based
# file exactly, so every result is unchanged.
LEDGER_EXTRA = {(824807, 6, False)}


def halfinnings_from_ledger(ledger_path, metadata_path):
    L = pd.read_parquet(ledger_path, columns=["game_pk", "inning", "is_top", "post_bat_score", "post_fld_score", "pitch_order"])
    M = pd.read_csv(metadata_path)
    early = set(M.loc[M.status != "Final", "game_pk"])
    L = L.assign(t=(L.inning - 1) * 2 + (~L.is_top.astype(bool))).sort_values(["game_pk", "pitch_order"])
    rows = []
    for pk, x in L.groupby("game_pk"):
        lt = int(x.t.max()); last = x[x.t == lt].iloc[-1]
        T = set(range(lt + 1))
        if pk not in early:
            if lt < 16:
                T |= set(range(lt + 1, 17))
            home, away = (last.post_fld_score, last.post_bat_score) if lt % 2 == 0 else (last.post_bat_score, last.post_fld_score)
            if lt >= 16 and lt % 2 == 0 and home <= away:
                T.add(lt + 1)
            if lt == 15 and home <= away:
                T.add(17)
        rows += [dict(game_pk=int(pk), game_type="R", inning=t // 2 + 1, is_top=(t % 2 == 0)) for t in sorted(T)]
    rows += [dict(game_pk=pk, game_type="R", inning=i, is_top=tp) for pk, i, tp in sorted(LEDGER_EXTRA)]
    return pd.DataFrame(rows).drop_duplicates().sort_values(["game_pk", "inning", "is_top"], ascending=[True, True, False]).reset_index(drop=True)


# ---------------------------------------------------------------- challenge values (c24 make_vd, c37 build / solve)
def run_distribution(START):
    st = START[~((START.half == "bot") & (START.inning >= 9))]
    RUN = st.runs_rest.clip(upper=8).value_counts(normalize=True).sort_index()
    return RUN.index.values.astype(int), RUN.values


def make_vd(df, vcol, minn=300, dcol="sd0"):
    df = df.assign(d=df[dcol].clip(-8, 8).astype(int), inn=df.t // 2, seg=np.minimum((df.t // 2) // 3, 2), ad=df[dcol].clip(-8, 8).abs().astype(int))
    g1 = {k: x[vcol].values for k, x in df.groupby(["t", "d"])}; g2 = {k: x[vcol].values for k, x in df.groupby(["inn", "d"])}
    g3 = {k: x[vcol].values for k, x in df.groupby(["seg", "d"])}; g4 = {k: x[vcol].values for k, x in df.groupby(["seg", "ad"])}; lvl = {}; out = {}
    for t in range(18):
        for d in DS:
            for j, (tab, key) in enumerate(((g1, (t, d)), (g2, (t // 2, d)), (g3, (min((t // 2) // 3, 2), d)), (g4, (min((t // 2) // 3, 2), abs(d))))):
                if key in tab and (len(tab[key]) >= minn or j == 3): out[(t, d)] = tab[key]; lvl[(t, d)] = j; break
            else: out[(t, d)] = g4[(min((t // 2) // 3, 2), max(a for s_, a in g4 if s_ == min((t // 2) // 3, 2)))]; lvl[(t, d)] = 4
    return out, lvl


def build(F, H_all, train_mask=None, J=15):
    L, off, smul, v = F.L, F.off, F.smul, F.L.v.values
    keep = (L.inning.values <= 9) if train_mask is None else ((L.inning.values <= 9) & train_mask)
    X = L[keep].reset_index(drop=True); o = off[keep]; sm = smul[keep]; vv = v[keep] / 100.0; w = X.w.values
    X["t"] = (X.inning - 1) * 2 + (~X.is_top); X["sd"] = np.where(X.is_top, X.fld_score - X.bat_score, X.bat_score - X.fld_score)
    first = X.drop_duplicates(["game_pk", "inning", "is_top"])[["game_pk", "inning", "is_top", "sd"]].rename(columns={"sd": "sd0"}); X = X.merge(first, on=["game_pk", "inning", "is_top"], how="left")
    X["idx"] = np.arange(len(X)); ng = X.game_pk.nunique()
    H_ = H_all[H_all.game_pk.isin(X.game_pk.unique()) & (H_all.inning <= 9)]; played = ((H_.inning - 1) * 2 + (~H_.is_top.astype(bool))).value_counts().reindex(range(18), fill_value=0).sort_index().values
    lam = X.groupby("t").size().reindex(range(18), fill_value=0).values / (2 * played)
    z, gw = np.polynomial.hermite_e.hermegauss(J); gw = gw / gw.sum()
    P = np.empty((len(X), J)); sig = np.where(o, SIG[True], SIG[False]) * sm
    for role in (True, False):
        for m in np.unique(sm[o == role]):
            sel = (o == role) & (sm == m); tab = F.post_table(role, SIG[role] * m)
            P[sel] = np.interp(w[sel][:, None] + sig[sel][:, None] * z[None, :], GRID, tab)
    att = np.where(o, ATT[True], ATT[False])
    pools, lvl = make_vd(X, "idx", minn=300); out = {}
    for key, ix in pools.items():
        ix = ix.astype(int); p = P[ix].ravel(); vx = np.repeat(vv[ix], J); wt = (att[ix][:, None] * gw[None, :]).ravel() / len(ix); k = p > 1e-4
        out[key] = (p[k], vx[k], wt[k])
    info = dict(games=ng, called_pitches=len(X), opportunities_per_team_game=float(lam.sum()), pooling_levels=pd.Series(lvl).value_counts().sort_index().to_dict())
    return out, lam, info


def solve(pools, lam, RUNS, RP, R=2, M=160):
    out = np.zeros((18, 17, R + 1)); end = np.zeros((18, 17, R + 1)); Vn = np.zeros((17, R + 1))
    for t in range(17, -1, -1):
        sg = -1 if t % 2 == 0 else 1; cont = np.zeros((17, R + 1))
        if t < 17:
            for i, d in enumerate(DS):
                for rn, pr in zip(RUNS, RP):
                    d2 = int(np.clip(d + sg * rn, -8, 8))
                    if t == 16 and d2 > 0: continue
                    cont[i] += pr * Vn[d2 + 8]
        q = lam[t] / M; assert 0 <= q <= 1; Vs = np.zeros((17, R + 1))
        for i, d in enumerate(DS):
            if t == 17 and d > 0: continue
            p, v, wt = pools[(t, int(d))]; V = cont[i].copy()
            for _ in range(M):
                nv = V.copy()
                for r in range(1, R + 1):
                    c = V[r] - V[r - 1]; nv[r] = V[r] + q * float((wt * np.maximum(p * (v + c) - c, 0)).sum())
                V = nv
            Vs[i] = V
        out[t] = Vs; end[t] = cont; Vn = Vs
    return out, end


def c_table(F, H, RUNS, RP, train_mask=None):
    pools, lam, info = build(F, H, train_mask)
    V, Vend = solve(pools, lam, RUNS, RP)
    rows = []
    for t in range(18):
        for i, d in enumerate(DS): rows.append(dict(t=t, d=int(d), V0=0.0, V1=V[t, i, 1] * 100, V2=V[t, i, 2] * 100, C1=V[t, i, 1] * 100, C2=(V[t, i, 2] - V[t, i, 1]) * 100, C1end=Vend[t, i, 1] * 100, C2end=(Vend[t, i, 2] - Vend[t, i, 1]) * 100))
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------- CPBL pitches not swung at (c22c)
def cpbl_pitches(D, flip):
    P = D[D.pitchCode.isin(["B", "S"]) & (D.inning <= 9) & (D.outs <= 2) & (D.strikes <= 2) & (D.balls <= 3)].copy()
    key = ["inning", "half", "outs", "bases", "sd", "balls", "strikes"]
    U = P[key].drop_duplicates(); U["v"] = [flip(*x) for x in U.itertuples(index=False)]
    P = P.merge(U, on=key); P["v"] *= 100; P["t"] = (P.inning - 1) * 2 + (P.half == "bot")
    P["cc"] = np.select([(P.balls == 3) & (P.strikes == 2), (P.balls == 3) | (P.strikes == 2)], [0, 1], 2)
    P["on"] = (P.bases > 0).astype(int)
    return P


def rd5(x): return np.where(x < 10, np.maximum(1, np.round(x)), np.round(x / 5) * 5)
def rdint(x): return np.maximum(1, np.floor(x + 0.5))


def attach_c(F, P, CD, col="_c"):
    """C at each MLB called pitch (exact threshold) and at each CPBL pitch (card cells), as in c49."""
    L = F.L
    sdL = np.where(L.is_top, L.fld_score - L.bat_score, L.bat_score - L.fld_score).clip(-8, 8).astype(int); tL = np.minimum((F.inn - 1) * 2 + (~L.is_top.values), 17)
    ix = pd.MultiIndex.from_arrays([tL, sdL]); ixP = pd.MultiIndex.from_arrays([P.t.values, P.sd.clip(-8, 8).astype(int).values])
    n1, n2 = CD.C1.reindex(ix).values, CD.C2.reindex(ix).values; eps = 1e-9
    EX = {1: n1 / (F.v + n1 + eps), 2: n2 / (F.v + n2 + eps)}
    for k in (1, 2): P[f"{col}{k}"] = CD[f"C{k}"].reindex(ixP).values
    return EX


def card(F, P, keys, rnd, col="_c"):
    RD = {"5": rd5, "int": rdint, "none": lambda x: x}
    LC = dict(inning=np.asarray(F.i9), cc=np.asarray(F.cc), on=(~np.asarray(F.empty).astype(bool)).astype(int))
    out = {}; tabs = []
    for k in (1, 2):
        g = P.groupby(list(keys)).agg(球=("v", "size"), v=("v", "mean"), C=(f"{col}{k}", "mean")).reset_index(); g["門檻"] = g.C / (g.v + g.C) * 100; g["卡片顯示"] = RD[rnd](g.門檻.values)
        out[k] = pd.DataFrame({c: LC[c] for c in keys}).merge(g, how="left", on=list(keys)).卡片顯示.values / 100; g["剩餘次數"] = k; tabs.append(g)
    return out, pd.concat(tabs)


# ---------------------------------------------------------------- literature-form perception (196_recompute.py "paper122")
def paper_perception(F):
    L, off, v, N = F.L, F.off, F.v, F.N
    from scipy.stats import norm
    lns = np.arange(np.log(.5), np.log(16.) + .01001, .01)
    TABS = np.stack([np.stack([F.post_table(role, float(np.exp(s))) for s in lns]) for role in (True, False)])   # [0]=offense, [1]=defense
    role = (~off).astype(int); x = L.plate_x.to_numpy() * 12; zz = L.plate_z.to_numpy() * 12; bot = L.sz_bot.to_numpy() * 12; top = L.sz_top.to_numpy() * 12
    vertical = np.hypot(np.minimum(abs(zz - bot), abs(zz - top)), np.maximum(abs(x) - 8.5, 0)) <= np.hypot(abs(x) - 8.5, np.maximum(np.maximum(bot - zz, zz - top), 0)) + 1e-12
    speed = pd.to_numeric(L.release_speed, errors="coerce").to_numpy(); speedz = np.zeros(N); logz = np.zeros(N)
    for ro in [0, 1]:
        sel = role == ro; sp = speed[sel]; mu = np.nanmean(sp); speedz[sel] = (np.where(np.isfinite(sp), sp, mu) - mu) / np.nanstd(sp)
        lg = np.log(np.maximum(v[sel], .0001)); logz[sel] = (lg - lg.mean()) / lg.std()
    breaking = L.pitch_type.isin(["SL", "ST", "CU", "KC", "SV", "CS", "CH", "FS", "FO", "SC", "KN"]).to_numpy()
    co = np.array([[.920, .081, .038, .045, -.094], [.500, .127, -.003, -.011, -.043]])[role]
    papersigma = np.exp(co[:, 0] + co[:, 1] * vertical + co[:, 2] * speedz + co[:, 3] * breaking + co[:, 4] * logz)
    w = L.w.values

    def paperdraw(seed):
        rng = np.random.default_rng(seed); r = w + rng.normal(size=N) * papersigma; att = rng.random(N) < np.where(off, .68, .86)
        ls = (np.log(papersigma) - lns[0]) / .01; j = np.floor(ls).astype(int); a = ls - j; xx = np.clip((r - GRID[0]) / .02, 0, len(GRID) - 1); k = np.minimum(np.floor(xx).astype(int), len(GRID) - 2); b = xx - k
        pp = (TABS[role, j, k] * (1 - b) + TABS[role, j, k + 1] * b) * (1 - a) + (TABS[role, j + 1, k] * (1 - b) + TABS[role, j + 1, k + 1] * b) * a
        return r, pp, att
    return paperdraw


def context_perception(F, param_path):
    """Context-dependent perception model of 196_recompute.py ("context170"): role-level sigma and attention from the
    parameter file fitted on the ledger alone (Codex 170 / 385, context.py); prior = adverse called pitches in regulation."""
    from scipy.stats import norm
    from scipy.special import expit
    L, off, inn, N, w = F.L, F.off, F.inn, F.N, F.L.w.values
    pars = pd.read_csv(param_path)
    ctxsigma = np.zeros(N); ctxatt = np.zeros(N); ctxgrid = np.arange(-110, 30.001, .04); edges = np.arange(-100, 12.001, .05); cent = (edges[:-1] + edges[1:]) / 2; tabs = []
    for rr in ["offense", "defense"]:
        p = pars[pars.role == rr].set_index("term").estimate; sel = off == (rr == "offense"); sig = np.exp(p.log_sigma); ctxsigma[sel] = sig; ctxatt[sel] = expit(p.logit_attention)
        prior = sel & (inn <= 9) & L.adverse_challenges_before.gt(0).to_numpy(); h = np.histogram(np.clip(w[prior], edges[0] + .001, edges[-1] - .001), bins=edges)[0]
        lik = norm.pdf((ctxgrid[:, None] - cent) / sig) * h; den = lik.sum(1); post = np.divide(lik[:, cent > 0].sum(1), den, out=np.zeros(len(ctxgrid)), where=den > 1e-290)
        tabs.append((sel, np.maximum.accumulate(post)))

    def ctxdraw(seed):
        rng = np.random.default_rng(seed + 17000); r = w + rng.normal(size=N) * ctxsigma; att = rng.random(N) < ctxatt; pp = np.empty(N)
        for sel, post in tabs: pp[sel] = np.interp(r[sel], ctxgrid, post)
        return r, pp, att
    return ctxdraw


def ci_text(d, idx, TG):
    w = d.sum() / TG * 1.2; b = d[idx].sum(1) / TG * 1.2
    return w, np.percentile(b, 2.5), np.percentile(b, 97.5)


# ---------------------------------------------------------------- card-method comparison (c54_abs_card_compare.py)
def card_compare(F, P, EX, SPLIT, log, outdir):
    N, G = F.N, F.G; T0 = time.time()
    SUF = "" if SPLIT == 20261122 else f"_split{SPLIT}"
    cidL = (np.asarray(F.i9) - 1) * 6 + np.asarray(F.cc) * 2 + (~np.asarray(F.empty).astype(bool)).astype(int)
    cidP = (P.inning.values - 1) * 6 + P.cc.values * 2 + P.on.values
    raw, med = np.zeros((2, 54)), np.zeros((2, 54))
    for k in (1, 2):
        c = P[f"_c{k}"].values; vv = P.v.values
        for j in range(54):
            m = cidP == j; raw[k - 1, j] = c[m].mean() / (vv[m].mean() + c[m].mean()) * 100; med[k - 1, j] = np.median(c[m] / (vv[m] + c[m])) * 100
    CARDS = {"公式卡（整數）": rdint(raw), "公式卡（未取整）": raw.copy(), "中位數卡（整數）": rdint(med)}
    pol = lambda cd: ((cd[0][cidL] / 100), (cd[1][cidL] / 100))
    rng = np.random.default_rng(SPLIT); half = rng.permutation(G); TR = np.zeros(G, bool); TR[half[: G // 2]] = True; TE = ~TR
    log(f"[card compare] split seed {SPLIT}: {TR.sum()} card games, {TE.sum()} scoring games")
    draws = lambda seeds: [F.draw(sd) for sd in seeds]
    def sim_card(cd, Dr):
        t1, t2 = pol(cd); return np.mean([F.sim(ph > t1, ph > t2, att, guard=True)[0] for _, ph, att in Dr], 0)
    DSd = draws(range(1000, 1024)); obj = lambda cd: float(sim_card(cd, DSd)[TR].sum())
    cur = rdint(raw).copy(); best = obj(cur); start = best; nev = 1
    STEPS = (-8, -4, -2, -1, 1, 2, 4, 8); stop = "8 passes used"; cells = [(r, j) for r in (0, 1) for j in range(54)]
    for ps in range(8):
        moved = 0
        for (r, j) in cells:
            bj, bv = None, best
            for s_ in STEPS:
                x = cur[r, j] + s_
                if not 1 <= x <= 99: continue
                c2 = cur.copy(); c2[r, j] = x; val = obj(c2); nev += 1
                if val > bv + 1e-9: bj, bv = c2, val
            if bj is not None: cur, best = bj, bv; moved += 1
        log(f"  pass {ps+1}: moved {moved} cells, card-half objective {best:.4f}, {nev} evaluations, {time.time()-T0:.0f} s")
        if moved == 0: stop = "no improvement in a full pass"; break
    log(f"  search start {start:.4f}, end {best:.4f} (+{(best/start-1)*100:.2f}%); stop: {stop}")
    CARDS["搜尋卡（整數）"] = cur
    viol = {nm: int((cd[0] < cd[1]).sum()) for nm, cd in CARDS.items()}
    log(f"  cells where 'one left >= two left' fails: {viol}")
    DE = draws(range(24))
    base = np.mean([F.sim(*F.beh(r, KF), att, guard=True)[0] for r, _, att in DE], 0)
    REF = {"精確門檻（參考）": (EX[1], EX[2]), "過半才挑（參考）": (np.full(N, .5), np.full(N, .5))}
    VAL = {nm: sim_card(cd, DE) for nm, cd in CARDS.items()}
    for nm, (a1, a2) in REF.items(): VAL[nm] = np.mean([F.sim(ph > a1, ph > a2, att, guard=True)[0] for _, ph, att in DE], 0)
    idx = np.random.default_rng(20261117).integers(0, G, (2000, G)); rows = []
    for part, m in (("評分半", TE), ("全部比賽", np.ones(G, bool))):
        sub = np.flatnonzero(m); bidx = idx if m.all() else sub[np.random.default_rng(7).integers(0, len(sub), (2000, len(sub)))]; tg = 2 * len(sub)
        for nm, x in VAL.items():
            d = x - base; e = d[sub].sum() / tg * 1.2; b = d[bidx].sum(1) / tg * 1.2; lo, hi = np.percentile(b, [2.5, 97.5])
            dd = x - VAL["公式卡（整數）"]; e2 = dd[sub].sum() / tg * 1.2; b2 = dd[bidx].sum(1) / tg * 1.2; lo2, hi2 = np.percentile(b2, [2.5, 97.5])
            xr = VAL["精確門檻（參考）"]; rr = x[sub].sum() / xr[sub].sum(); br = x[bidx].sum(1) / xr[bidx].sum(1); lo3, hi3 = np.percentile(br, [2.5, 97.5])
            rows.append(dict(比賽=part, 卡片=nm, 比模擬球員=e, 下界=lo, 上界=hi, 比公式卡整數=e2, 差下界=lo2, 差上界=hi2, 相對精確門檻比例=rr, 比例下界=lo3, 比例上界=hi3))
            log(f"  {part} {nm}: vs simulated {e:+.4f} ({lo:+.4f} to {hi:+.4f}); vs formula integer card {e2:+.4f} ({lo2:+.4f} to {hi2:+.4f}); share of exact {rr:.4f}")
    pd.DataFrame(rows).round(6).to_csv(os.path.join(outdir, f"c54_abs_compare{SUF}.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(卡片=nm, 剩餘次數=r + 1, 局=j // 6 + 1, 球數=["滿球數", "兩好球或三壞球", "其他球數"][(j % 6) // 2], 壘上=["無人", "有人"][j % 2], 門檻=float(cd[r][j]))
                  for nm, cd in CARDS.items() for r in (0, 1) for j in range(54)]).to_csv(os.path.join(outdir, f"c54_abs_cards{SUF}.csv"), index=False, encoding="utf-8-sig")
    return dict(split=SPLIT, search_start=start, search_end=best, search_gain_pct=(best / start - 1) * 100, stop=stop, evaluations=nev, monotonicity_violations=viol, rows=rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebas", required=True, help="folder containing the Rebas release ZIPs (as in step 1)")
    ap.add_argument("--ledger", required=True, help="WhartonSABI/abs data/analysis/pitch_ledger.parquet")
    ap.add_argument("--metadata", help="WhartonSABI/abs data/analysis/game_metadata.csv; half-innings played are then inferred from the ledger (default route)")
    ap.add_argument("--statsapi", help="optional: folder with MLB StatsAPI playByPlay files <gamePk>.json.gz, 2026 regular season; used instead of --metadata, as in the authors' run")
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    ap.add_argument("--seeds", type=int, default=24, help="random perception draws (paper: 24)")
    ap.add_argument("--card-compare", action="store_true", help="also run the card-method comparison (about 40 minutes)")
    ap.add_argument("--split", type=int, default=20261122, help="game-split seed for --card-compare (paper: 20261122, 31, 47)")
    ap.add_argument("--context-params", help="optional: context_parameters.csv of the context perception model (fitted on the ledger alone); adds the second value of N48")
    ap.add_argument("--compare", help="optional: authors' work folder, to compare intermediate files cell by cell")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import wp_public as WP
    os.makedirs(a.out, exist_ok=True); log = Log(os.path.join(a.out, "run.log")); T0 = time.time()
    try:
        import psutil; psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass
    archives = WP.regular_season_archives(a.rebas)
    missing = sorted(set(WP.EXPECTED) - {os.path.basename(p) for _, p in archives})
    if missing: sys.exit(f"missing required archives in {a.rebas}: {missing}")
    import scipy, pyarrow
    env = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, pyarrow=pyarrow.__version__, platform=platform.platform())
    rebas = [dict(file=os.path.basename(p), bytes=os.path.getsize(p), sha256=sha256(p)) for _, p in archives]
    for x in rebas:
        log(f"Rebas {x['file']} sha256 {x['sha256']} {'matches the authors run' if WP.EXPECTED.get(x['file']) == x['sha256'] else 'WARNING: differs from the authors run'}")
    lsha = sha256(a.ledger); log(f"ledger {os.path.basename(a.ledger)} sha256 {lsha} {'matches the authors run' if lsha == LEDGER_SHA else 'WARNING: differs from the authors run'}")

    # 1. win probability (R)
    states, games, ties, _ = WP.build_states(archives)
    D = states.rename(columns={"diff": "sd"})
    we, START = make_we(D); flip = make_flip(we); RUNS, RP = run_distribution(START)
    log(f"Rebas pitch states {len(D)}; {time.time()-T0:.0f} s")
    # 2. MLB ledger (W) and half-innings played (M)
    F = MLB(a.ledger, flip)
    log(f"N14 games {F.G}; N15 eligible called pitches {F.N}; wrong calls {int(F.wrong.sum())}; {time.time()-T0:.0f} s")
    if a.statsapi:
        H, hfiles = halfinnings(a.statsapi)
        hfiles.to_csv(os.path.join(a.out, "statsapi_files.csv"), index=False)
        shs = hashlib.sha256("".join(f"{r.file}{r.sha256}" for r in hfiles.itertuples()).encode()).hexdigest()
        log(f"StatsAPI files {len(hfiles)} (combined sha256 {shs})")
    elif a.metadata:
        H = halfinnings_from_ledger(a.ledger, a.metadata); hfiles = pd.DataFrame(); shs = None
        log(f"half-innings inferred from the ledger and {os.path.basename(a.metadata)} (sha256 {sha256(a.metadata)})")
    else:
        sys.exit("give --metadata (half-innings inferred from the ledger) or --statsapi")
    H.to_csv(os.path.join(a.out, "halfinnings_2026.csv"), index=False); H = pd.read_csv(os.path.join(a.out, "halfinnings_2026.csv"))
    log(f"half-inning rows {len(H)}; {time.time()-T0:.0f} s")
    manifest = dict(sources=dict(R="Rebas Open Data, https://github.com/rebas-tw/rebas.tw-open-data (ODC-By 1.0)",
                                 W="WhartonSABI/abs, https://github.com/WhartonSABI/abs, data/analysis/pitch_ledger.parquet (MIT License)",
                                 M=("MLB StatsAPI, https://statsapi.mlb.com/api/v1/game/<gamePk>/playByPlay, 2026 regular season (see statsapi_files.csv)" if a.statsapi
                                    else "half-innings played inferred from the ledger and WhartonSABI/abs data/analysis/game_metadata.csv (see halfinnings_from_ledger)")),
                    rebas=rebas, ledger=dict(file=os.path.basename(a.ledger), bytes=os.path.getsize(a.ledger), sha256=lsha),
                    statsapi=dict(files=len(hfiles), combined_sha256=shs, note="sha256 of the concatenated file names and SHA-256 values in statsapi_files.csv") if a.statsapi else None,
                    context_params=dict(file=os.path.basename(a.context_params), sha256=sha256(a.context_params)) if a.context_params else None,
                    environment=env, seeds=a.seeds)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # 3. challenge values: full season and first half of the games (c37 base and train)
    games_ = np.unique(F.gid); tr = np.isin(F.gid, games_[: len(games_) // 2])
    res = dict(N14_games=F.G, N15_called_pitches=F.N)
    for tag, mask in (("base", None), ("train", tr)):
        A, info = c_table(F, H, RUNS, RP, mask)
        A.to_csv(os.path.join(a.out, f"c37_C_v2_{tag}.csv"), index=False, encoding="utf-8-sig")
        log(f"C table [{tag}] {info}; at the start, tied: C1 {A.loc[(A.t == 0) & (A.d == 0), 'C1'].item():.3f}, C2 {A.loc[(A.t == 0) & (A.d == 0), 'C2'].item():.3f}; {time.time()-T0:.0f} s")
        res[f"C_table_{tag}"] = info
    CD = pd.read_csv(os.path.join(a.out, "c37_C_v2_base.csv")).set_index(["t", "d"])
    CT = pd.read_csv(os.path.join(a.out, "c37_C_v2_train.csv")).set_index(["t", "d"])

    # 4. CPBL pitches and cards (c22c, c49)
    P = cpbl_pitches(D, flip); EX = attach_c(F, P, CD, "_c"); EXT = attach_c(F, P, CT, "_t")
    K54, K108 = ("inning", "cc"), ("inning", "cc", "on")
    pol = {"精確門檻": EX, "54 格卡（5 的倍數）": card(F, P, K54, "5")[0], "54 格卡（整數）": card(F, P, K54, "int")[0], "108 格卡（5 的倍數）": card(F, P, K108, "5")[0],
           "108 格卡（整數）": card(F, P, K108, "int")[0], "108 格卡（未取整）": card(F, P, K108, "none")[0], "過半才挑": {1: np.full(F.N, .5), 2: np.full(F.N, .5)}}
    t108 = card(F, P, K108, "int")[1]
    CCN = ["滿球數", "兩好球或三壞球", "其他球數"]
    t108["球數"] = t108.cc.map(lambda x: CCN[x]); t108["壘上"] = t108.on.map({0: "無人", 1: "有人"}); t108["卡片顯示"] = t108.卡片顯示.astype(int)
    t108[["剩餘次數", "inning", "球數", "壘上", "球", "v", "C", "門檻", "卡片顯示"]].to_csv(os.path.join(a.out, "card108_int.csv"), index=False, encoding="utf-8-sig", float_format="%.9f")
    res["N62_card"] = dict(numbers=int(len(t108)), min=int(t108.卡片顯示.min()), max=int(t108.卡片顯示.max()))
    for k in (2, 1):
        pv = t108[t108.剩餘次數 == k].pivot_table(index=["cc", "on"], columns="inning", values="卡片顯示").astype(int); pv.index = [f"{CCN[a_]}|{'on base' if b_ else 'empty'}" for a_, b_ in pv.index]
        log(f"\n108-number integer card, {k} challenge(s) left (%; columns = innings 1-9)\n{pv.to_string()}")
    traincard = card(F, P, K108, "int", "_t")[0]
    log(f"CPBL pitches not swung at {len(P)}; {time.time()-T0:.0f} s")

    # 5. simulation (c49: 24 seeds, guard, all games and regulation innings; 196: holdout and paper122)
    N, G, TG, inn = F.N, F.G, F.TG, F.inn
    gk = np.searchsorted(F.starts, np.arange(N), side="right") - 1; ch = F.L.challenge_occurred.values.astype(bool); ov = F.L.is_overturned.fillna(False).values.astype(bool)
    idx = np.random.default_rng(20261117).integers(0, G, (2000, G))
    scopes = (("all games, extra innings included", np.ones(N, bool)), ("regulation innings", inn <= 9))
    acc = {s: {n: [] for n in pol} for s, _ in scopes}; base = {s: [] for s, _ in scopes}; nst = {s: {n: [] for n in pol} for s, _ in scopes}
    hold = []; paper = dict(base=[], card=[])
    paperdraw = paper_perception(F)
    ctxdraw = context_perception(F, a.context_params) if a.context_params else None; context = []
    for sd in range(a.seeds):
        r, ph, att = F.draw(sd); b1, b2 = F.beh(r, KF)
        for s, m9 in scopes:
            base[s].append(F.sim(b1 & m9, b2 & m9, att, guard=True)[0])
            for n, c in pol.items():
                x = F.sim((ph > c[1]) & m9, (ph > c[2]) & m9, att, guard=True); acc[s][n].append(x[0]); nst[s][n].append((x[1], x[2]))
        hold.append(F.sim(ph > traincard[1], ph > traincard[2], att, guard=True)[0])
        r, pp, att = paperdraw(sd); m9 = inn <= 9; b1, b2 = F.beh(r, KF)
        paper["base"].append(F.sim(b1 & m9, b2 & m9, att, guard=True)[0])
        c = pol["108 格卡（整數）"]; paper["card"].append(F.sim((pp > c[1]) & m9, (pp > c[2]) & m9, att, guard=True)[0])
        if ctxdraw:
            _, pp, att = ctxdraw(sd); context.append(F.sim((pp > c[1]) & m9, (pp > c[2]) & m9, att, guard=True)[0])
        if sd % 6 == 5: log(f"seed {sd+1}/{a.seeds}; {time.time()-T0:.0f} s")
    tab = []
    for s, m9 in scopes:
        A = np.zeros(G); np.add.at(A, gk[ch & ov & m9], F.v[ch & ov & m9])
        B0 = np.mean(base[s], 0); M = {n: np.mean(x, 0) for n, x in acc[s].items()}
        log(f"\n=== {s} ({a.seeds} seeds; wins per team per 120 games; 2,000 game-bootstrap draws, 95% interval) ===")
        for n in pol:
            st = np.array(nst[s][n]).mean(0)
            e1 = ci_text(M[n] - B0, idx, TG); e2 = ci_text(M[n] - A, idx, TG); e3 = ci_text(M[n] - M["108 格卡（整數）"], idx, TG)
            log(f"{n:<16} vs simulated players {e1[0]:+.4f} ({e1[1]:+.4f} to {e1[2]:+.4f}) | vs actual {e2[0]:+.4f} ({e2[1]:+.4f} to {e2[2]:+.4f}) | "
                f"vs 108 integer card {e3[0]:+.4f} ({e3[1]:+.4f} to {e3[2]:+.4f}) | challenges per team-game {st[0]/TG:.3f}, overturn rate {st[1]/st[0]:.3f}")
            tab.append(dict(scope=s, policy=n, vs_simulated=e1, vs_actual=e2, vs_card108_int=e3, challenges_per_team_game=st[0] / TG, overturn_rate=st[1] / st[0]))
    get = lambda s, n, k: next(x[k] for x in tab if x["scope"] == s and x["policy"] == n)
    res["N34"] = get(scopes[0][0], "108 格卡（整數）", "vs_simulated"); res["N35"] = get(scopes[0][0], "過半才挑", "vs_simulated")
    res["N47"] = get(scopes[1][0], "108 格卡（整數）", "vs_actual"); res["simulation_table"] = tab
    # N49: holdout (196): card and C from the first half of the games, scored on the second half, all innings, vs simulated players
    B0 = np.mean(base[scopes[0][0]], 0); ids = np.arange(G // 2, G); d = (np.mean(hold, 0) - B0)[ids]
    ixh = np.random.default_rng(20261117).integers(len(ids), size=(2000, len(ids))); conv = 1.2 / (2 * len(ids))
    res["N49"] = (float(d.sum() * conv), *map(float, np.percentile(d[ixh].sum(axis=1) * conv, [2.5, 97.5])))
    # N48a: literature-form perception (paper122), regulation innings, vs actual
    A9 = np.bincount(np.searchsorted(F.starts, np.arange(N), side="right") - 1, weights=F.v * (ch & ov & (inn <= 9)), minlength=G)
    d = np.mean(paper["card"], 0) - A9; ixp = np.random.default_rng(20261117).integers(G, size=(2000, G)); conv = 1.2 / TG
    res["N48a"] = (float(d.sum() * conv), *map(float, np.percentile(d[ixp].sum(axis=1) * conv, [2.5, 97.5])))
    d = np.mean(paper["card"], 0) - np.mean(paper["base"], 0); res["paper122_vs_simulated"] = (float(d.sum() * conv), *map(float, np.percentile(d[ixp].sum(axis=1) * conv, [2.5, 97.5])))
    if ctxdraw:
        d = np.mean(context, 0) - A9; res["N48b"] = (float(d.sum() * conv), *map(float, np.percentile(d[ixp].sum(axis=1) * conv, [2.5, 97.5])))
    log("")
    for k in ("N34", "N35", "N47", "N48a", "N48b", "N49"):
        if k not in res: continue
        e = res[k]; ref = EXPECTED[k]; dec = 4 if k in ("N34", "N35", "N47") else 6
        same = all(round(x, dec) == y for x, y in zip(e, ref))
        log(f"{k} {e[0]:+.6f} (95% CI {e[1]:+.6f} to {e[2]:+.6f}); authors' reported {ref}; equal to {dec} decimals: {same}")
        res[f"{k}_matches_authors_{dec}dp"] = same

    if a.card_compare:
        res["card_compare"] = card_compare(F, P, EX, a.split, log, a.out)

    if a.compare:
        W = a.compare; out = {}
        for mine, theirs in (("c37_C_v2_base.csv", "abs/c37_C_v2_base.csv"), ("c37_C_v2_train.csv", "abs/c37_C_v2_train.csv"), ("card108_int.csv", "abs/c49_card108_int.csv")):
            x = pd.read_csv(os.path.join(a.out, mine)); y = pd.read_csv(os.path.join(W, theirs)); num = x.select_dtypes("number").columns
            out[mine] = dict(identical_bytes=sha256(os.path.join(a.out, mine)) == sha256(os.path.join(W, theirs)), same_shape=x.shape == y.shape,
                             max_abs_diff=float(np.abs(x[num].values - y[num].values).max()) if x.shape == y.shape else None)
        x = pd.read_csv(os.path.join(a.out, "card108_int.csv")); y = pd.read_csv(os.path.join(W, "abs/c49_card108_int.csv"))
        out["card108_int.csv"]["card_numbers_different"] = int((x.卡片顯示.values != y.卡片顯示.values).sum())
        hx = pd.read_csv(os.path.join(a.out, "halfinnings_2026.csv")); hy = pd.read_csv(os.path.join(W, "mlb/halfinnings_2026.csv"))
        pv = lambda h: ((h.inning - 1) * 2 + (~h.is_top.astype(bool)))[h.game_pk.isin(F.L.game_pk.unique()) & (h.inning <= 9)].value_counts().reindex(range(18), fill_value=0).sort_index().tolist()
        out["halfinnings_2026.csv"] = dict(identical_rows=bool(hx.equals(hy)), identical_played_vector=pv(hx) == pv(hy))
        if a.card_compare:
            SUF = "" if a.split == 20261122 else f"_split{a.split}"
            x = pd.read_csv(os.path.join(a.out, f"c54_abs_compare{SUF}.csv")); y = pd.read_csv(os.path.join(W, f"abs/c54_abs_compare{SUF}.csv")); num = x.select_dtypes("number").columns
            out[f"c54_abs_compare{SUF}.csv"] = dict(identical_bytes=sha256(os.path.join(a.out, f"c54_abs_compare{SUF}.csv")) == sha256(os.path.join(W, f"abs/c54_abs_compare{SUF}.csv")), max_abs_diff=float(np.abs(x[num].values - y[num].values).max()))
            x = pd.read_csv(os.path.join(a.out, f"c54_abs_cards{SUF}.csv")); y = pd.read_csv(os.path.join(W, f"abs/c54_abs_cards{SUF}.csv"))
            out[f"c54_abs_cards{SUF}.csv"] = dict(max_abs_diff=float(np.abs(x.門檻.values - y.門檻.values).max()))
        for k, x in out.items(): log(f"compare {k}: {x}")
        res["compare"] = out
    json.dump(res, open(os.path.join(a.out, "results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"done, {time.time()-T0:.0f} s")


if __name__ == "__main__":
    main()
