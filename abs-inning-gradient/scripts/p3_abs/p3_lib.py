"""Shared code for the pre-specified analysis plan, version 2 (available from the author; SHA-256
c116485aab6cde9fa9870cacd5f6272643d62ba70929de5c5d9d1c8c3b031013). Section numbers below refer to that plan.

Everything is computed on an aggregated table: one row per key (role, inning group, state cell, w bin, sign of w).
A game bootstrap only changes the counts, so the design matrix is built once.
No player or umpire names are read."""
import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))  # package root
import os, sys
import numpy as np, pandas as pd

ROOT = _ROOT
LEDGER = os.path.join(ROOT, 'data', 'whartonsabi-abs', 'data', 'analysis', 'pitch_ledger.parquet')
OUT = os.path.join(ROOT, 'work', 'p3_abs')
os.makedirs(OUT, exist_ok=True)
COLS = ['game_pk', 'game_date', 'inning', 'game_type', 'abs_eligible', 'geometry_available', 'tracking_available',
        'adverse_challenges_before', 'boundary_sensitivity_excluded', 'edge_distance_inches', 'adverse_role',
        'adverse_team_id', 'balls_before', 'strikes_before', 'outs_before', 'on_1b', 'on_2b', 'on_3b', 'bat_score',
        'fld_score', 'challenge_occurred', 'challenger_team_id', 'is_overturned', 'correctable_opportunity',
        'pitch_type', 'plate_x', 'plate_z', 'sz_top', 'sz_bot', 'is_top']
IG_LABELS = ['1-3', '4-6', '7-8', '9']
WBIN = 0.05                      # w rounded to 0.05 inch for model fitting (plan section 3)
KNOTS_IN = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
LAMBDA = 1.0                     # L2 penalty on all coefficients except the intercept


def free_gb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def inning_group(inn):
    return np.select([inn <= 3, inn <= 6, inn <= 8], [0, 1, 2], 3)


def load_sample(include_boundary=False, all_pitches=False):
    """Plan section 2. Returns one row per called pitch x adverse side, with derived variables."""
    L = pd.read_parquet(LEDGER, columns=COLS)
    m = ((L.game_type == 'R') & L.abs_eligible.astype(bool) & L.geometry_available.astype(bool)
         & L.tracking_available.astype(bool) & (L.inning <= 9))
    if not all_pitches:
        m &= L.adverse_challenges_before >= 1
    if not include_boundary:
        m &= ~L.boundary_sensitivity_excluded.astype(bool)
    L = L[m].copy()
    L['role'] = (L.adverse_role == 'defense').astype(np.int8)          # 0 offense (batter), 1 defense
    L['w'] = np.where(L.adverse_role == 'offense', L.edge_distance_inches, -L.edge_distance_inches)
    L['ov'] = (L.w > 0).astype(np.int8)
    L['chal'] = (L.challenge_occurred.fillna(False).astype(bool) & (L.challenger_team_id == L.adverse_team_id)).astype(np.int8)
    b, s = L.balls_before.values, L.strikes_before.values
    L['cnt'] = np.where((b == 3) & (s == 2), 0, np.where((s == 2) | (b == 3), 1, 2)).astype(np.int8)
    L['onb'] = ((L.on_1b.fillna(0) > 0) | (L.on_2b.fillna(0) > 0) | (L.on_3b.fillna(0) > 0)).astype(np.int8)
    L['outs'] = L.outs_before.astype(np.int8)
    ad = (L.bat_score - L.fld_score).abs().values
    L['sg'] = np.select([ad == 0, ad == 1, ad <= 3], [0, 1, 2], 3).astype(np.int8)
    L['rem'] = (L.adverse_challenges_before.clip(upper=2) - 1).astype(np.int8)   # 0: one left, 1: two left
    L['ig'] = inning_group(L.inning.values).astype(np.int8)
    I = lambda c: L[c].values.astype(np.int64)
    L['cell'] = (((I('cnt') * 2 + I('onb')) * 3 + I('outs')) * 4 + I('sg')) * 2 + I('rem')   # 144 cells (int64: no overflow)
    L['wb'] = np.round(L.w / WBIN).astype(np.int32)
    return L.reset_index(drop=True)


def add_extra(S):
    """Robustness 6: nearest zone edge (0 sides, 1 top/bottom) and pitch class (0 fastball, 1 breaking, 2 offspeed)."""
    x = 12 * S.plate_x.values; z = 12 * S.plate_z.values
    qx = np.abs(x) - 8.5; qz = np.maximum(12 * S.sz_bot.values - z, z - 12 * S.sz_top.values)
    S['edge'] = (qz > qx).astype(np.int64)
    pt = S.pitch_type.fillna('').values
    S['ptc'] = np.where(np.isin(pt, ['SL', 'CU', 'KC', 'SV', 'ST', 'CS', 'SC']), 1, np.where(np.isin(pt, ['CH', 'FS', 'FO']), 2, 0)).astype(np.int64)
    return S


def add_theta(S):
    """Plan v2 S1: theta = C / (|dRE| + C). C: WhartonSABI marginal run value of the adverse team's challenge
    (state = inning, half, outs, role; one left -> 1_to_0, two left -> 2_to_1). dRE: RE288 (built from Retrosheet
    2023-2025, p3_re288.py) after a ball minus after a strike, with walks (forced advances, run on bases loaded) and
    strikeouts (extra out; third out -> 0)."""
    sv = pd.read_csv(os.path.join(ROOT, 'data', 'whartonsabi-abs', 'results', 'state_values.csv'))
    reg = sv[sv.stage < 54]
    assert (reg.parent_key.str.split('|').str[1].astype(int) == reg.stage % 6).all(), 'stage mapping'
    C1 = {(int(r.stage), r.role): r.marginal_re_1_to_0 for r in sv.itertuples()}
    C2 = {(int(r.stage), r.role): r.marginal_re_2_to_1 for r in sv.itertuples()}
    R = pd.read_csv(os.path.join(OUT, 're288.csv'))
    RE = np.zeros((4, 8, 4, 3)); RE[:3] = R.re.values.reshape(3, 8, 4, 3)            # outs index 3 = inning over
    stage = (S.inning.values - 1) * 6 + (~S.is_top.astype(bool).values).astype(int) * 3 + S.outs.values.astype(int)
    role = np.where(S.role.values == 1, 'defense', 'offense')
    C = np.array([(C1 if k == 0 else C2)[(st, ro)] for st, ro, k in zip(stage, role, S.rem.values)])
    o = S.outs.values.astype(int); b = S.balls_before.values.astype(int); s = S.strikes_before.values.astype(int)
    on = [(S['on_%db' % i].fillna(0).values > 0) for i in (1, 2, 3)]
    bc = on[0] * 1 + on[1] * 2 + on[2] * 4
    # after a strike
    k = s == 2
    re_s = np.where(k, RE[np.minimum(o + 1, 3), bc, 0, 0], RE[o, bc, b, np.minimum(s + 1, 2)])
    # after a ball (walk: forced advances)
    w = b == 3
    f1 = np.ones_like(on[0]); f2 = on[0]; f3 = on[0] & on[1]
    nb1, nb2, nb3 = f1, on[1] | f2, on[2] | f3
    runs = (on[0] & on[1] & on[2]).astype(float)
    bc_w = nb1 * 1 + nb2 * 2 + nb3 * 4
    re_b = np.where(w, runs + RE[o, bc_w, 0, 0], RE[o, bc, np.minimum(b + 1, 3), s])
    dre = np.abs(re_b - re_s)
    S['theta'] = C / (dre + C); S['thb'] = np.round(S.theta / 0.01).astype(np.int64)
    return S


def aggregate(S, extra=()):
    """Collapse to keys (role, ig, cell, wb, ov[, extra]). Returns key table K and the row -> key index."""
    key = ['role', 'ig', 'cell', 'wb', 'ov'] + list(extra)
    K, idx = np.unique(S[key].values, axis=0, return_inverse=True)
    K = pd.DataFrame(K.astype(np.int64), columns=key)          # int64: avoid int8 overflow in role * 144 + cell
    K['w'] = K.wb * WBIN
    cell = K.cell.values
    K['rem'] = cell % 2; K['sg'] = (cell // 2) % 4; K['outs'] = (cell // 8) % 3; K['onb'] = (cell // 24) % 2; K['cnt'] = cell // 48
    return K, idx.ravel()


def rcs_basis(x, knots):
    """Restricted (natural) cubic spline basis (Harrell): linear term plus len(knots)-2 nonlinear terms."""
    k = np.asarray(knots, float); t = len(k); s = (k[-1] - k[0]) ** 2
    cols = [x]
    p = lambda u: np.maximum(u, 0) ** 3
    for j in range(t - 2):
        cols.append((p(x - k[j]) - p(x - k[t - 2]) * (k[t - 1] - k[j]) / (k[t - 1] - k[t - 2])
                     + p(x - k[t - 1]) * (k[t - 2] - k[j]) / (k[t - 1] - k[t - 2])) / s)
    return np.column_stack(cols)


def knots_for(w, interior=KNOTS_IN):
    lo, hi = np.percentile(w, [0.5, 99.5])
    return [lo] + [x for x in interior if lo < x < hi] + [hi]


def design(K, knots, ig_override=None, extra=()):
    """Plan section 3: intercept; w spline; inning group and inning group x spline; state main effects;
    inning group x score group; inning group x challenges left. ig_override sets the inning group (counterfactual)."""
    ig = K.ig.values if ig_override is None else np.full(len(K), ig_override)
    B = rcs_basis(K.w.values.astype(float), knots)
    D = lambda v, n: (v[:, None] == np.arange(1, n)[None, :]).astype(float)      # dummies, first level dropped
    G = D(ig, 4)
    parts = [np.ones((len(K), 1)), B, G]
    for j in range(3): parts.append(B * G[:, [j]])
    parts += [D(K.cnt.values, 3), D(K.onb.values, 2), D(K.outs.values, 3), D(K.sg.values, 4), D(K.rem.values, 2)]
    S4, R2 = D(K.sg.values, 4), D(K.rem.values, 2)
    for j in range(3):
        parts.append(S4 * G[:, [j]]); parts.append(R2 * G[:, [j]])
    for c in extra:
        if c == 'thb': parts.append(K[[c]].values.astype(float) * 0.01)      # theta (continuous, 0.01 bins)
        else: parts.append(D(K[c].values, int(K[c].max()) + 1))
    return np.hstack(parts)


def fit_logit(X, y, n, lam=LAMBDA, tol=1e-9, maxit=50):
    """Penalized binomial logit on aggregated counts (y successes of n). Newton-Raphson. Returns beta, converged."""
    keep = n > 0; X, y, n = X[keep], y[keep], n[keep]
    p = X.shape[1]; beta = np.zeros(p); pen = np.full(p, lam); pen[0] = 0.0
    beta[0] = np.log(max(y.sum(), 0.5) / max(n.sum() - y.sum(), 0.5))

    def obj(b):                                   # penalized log-likelihood
        eta = X @ b
        return float((y * eta - n * np.logaddexp(0, eta)).sum() - 0.5 * (pen * b * b).sum())
    cur = obj(beta)
    for it in range(maxit):
        eta = np.clip(X @ beta, -40, 40); mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - n * mu) - pen * beta
        H = (X * (n * mu * (1 - mu))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g); t = 1.0
        while True:                                # step halving keeps the objective increasing
            new = obj(beta + t * step)
            if new >= cur - 1e-10 or t < 1e-8: break
            t /= 2
        beta = beta + t * step; done = abs(new - cur) < 1e-10 * (1 + abs(cur)) and np.max(np.abs(t * step)) < 1e-6
        cur = new
        if done: return beta, True
    return beta, False


def predict(X, beta):
    return 1 / (1 + np.exp(-(X @ beta)))


def decompose(K, n, P):
    """Plan section 3. n: counts per key (current sample); P[r][g]: predicted challenge probability for every key when
    role r's model is evaluated with inning group g (keys of role r only; others ignored).
    Composition cell = (role, state cell). Returns O for the 8 combinations, Shapley parts and diagnostics."""
    role, ig, cell, ov = K.role.values, K.ig.values, K.cell.values, K.ov.values
    comp = role * 144 + cell
    def p_comp(g):
        c = np.bincount(comp[ig == g], weights=n[ig == g], minlength=288); return c / max(c.sum(), 1e-300)
    pc = {g: p_comp(g) for g in (0, 3)}
    O = {}; lost = {}
    for A in (0, 3):
        for B in (0, 3):
            sel = ig == B
            om = np.divide(pc[A][comp], pc[B][comp], out=np.zeros(len(K)), where=pc[B][comp] > 0)
            lost[(A, B)] = float(pc[A][pc[B] == 0].sum())
            for C in (0, 3):
                pi = np.where(role == 0, P[0][C], P[1][C])
                wgt = (n * om * pi)[sel]
                O[(A, B, C)] = float((wgt * ov[sel]).sum() / wgt.sum())
    # Shapley over the 6 orderings of (composition A, w distribution B, propensity C), from (9,9,9) to (1-3,1-3,1-3)
    import itertools
    parts = np.zeros(3)
    for order in itertools.permutations(range(3)):
        state = [3, 3, 3]
        for f in order:
            before = O[tuple(state)]; state[f] = 0; parts[f] += O[tuple(state)] - before
    parts /= 6
    return dict(O=O, G_model=O[(0, 0, 0)] - O[(3, 3, 3)], F1_comp=parts[0], F2_wdist=parts[1], F3_prop=parts[2],
                lost_support=lost)


def observed_O(K, n, y):
    """Observed overturn rate (share of challenges with w > 0) by inning group, from counts."""
    out = {}
    for g in range(4):
        s = K.ig.values == g
        out[g] = float((y[s] * K.ov.values[s]).sum() / y[s].sum())
    return out
