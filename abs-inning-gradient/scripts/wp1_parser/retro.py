# -*- coding: utf-8 -*-
"""Retrosheet event-file parser. Pure standard library.

Library only. Reads one season's event files, yields per-game objects with a per-play state table:
outs / bases / score before and after, and one record per runner (start base, end base or out, how the
destination was obtained: 'explicit' advance, 'default' from the basic event, or 'implicit' forced push).
Runner identity on the bases is the lineup slot (team, batting position); pinch runners keep the slot.
Player identifiers are held in memory only; callers must not write them out.

Rules implemented beyond a basic parser:
  1. implicit forced advance: a runner whose movement is not written and whose base is the destination of
     another runner is pushed forward one base, chained; past third he scores.
  2. 'X' advances: out if there is no fielding group, or if at least one fielding group (a group containing a
     digit) has no error code 'E<digit>'; safe only if every fielding group carries an error.
  3. 'K+E2' and other 'K+<error>' tails: batter is out unless the advance part moves him ('B-1').
  4. explicit advances override defaults; runners are de-duplicated (one record per runner).
  5. HR: runners not mentioned score (written explicitly in nearly all cases).
  6. an NP record never opens a half-inning; game-end checks handle the htbf (home team bats first) flag.
"""
import os as _os; _ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))  # package root
import glob, os, re

EVDIR = _os.path.join(_ROOT, 'data', 'retrosheet_events')
PAR = re.compile(r'\(([^()]*)\)')
ANNOT = {'UR', 'NR', 'RBI', 'NORBI', 'TUR', 'TH', 'TH1', 'TH2', 'TH3', 'THH', 'WP', 'PB', 'INT', 'AP', 'OBS'}


class ParseError(Exception):
    pass


def split_top(s, sep):
    """Split on sep outside parentheses."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == sep and depth == 0:
            out.append(''.join(cur)); cur = []
        else:
            cur.append(ch)
    out.append(''.join(cur))
    return out


def group_is_out(groups):
    """groups: list of parenthesised strings attached to an out-type element."""
    field = [g for g in groups if re.search(r'\d', g) and g not in ANNOT]
    if not field:
        # no fielding group: '(E5)'-style groups contain a digit, so this means a bare 'X' or annotations only
        return True
    return any(not re.search(r'E\d', g) for g in field)


BASE_OF = {'1': 1, '2': 2, '3': 3, 'H': 4, 'B': 0}


def running(tok, mv):
    """Running event(s) like 'SB2;SB3', 'CS2(26)', 'PO1(E3)', 'POCSH(1E2)', 'WP', 'BK'. Updates mv."""
    for x in tok.split(';'):
        x = x.strip()
        if not x:
            continue
        m = re.match(r'SB([23H])', x)
        if m:
            to = BASE_OF[m.group(1)]; mv[to - 1] = ('safe', to, 'default'); continue
        m = re.match(r'(POCS|CS)([23H])(.*)$', x)
        if m:
            to = BASE_OF[m.group(2)]; gs = PAR.findall(m.group(3))
            if group_is_out(gs):
                mv[to - 1] = ('out', to, 'default')
            else:
                mv[to - 1] = ('safe', to, 'default')
            continue
        m = re.match(r'PO([123])(.*)$', x)
        if m:
            fr = int(m.group(1)); gs = PAR.findall(m.group(2))
            if group_is_out(gs):
                mv[fr] = ('out', fr, 'default')
            continue
        if re.match(r'(WP|PB|BK|DI|OA|NP|FLE\d*|OBS)$', x):
            continue
        raise ParseError('running:' + x)


def basic(b, mv):
    """Basic event -> default moves in mv. Returns kind string."""
    if re.match(r'K', b):
        head, _, tail = b.partition('+')
        if re.fullmatch(r'K\d*', head):
            mv[0] = ('out', 1, 'default')
            if tail:
                if re.match(r'E\d', tail):        # K+E2: batter out unless advance part moves him
                    pass
                else:
                    running(tail, mv)
            return 'K'
        raise ParseError('K:' + b)
    m = re.match(r'(IW|I|W)(\+(.*))?$', b)
    if m and not b.startswith('WP'):
        mv[0] = ('safe', 1, 'default')
        if m.group(3):
            t = m.group(3)
            if re.match(r'E\d', t):
                pass
            else:
                running(t, mv)
        return 'W'
    if re.match(r'HP$', b):
        mv[0] = ('safe', 1, 'default'); return 'HP'
    if re.match(r'(HR|H)\d*$', b):
        mv[0] = ('safe', 4, 'default'); return 'HR'
    if re.match(r'DGR\d*$', b):
        mv[0] = ('safe', 2, 'default'); return 'DGR'
    if re.match(r'(SB|CS|PO|POCS|WP|PB|BK|DI|OA|NP|OBS)', b) or re.match(r'FLE\d*$', b):
        running(b, mv)
        return 'FLE' if b.startswith('FLE') else 'RUN'
    m = re.match(r'([SDT])\d*$', b)
    if m:
        mv[0] = ('safe', {'S': 1, 'D': 2, 'T': 3}[m.group(1)], 'default'); return m.group(1)
    if re.match(r'E\d$', b):
        mv[0] = ('safe', 1, 'default'); return 'E'
    if re.match(r'FC\d*$', b):
        mv[0] = ('safe', 1, 'default'); return 'FC'
    if re.match(r'C$', b):
        mv[0] = ('safe', 1, 'default'); return 'C'
    if re.match(r'\d', b):
        if not re.fullmatch(r'([0-9E]+(\([B123]\))?)+', b):
            raise ParseError('field:' + b)
        toks = re.findall(r'([0-9E]+)(?:\(([B123])\))?', b)
        bat_out = None
        for seq, grp in toks:
            if grp:
                fr = BASE_OF[grp]
                if 'E' in seq:
                    continue
                if fr == 0:
                    mv[0] = ('out', 1, 'default'); bat_out = True
                else:
                    mv[fr] = ('out', fr + 1, 'default')
        last_seq, last_grp = toks[-1]
        if not last_grp:                      # trailing segment without group: play on the batter
            if 'E' in last_seq:
                mv[0] = ('safe', 1, 'default')
            else:
                mv[0] = ('out', 1, 'default')
        elif 0 not in mv:                     # ends with a runner group, batter not retired -> reaches 1st
            mv[0] = ('safe', 1, 'default')
        return 'FIELD'
    raise ParseError('basic:' + b)


def parse_event(ev):
    """Return (kind, mods, mv) where mv[runner] = (result 'safe'/'out', target base 1-4, how)."""
    e = re.sub(r'[#!?]', '', ev)
    main, _, adv = e.partition('.')
    parts = split_top(main, '/')
    b = parts[0]
    mods = parts[1:]
    mv = {}
    kind = basic(b, mv)
    if adv:
        for a in adv.split(';'):
            a = a.strip()
            if not a:
                continue
            m = re.match(r'([B123])([-X])([123H])(.*)$', a)
            if not m:
                raise ParseError('adv:' + a)
            fr = BASE_OF[m.group(1)]; to = BASE_OF[m.group(3)]
            if m.group(2) == '-':
                mv[fr] = ('safe', to, 'explicit')
            else:
                mv[fr] = ('out' if group_is_out(PAR.findall(m.group(4))) else 'safe', to, 'explicit')
    return kind, mods, mv


AIR = re.compile(r'^(F|L|P|IF|FL|SF|BP|PF|BL|FO)?$')


def is_air(mods):
    for m in mods:
        mm = re.match(r'([A-Z]+)', m)
        if not mm:
            continue
        t = mm.group(1)
        if t in ('F', 'L', 'P', 'IF', 'FL', 'SF', 'BP', 'BL', 'LDP', 'LTP', 'FDP', 'PDP'):
            return True
    return False


def is_ground(mods):
    for m in mods:
        mm = re.match(r'([A-Z]+)', m)
        if mm and mm.group(1) in ('G', 'BG', 'GDP', 'GTP', 'BGDP', 'SH', 'BP0'):
            return True
    return False


def apply(bases, mv, kind):
    """bases: {base: slot}. Returns (outs, runs, newbases, runners, warn) ; runners: list of dicts."""
    warn = []
    runners = []
    outs = runs = 0
    if kind == 'HR':
        for fr in bases:
            if fr not in mv:
                mv[fr] = ('safe', 4, 'hr_default')
    for fr in mv:
        if fr != 0 and fr not in bases:
            warn.append('adv_from_empty')
    pos = {}       # runner key -> current base ; keys: ('B',) for batter, base number for runners
    moved = {}
    for fr, slot in bases.items():
        if fr in mv:
            res, to, how = mv[fr]
            moved[fr] = (res, to, how)
        else:
            pos[fr] = fr
    if 0 in mv:
        moved[0] = mv[0]
    for fr, (res, to, how) in moved.items():
        if res == 'safe' and to < 4:
            pos[fr] = to
    implicit = []
    for _ in range(10):
        occ = {}
        for k, v in pos.items():
            occ.setdefault(v, []).append(k)
        coll = [b for b in (1, 2, 3) if len(occ.get(b, [])) > 1]
        if not coll:
            break
        b = coll[0]
        # push the runner who was standing there (not written) forward
        cand = [k for k in occ[b] if k not in moved]
        if not cand:
            warn.append('dest_collision'); break
        k = cand[0]
        implicit.append(k)
        moved[k] = ('safe', b + 1, 'implicit')
        if b == 3:
            del pos[k]
        else:
            pos[k] = b + 1
    for fr in sorted(set(list(bases) + ([0] if 0 in mv else []))):
        slot = bases.get(fr)
        if fr in moved:
            res, to, how = moved[fr]
        else:
            res, to, how = 'safe', fr, 'stay'
        if res == 'out':
            outs += 1
        elif to == 4:
            runs += 1
        runners.append(dict(fr=fr, slot=slot, res=res, to=to, how=how))
    newbases = {}
    for r in runners:
        if r['res'] == 'safe' and 1 <= r['to'] <= 3:
            newbases[r['to']] = r['slot'] if r['fr'] else 'BAT'
    return outs, runs, newbases, runners, warn


def season_files(year):
    return sorted(glob.glob(os.path.join(EVDIR, str(year), '%d*.EV?' % year)))


def read_games(year):
    """Yield raw games: dict(gid, lines=[split records])."""
    for f in season_files(year):
        cur = None
        for line in open(f, encoding='latin-1'):
            line = line.rstrip('\r\n')
            if line.startswith('id,'):
                if cur:
                    yield cur
                cur = dict(gid=line[3:].strip(), recs=[])
            elif cur is not None:
                cur['recs'].append(line)
        if cur:
            yield cur


def run_game(raw):
    """Process one game. Returns dict with info, plays (state table), halves runs, warnings.
    Each play dict: idx, inn, half, ev, kind, mods, outs0, bases0 (dict base->slot), outs1, bases1, runs,
    score0 (vis, home), runners, warn, batter_slot, coms (list of comment strings following the play)."""
    g = dict(gid=raw['gid'], info={}, plays=[], warn=[], halfruns={}, halves=[])
    lineup = {}           # id -> (team, batpos)
    team_of = {}          # id -> team (0 vis, 1 home)
    bases = {}; outs = 0; half = None; score = [0, 0]; pend_radj = []; nev_half = 0
    last = None
    for line in raw['recs']:
        if line.startswith('com,'):
            if last is not None:
                last['coms'].append(line[4:].strip().strip('"'))
            continue
        p = line.split(',')
        t = p[0]
        if t == 'info':
            g['info'][p[1]] = ','.join(p[2:]).strip('"')
        elif t in ('start', 'sub'):
            pid = p[1]; team = int(p[-3]); bp = int(p[-2])
            team_of.setdefault(pid, team)
            if bp > 0:
                lineup[pid] = (team, bp)
        elif t == 'radj':
            slot = lineup.get(p[1], ('radj', p[1]))
            b = int(p[2])
            if half is not None and outs < 3 and nev_half > 0:
                pend_radj.append((b, slot))
            elif half is not None and outs >= 3:
                pend_radj.append((b, slot))
            else:
                bases[b] = slot
        elif t == 'play':
            h = (int(p[1]), int(p[2]))
            ev = ','.join(p[6:])
            if ev == 'NP':
                # An NP record never opens a new half-inning; the half
                # switches at the first non-NP play (an NP-only half at the end of a game is not a half-inning).
                pl = dict(idx=len(g['plays']), inn=h[0], half=h[1], ev=ev, pitches=p[5], count=p[4],
                          batter=p[3], coms=[], np=True)
                g['plays'].append(pl)
                last = pl
                continue
            if h != half:
                if half is not None:
                    g['halves'].append((half, outs))
                    if outs < 3:
                        g['warn'].append(('half_short_outs', half))
                    elif outs > 3:
                        g['warn'].append(('half_over_outs', half))
                half = h; outs = 0; bases = {}; nev_half = 0
                for b, slot in pend_radj:
                    bases[b] = slot
                pend_radj = []
                g['halfruns'].setdefault(h, 0)
            pl = dict(idx=len(g['plays']), inn=h[0], half=h[1], ev=ev, pitches=p[5], count=p[4],
                      batter=p[3], coms=[])
            g['plays'].append(pl)
            last = pl
            pl['np'] = False
            nev_half += 1
            bslot = lineup.get(p[3])
            pl['batter_slot'] = bslot
            w = []
            if bslot is not None and bslot in bases.values():
                w.append('batter_on_base')
            if len(set(bases.values())) != len(bases):
                w.append('dup_runner')
            try:
                kind, mods, mv = parse_event(ev)
            except ParseError as ex:
                pl.update(kind='UNPARSED', mods=[], outs0=outs, bases0=dict(bases), outs1=outs, bases1=dict(bases),
                          runs=0, score0=tuple(score), runners=[], warn=['unparsed'])
                g['warn'].append(('unparsed', h))
                continue
            o, r, nb, runners, w2 = apply(dict(bases), mv, kind)
            for rr in runners:
                if rr['fr'] == 0:
                    rr['slot'] = bslot
            nb = {k: (bslot if v == 'BAT' else v) for k, v in nb.items()}
            w += w2
            pl.update(kind=kind, mods=mods, outs0=outs, bases0=dict(bases), runs=r, score0=tuple(score),
                      runners=runners, warn=w)
            outs += o
            score[h[1]] += r
            g['halfruns'][h] = g['halfruns'].get(h, 0) + r
            bases = nb if outs < 3 else {}
            pl.update(outs1=outs, bases1=dict(bases))
            for x in w:
                g['warn'].append((x, h))
    if half is not None:
        g['halves'].append((half, outs))
    g['score'] = tuple(score)
    g['last_half'] = half
    g['last_outs'] = outs
    # game-level structural checks
    vis, home = score
    # htbf encoding: with info,htbf,true the listed home team bats first, so the game-end checks use the
    # team batting second as 'home' and the canonical half (1 - raw half).
    flip = g['info'].get('htbf', 'false').strip().lower() == 'true'
    g['htbf'] = flip
    second, first = (vis, home) if flip else (home, vis)
    if half is not None:
        ch = 1 - half[1] if flip else half[1]
        if ch == 1 and outs < 3 and not second > first:
            g['warn'].append(('last_half_short', half))
        if ch == 0 and outs < 3:
            g['warn'].append(('last_half_short', half))
        if ch == 0 and not second > first:
            g['warn'].append(('ended_after_top_home_not_ahead', half))
        if outs > 3:
            g['warn'].append(('half_over_outs', half))
    if vis == home:
        g['warn'].append(('tied_final', None))
    wp = g['info'].get('wp', '')
    if wp and wp in team_of and vis != home:
        if team_of[wp] != (1 if home > vis else 0):
            g['warn'].append(('winner_mismatch', None))
    elif vis != home:
        g['wp_unknown'] = True
    return g
