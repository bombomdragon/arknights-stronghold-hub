"""Shared helpers of the placement generator (train/gen): legality, route maps, the teacher's positional prep layers
(a port of exp/teacher2.mjs prepPositional), objectives and layout signatures. Reads train/features.py (read-only) for
the game data and the state encoding the scorer uses.
"""
import os, sys, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import features as Fe   # noqa: E402  (train/features.py: chess / bonds / garrisons / stages, encode_state, encode_cand)

G = 19 * 21
NR, NC = 19, 21
T = Fe.T                 # 24 piece slots, as the scorer
DIRS = ['UP', 'RIGHT', 'DOWN', 'LEFT']   # index order of features.DIRS
DI = {d: i for i, d in enumerate(DIRS)}
assert all(Fe.DIRS[d] == i for d, i in DI.items())
DVEC = Fe.DVEC
LAM = 0.5                # layer weight of the normal-round objective (teacher and scorer)
KMAX = max(len(c.get('rangeGrid') or [[0, 0]]) for c in Fe.chess.values())   # range offsets per piece (19)
PLACE_ON_RANGED = '可以放置于远程位'

# slot kinds
K_PAD, K_BENCH, K_FIELD, K_TOKEN = 0, 1, 2, 3
# placement classes (server/match/board.js canPlace): 0 melee tiles only, 1 any deploy tile, 2 ranged tiles only
C_MELEE, C_ANY, C_HIGH = 0, 1, 2
# deploy tile classes
T_NONE, T_MELEE, T_RANGED = 0, 1, 2


def tile_index(k):
    r, c = map(int, k.split(','))
    return r * NC + c


def tile_key(i):
    return f'{i // NC},{i % NC}'


def place_class(chess_id):
    """positionClass of a chess record: MELEE -> melee (widened to any when its trait reads 可以放置于远程位), else any."""
    c = Fe.chess.get(chess_id) or {}
    p = (c.get('position') or 'ALL').upper()
    if p != 'MELEE': return C_ANY
    t = c.get('traitBase') or c.get('trait') or {}
    if c.get('placeOnRanged') is True or PLACE_ON_RANGED in str(t.get('desc') if isinstance(t, dict) else ''): return C_ANY
    return C_MELEE


def legal_tile(pcls, tcls):
    if tcls == T_NONE: return False
    if pcls == C_MELEE: return tcls == T_MELEE
    if pcls == C_HIGH: return tcls == T_RANGED
    return True


def range_offsets(chess_id):
    """facing-RIGHT range grid of a chess id (features.py falls back to [[0, 0]])"""
    c = Fe.chess.get(chess_id) or {}
    return c.get('rangeGrid') or [[0, 0]]


def route_map(stage, routes):
    """(G, 3) float32: ground routes through the tile, best progress toward the exit on a ground route, flyer routes through
    the tile (features.encode_state's ground / fly maps as a grid)."""
    m = np.zeros((G, 3), np.float32)
    for r in routes or []:
        if not r: continue
        tiles, _ = Fe.route_tiles(stage, r)
        L = max(1, len(tiles) - 1)
        seen = {}
        for k, t in enumerate(tiles):   # features: (w + 1, max progress) per visit of a tile
            if not (0 <= t[0] < NR and 0 <= t[1] < NC): continue
            i = t[0] * NC + t[1]
            if r.get('m') == 'FLY': m[i, 2] += 1
            else: m[i, 0] += 1; m[i, 1] = max(m[i, 1], k / L)
    return m


# ---- positional prep layers (exp/teacher2.mjs prepPositional), deterministic per layout ----
GAR = Fe.GAR


def _active(state):
    return {b for b, v in (state.get('bonds') or {}).items() if v and v[1] > 0}


def prep_positional(state, plan, active=None):
    """plan [[uid, 'r,c', dir], ...] (tokens may be included: only chess counts)."""
    active = _active(state) if active is None else active
    by = {p['uid']: p for p in state['pieces']}
    at = {}
    for u, k, d in plan:
        p = by.get(u)
        if p is None or p.get('kind'): continue
        r, c = map(int, k.split(','))
        at[(r, c)] = (p, r, c, d or 'RIGHT')
    chess = Fe.chess
    # a 自选 piece (ECON_DIY; teacher2 stateOf `rec`): the operator's bonds (its slot record has none), as the game's own record
    bonds_of = lambda p: [b for b in ((p.get('rec') or chess.get(p['id']) or {}).get('bonds') or []) if b in active]
    gars = lambda p: [GAR[g] for g in ((chess.get(p['id']) or {}).get('garrisonIds') or []) if g in GAR]

    def front(x, k):
        fr, fc = DVEC.get(x[3], (0, 1))
        return at.get((x[1] + fr * k, x[2] + fc * k))

    def add_bond(g):
        lst = [b for b in str((g.get('bbStr') or {}).get('bond') or '').split(',') if b]
        return sum(1 for b in lst if b in active) * (float((g.get('bb') or {}).get('count') or 0))

    def position(x, g, amount):
        n = len(bonds_of(x[0])) * amount
        o = front(x, -1 if (g.get('bbStr') or {}).get('dir') == 'behind' else 1)
        if o and o[0]['uid'] != x[0]['uid']: n += len(bonds_of(o[0])) * amount
        return n

    total = 0.0
    for x in at.values():
        for g in gars(x[0]):
            k = g['effectKey']; bb = g.get('bb') or {}
            if k == 'SERVER_ADD_BOND_POSITION': total += position(x, g, float(bb.get('count') or 0))
            elif k == 'SERVER_ADD_BOND_POSITION_COUNT_SELL_PRICE':
                total += position(x, g, float((chess.get(x[0]['id']) or {}).get('sellPrice') or 1) * float(bb.get('multi') or 1))
            elif k in ('SERVER_FRONT_SAME_EFFECT_PREP_FIN', 'SERVER_FRONT_SAME_EFFECT_PREP_START'):
                ev = 'SERVER_PREP_FIN' if k.endswith('FIN') else 'SERVER_PREP_START'
                o = front(x, 1)
                if not o: continue
                for h in gars(o[0]):
                    if h['eventType'] == ev:
                        if h['effectKey'] == 'SERVER_ADD_BOND': total += add_bond(h)
                        elif h['effectKey'] == 'SERVER_ADD_BOND_POSITION': total += position(x, h, float((h.get('bb') or {}).get('count') or 0))
            elif k == 'SERVER_TRIGGER_ANOTHER':
                o = front(x, 1)
                if not o: continue
                for h in gars(o[0]):
                    if h['eventType'] == 'SERVER_GAIN' and h['effectKey'] == 'SERVER_ADD_BOND': total += add_bond(h)
    return total


# ---- objectives (as features.py / train_scorer_v4.py) ----
def cand_objective(boss, res, pos):
    """mean over seeds of the teacher objective of one evaluated candidate"""
    R = np.asarray(res, np.float64)
    if boss:   # share + 0.2 × kill × (1 − t/900)
        return float((R[:, 0] + 0.2 * R[:, 1] * np.maximum(0, 1 - R[:, 2] / 900)).mean())
    return float((-R[:, 0] + LAM * (R[:, 2] + R[:, 4] + pos)).mean())


def leader_clock(round_, boss_rules):
    """(countdown in in-game seconds, game seconds per in-game second) of a leader round, from simdata game.bossRules as the
    evaluator's LP clock (stronghold-rs teach.rs eval_boss) and the game's HUD (Stronghold-Protocol bossRounds.js: deadline =
    levelMaxPlayTime real s on the field clock): levelTime[round] (else overtimeAfterReal), timeScale — 120 s and 2 on 规程"""
    lt = (boss_rules.get('levelTime') or {}).get(str(int(round_)))
    if not (isinstance(lt, (int, float)) and lt == lt and lt != 0): lt = boss_rules['overtimeAfterReal']
    return float(lt), float(boss_rules['timeScale'])


def leader_objective(res, round_, boss_rules, mode='linear', w=0.5, t0=15.0):
    """stage 2's leader objective (2026-12-02: leader kills came right at the time limit; value the time left), mean
    over seeds; t = the evaluator's kill time sec (game s, rounded) / timeScale, in seconds of the in-game clock:
      linear   share + w × kill × max(0, 1 − t / countdown)   (a kill after the 120 s countdown earns only the share)
      inverse  share + w × kill × min(1, t0 / t)              (an alternative shape; kills in t0 s or faster earn w)
    The old teacher objective (the evaluator's own v): share + 0.2 × kill × max(0, 1 − sec / 900), 900 s its battle cap."""
    R = np.asarray(res, np.float64)
    lt, ts = leader_clock(round_, boss_rules)
    t = R[:, 2] / ts
    b = np.maximum(0.0, 1.0 - t / lt) if mode == 'linear' else np.minimum(1.0, t0 / np.maximum(t, 1e-9))
    return float((R[:, 0] + w * R[:, 1] * b).mean())


def plan_sig(plan, chess_only_uids=None):
    """order-free signature of a plan (uid@tile:dir)"""
    return ' '.join(sorted(f'{u}@{k}:{d}' for u, k, d in plan if chess_only_uids is None or u in chess_only_uids))


def piece_key(p):
    return p['id'] + '|' + ','.join(sorted(p.get('it') or []))


def multiset_sig(state, plan):
    """signature that treats identical pieces (same id and items) as interchangeable"""
    by = {p['uid']: p for p in state['pieces']}
    return ' '.join(sorted(f'{piece_key(by[u])}@{k}:{d}' for u, k, d in plan if u in by and not by[u].get('kind')))


def split_of(seed):
    """the scorer's split by match seed (train_scorer_v4.py): 0 test, 1 val, >= 2 train"""
    return int((int(seed) * 2654435761 % 2 ** 32) % 10)
