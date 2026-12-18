"""Stage 2 helpers: the generator on raw states from the Rust layout evaluator (stronghold-rs `sh_env serve`).

- `feats(state)`: one state's generator inputs (as build_data.process, built-in layout included; no teacher target)
- `Batch`: stacks per-state features into a model batch on the device (the keys of data.GenData.batch)
- the evaluator's legality beyond placement class (stronghold-rs player.rs `legal`): a summon that must stay inside
  (ownerRange) or outside (ownerRangeOutside) its owner's range, read from the evaluator's tables (SH_TABLES). The state
  has no token owners, so the owner is inferred (the only fielded piece that can summon that token; with several, the one
  whose built-in placement covers the token; else they stay where they are). Constrained owners are placed first (`prio`)
  with an extra (tile, facing) mask (`xmask`), so their summons stay legal. The 指令 marks (enemy_9038_achest) are not in
  the state: such a plan comes back with err.
- `plan_of` (generated slots -> plan with every board piece), `plan_legal` (the same checks in Python),
  `load_gen` (a checkpoint, id embedding widened for operators the V3_1 index never saw: mean row, as the scorer; a
  checkpoint without the terrain input gets it at zero, model.add_terrain)

Works on any ECON_VERSION: features.py maps ids into the frozen V3_1 index spaces; placement classes and range grids
come from the version's own data (common.place_class agrees with the evaluator's tables on all 312 V3_1_1 chess ids).
"""
import os, json
import numpy as np
import torch

import common as C
from model import Generator, Tables, add_terrain
Fe = C.Fe
T, G, NR, NC = C.T, C.G, C.NR, C.NC
DIRS = C.DIRS                       # UP RIGHT DOWN LEFT (generator / features order)
CHESS_IDS = sorted(Fe.chess)        # range-table rows: 0 = [[0, 0]], 1.. = this version's chess ids
RGI = {c: i + 1 for i, c in enumerate(CHESS_IDS)}
ADJ_TOKEN = 'token_10032_jesca2_jckshd'   # summon_range: adjacent to the owner, any version


def _tables_path():
    p = os.environ.get('SH_TABLES')
    if p: return p
    tag = Fe.version.TAG
    base = os.environ.get('SH_RS', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../engine')))
    return f'{base}/tables.json' if Fe.version.IS_BASE else f'{base}/tables_{tag}.json'


TAB = json.load(open(_tables_path()))
TOK_INSIDE = {k for k, v in TAB['tokens'].items() if v.get('ownerRange')} | {ADJ_TOKEN}
TOK_OUTSIDE = {k for k, v in TAB['tokens'].items() if v.get('ownerRangeOutside')}
CHESS_TOKENS = {c: {t[0] for t in (r.get('tokens') or [])} for c, r in TAB['chess'].items()}
OWNER_GRID = {c: [tuple(int(x) for x in g) for g in (r.get('ownerGrid') or [])] for c, r in TAB['chess'].items()}


# 自选 pieces (ECON_DIY, 2026-12-02): the state names a 自选 operator by its slot id (chess_char_5_diy1_a …), whose data record
# has no position / range; teacher2 stateOf adds `rec` (the operator's bonds / position / canHitFly / rangeGrid from the
# player's own record), which features.py already reads. Here: the placement class comes from rec.position (MELEE → melee
# tiles unless rec.placeOnRanged, else any deploy tile) and the range grid from rec.rangeGrid (extra range-table rows past
# the chess ids, registered on first sight; range_tables(dev) must be rebuilt when EXTRA_RG grows). States without rec
# (the Rust evaluator's, every non-自选 piece) are unchanged.
EXTRA_RG = {}


def range_row(p):
    rec = p.get('rec')
    if rec is not None and rec.get('rangeGrid'):
        key = tuple(tuple(int(x) for x in g) for g in rec['rangeGrid'])
        if key not in EXTRA_RG: EXTRA_RG[key] = len(CHESS_IDS) + 1 + len(EXTRA_RG)
        return EXTRA_RG[key]
    return RGI.get(p['id'], 0)


def piece_class(p):
    """generator placement class of a board / bench operator (common.place_class; a 自选 piece by its rec)"""
    rec = p.get('rec')
    if rec is None: return C.place_class(p['id'])
    return C.C_MELEE if (rec.get('position') or 'ALL').upper() == 'MELEE' and rec.get('placeOnRanged') is not True else C.C_ANY


def piece_place(p):
    """'melee' | 'high' | 'all' as the evaluator's tables (SH_TABLES place); a 自选 piece by its rec"""
    if p.get('kind') == 'token': return TAB['tokens'].get(p['id'], {}).get('place', 'all')
    if p.get('rec') is not None: return 'melee' if piece_class(p) == C.C_MELEE else 'all'
    return TAB['chess'].get(p['id'], {}).get('place', 'all')


def range_tables(dev):
    grids = [None] * (len(CHESS_IDS) + 1 + len(EXTRA_RG))
    for c, i in RGI.items(): grids[i] = C.range_offsets(c)
    for g, i in EXTRA_RG.items(): grids[i] = [list(x) for x in g]
    K = max(len(g) for g in grids[1:])
    rg_off = np.zeros((len(grids), K, 2), np.int8); rg_n = np.zeros(len(grids), np.int8)
    rg_n[0] = 1
    for i, g in enumerate(grids[1:], 1):
        rg_n[i] = len(g)
        for j, (a, b) in enumerate(g): rg_off[i, j] = (a, b)
    return Tables(dict(rg_off=rg_off, rg_n=rg_n, dm_tiles=np.zeros((1, 1), np.int16), dm_cls=np.zeros((1, 1), np.int8),
                       routes=np.zeros((1, G + 1, 3), np.float16)), dev)


def rot(dr, dc, d):   # = stronghold-rs rotate_offset = features.rot
    return Fe.rot(dr, dc, d)


def owner_cells(owner_id, token_id, r, c, d):
    if token_id == ADJ_TOKEN: grid = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    else: grid = OWNER_GRID.get(owner_id, [])
    out = set()
    for dr, dc in grid:
        a, b = rot(dr, dc, d); out.add((r + a, c + b))
    return out


def token_owners(s):
    """[(token piece, owner piece or None, how)] for the board summons with a range rule; how = 'one' | 'start' | 'pin'
    (several possible owners, none decided by the built-in placement: the candidates stay where they are)"""
    out = []
    field = [p for p in s['pieces'] if not p.get('kind') and p.get('at')]
    for t in s['pieces']:
        if t.get('kind') != 'token' or not t.get('at'): continue
        tid = t['id']
        if tid not in TOK_INSIDE and tid not in TOK_OUTSIDE: continue
        cands = [p for p in field if tid in CHESS_TOKENS.get(p['id'], ())]
        if not cands: out.append((t, None, 'none')); continue
        if len(cands) == 1: out.append((t, cands[0], 'one')); continue
        tr, tc = map(int, t['at'].split(','))
        fit = []
        for p in cands:
            pr, pc = map(int, p['at'].split(','))
            cells = owner_cells(p['id'], tid, pr, pc, p.get('d') or 'RIGHT')
            if ((tr, tc) in cells) == (tid in TOK_INSIDE): fit.append(p)
        if len(fit) == 1: out.append((t, fit[0], 'start'))
        else: out.append((t, cands, 'pin'))
    return out


def feats(s):
    """one raw state (pdata state + start) -> numpy inputs of the generator (None + reason when unusable)"""
    st = Fe.encode_state(s)
    pieces = st['pieces']; u2s = st['uid2slot']
    dmap = sorted((C.tile_index(k), C.T_MELEE if v == 'melee' else C.T_RANGED) for k, v in s['deployMap'])
    tpos = {t: j for j, (t, _) in enumerate(dmap)}
    kind = np.zeros(T, np.int64); pcls = np.full(T, C.C_ANY, np.int64); rg = np.zeros(T, np.int64)
    tok = np.full(T, -1, np.int64); tokd = np.zeros(T, np.int64); ys = np.full(T, -1, np.int64); ds = np.zeros(T, np.int64)
    note = []
    for p in s['pieces'][T:]:
        if p.get('at'): return None, 'board piece past slot 24'
    for i, p in enumerate(pieces):
        at = p.get('at')
        if p.get('kind'):
            kind[i] = C.K_TOKEN if at else C.K_PAD
            if at:
                j = tpos.get(C.tile_index(at))
                if j is not None: tok[i] = j; tokd[i] = C.DI.get(p.get('d') or 'RIGHT', 1)
            continue
        if not at: kind[i] = C.K_BENCH; pcls[i] = piece_class(p); rg[i] = range_row(p); continue
        j = tpos.get(C.tile_index(at))
        pcls[i] = piece_class(p); rg[i] = range_row(p)
        if j is None:   # a fielded operator off the deploy map: it stays (treated as a fixed piece)
            kind[i] = C.K_TOKEN; note.append('fielded off map'); continue
        kind[i] = C.K_FIELD
        if not C.legal_tile(pcls[i], dmap[j][1]): pcls[i] = C.C_ANY; note.append('widened')
        ys[i] = j; ds[i] = C.DI.get(p.get('d') or 'RIGHT', 1)
    fsl = [i for i in range(T) if kind[i] == C.K_FIELD]
    if not fsl: return None, 'no operator on the board'
    nt = len(dmap)
    xm = None; prio = np.zeros(len(fsl), bool); pinned = np.zeros(len(fsl), bool)
    tiles = np.array([t for t, _ in dmap], np.int64)
    for t, own, how in token_owners(s):
        if own is None: continue
        if how == 'pin':
            for p in own:
                if u2s.get(p['uid']) in fsl: pinned[fsl.index(u2s[p['uid']])] = True
            note.append('pinned owners'); continue
        i = u2s.get(own['uid'])
        if i is None or i not in fsl: continue
        q = fsl.index(i); prio[q] = True
        if xm is None: xm = np.ones((len(fsl), nt, 4), bool)
        tr, tc = map(int, t['at'].split(','))
        inside = t['id'] in TOK_INSIDE
        for j in range(nt):
            r, c = divmod(int(tiles[j]), NC)
            for d in range(4):
                if ((tr, tc) in owner_cells(own['id'], t['id'], r, c, DIRS[d])) != inside: xm[q, j, d] = False
        if not xm[q, ys[i], ds[i]]: note.append('built-in owner placement fails the token rule')
    return dict(sid=st['sid'].astype(np.int64), sf=st['sf'].astype(np.float32), smask=st['smask'].astype(np.int64), gl=st['gl'].astype(np.float32),
                ecnt=np.log1p(st['ecnt'].astype(np.float32)), stage=int(st['stage']), bossid=int(st['boss_id']), kind=kind, pcls=pcls, rg=rg,
                tok=tok, tokd=tokd, ys=ys, ds=ds, tiles=tiles, tcls=np.array([c for _, c in dmap], np.int64),
                route=C.route_map(s['stage'], s['wave'].get('routes')), fsl=np.array(fsl, np.int64), xm=xm, prio=prio, pinned=pinned,
                boss=bool(s['boss']), note=note), None


class Batch:
    """stack feats -> the batch dict of data.GenData.batch (+ xmask [B,P,NT,4], prio [B,P], pinned [B,P]); rep repeats each state"""
    def __init__(s, F, dev, rep=1):
        B0 = len(F); B = B0 * rep
        NT = max(len(f['tiles']) for f in F); P = max(len(f['fsl']) for f in F)
        s.NT, s.P, s.B, s.rep = NT, P, B, rep
        def st(key, dtype=None):
            a = np.stack([f[key] for f in F]); a = np.repeat(a, rep, 0) if rep > 1 else a
            return torch.as_tensor(a, device=dev) if dtype is None else torch.as_tensor(a, device=dev, dtype=dtype)
        tiles = np.full((B0, NT), -1, np.int64); tcls = np.zeros((B0, NT), np.int64)
        fsl = np.full((B0, P), T, np.int64); xm = np.ones((B0, P, NT, 4), bool); prio = np.zeros((B0, P), bool); pin = np.zeros((B0, P), bool)
        for b, f in enumerate(F):
            n = len(f['tiles']); tiles[b, :n] = f['tiles']; tcls[b, :n] = f['tcls']
            m = len(f['fsl']); fsl[b, :m] = f['fsl']; prio[b, :m] = f['prio']; pin[b, :m] = f['pinned']
            if f['xm'] is not None: xm[b, :m, :n] = f['xm']
        R = lambda a: torch.as_tensor(np.repeat(a, rep, 0) if rep > 1 else a, device=dev)
        kind = st('kind'); pcls = st('pcls'); rg = st('rg')
        route = torch.as_tensor(np.stack([np.concatenate([f['route'], np.zeros((1, 3), np.float32)]) for f in F]), device=dev, dtype=torch.float16)
        route = route.repeat_interleave(rep, 0) if rep > 1 else route
        fslt = R(fsl); fval = fslt < T
        ext = lambda x, fill: torch.cat([x, torch.full((x.shape[0], 1), fill, dtype=x.dtype, device=x.device)], 1)
        tok = st('tok')
        s.bt = dict(sid=st('sid'), sf=st('sf'), smask=st('smask'), gl=st('gl'), ecnt=st('ecnt'), stage=st('stage'), bossid=st('bossid'),
                    kind=kind, pcls=pcls, fsl=fslt, fval=fval, fpcls=torch.gather(ext(pcls, 1), 1, fslt), frg=torch.gather(ext(rg, 0), 1, fslt),
                    tiles=R(tiles), tcls=R(tcls), route=route,
                    tok_t=torch.where(kind == C.K_TOKEN, tok, torch.full_like(tok, -1)),
                    tok_d=torch.where(kind == C.K_TOKEN, st('tokd'), torch.zeros_like(tok)))
        ys = st('ys')
        s.bt['st_t'] = torch.where(kind == C.K_FIELD, ys, torch.full_like(ys, -1)); s.bt['st_d'] = st('ds')
        s.xmask = R(xm); s.prio = R(prio); s.pinned = R(pin)
        s.tiles_np = np.repeat(tiles, rep, 0) if rep > 1 else tiles

    def init_cur(s):
        """slots standing before generation: summons / items / fixed pieces, and pinned owners at their built-in place"""
        bt = s.bt
        cur_t = bt['tok_t'].clone(); cur_d = bt['tok_d'].clone()
        if s.pinned.any():
            fsl = bt['fsl']; ar = torch.arange(s.B, device=fsl.device)[:, None].expand_as(fsl)
            m = s.pinned & bt['fval']
            cur_t[ar[m], fsl[m]] = bt['st_t'][ar[m], fsl[m]]; cur_d[ar[m], fsl[m]] = bt['st_d'][ar[m], fsl[m]]
        return cur_t, cur_d


def plan_of(state, kind, tiles, cur_t, cur_d):
    """generated slots (deploy-tile index / facing per slot; kind = feats()['kind']) -> a full plan: every board piece
    exactly once (operators where the generator put them; summons, items and fixed pieces where they stand). None when
    an operator was left unplaced."""
    plan = []
    for i, p in enumerate(state['pieces']):
        if not p.get('at'): continue
        if i >= T or kind[i] != C.K_FIELD: plan.append([p['uid'], p['at'], p.get('d') or 'RIGHT']); continue
        if cur_t[i] < 0: return None
        plan.append([p['uid'], C.tile_key(int(tiles[cur_t[i]])), DIRS[int(cur_d[i])]])
    return plan


def plan_legal(s, plan):
    """None when the plan passes the checks the evaluator makes (except the 指令 marks), else the reason"""
    by = {p['uid']: p for p in s['pieces'] if p.get('at')}
    dm = {k: v for k, v in s['deployMap']}
    seen, occ, where = set(), set(), {}
    for u, k, d in plan:
        if u not in by: return f'{u} not on the board'
        if u in seen: return f'{u} twice'
        if k in occ: return f'{k} taken twice'
        if d not in C.DI: return f'bad dir {d}'
        seen.add(u); occ.add(k); where[u] = (k, d)
    if seen != set(by): return 'missing pieces'
    for u, (k, d) in where.items():
        p = by[u]
        if p.get('kind') and p.get('kind') != 'token': continue
        pl = piece_place(p)
        if k not in dm: return f'{u} off the deploy map at {k}'
        if pl == 'melee' and dm[k] != 'melee': return f'{u} melee on {k}'
        if pl == 'high' and dm[k] == 'melee': return f'{u} high on {k}'
    for t, own, how in token_owners(s):
        if own is None: continue
        owners = own if how == 'pin' else [own]
        tk = where[t['uid']][0]; tr, tc = map(int, tk.split(','))
        ok_any = False
        for o in owners:
            k, d = where[o['uid']]; r, c = map(int, k.split(','))
            if ((tr, tc) in owner_cells(o['id'], t['id'], r, c, d)) == (t['id'] in TOK_INSIDE): ok_any = True
        if not ok_any: return f'summon {t["uid"]} out of its owner\'s range rule'
    return None


def load_gen(path, dev, terrain=True):
    """terrain (2026-12-15): a checkpoint from before the terrain input gets it at zero (model.add_terrain: the same outputs),
    so every generator trained from here on (gen_critic / rl_gen --init, the placement loop's rounds) learns it; terrain=False
    loads it as it was"""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg']); sd = dict(ck['model'])
    nb = len(Fe.BASES) + 1
    if cfg['NB'] < nb:
        w = sd['idemb.weight']; w2 = w.mean(0, keepdim=True).repeat(nb, 1); w2[:cfg['NB']] = w; sd['idemb.weight'] = w2; cfg['NB'] = nb
    if terrain: add_terrain(cfg, sd)
    m = Generator(**cfg); m.load_state_dict(sd); m.eval()
    return m.to(dev), ck
