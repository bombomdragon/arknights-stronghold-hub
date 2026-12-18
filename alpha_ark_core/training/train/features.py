# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Encode placement-data JSONL into compact arrays for the scorer.

Per state: global features and up to T piece slots (board pieces + tokens + bench) with static features.
Per candidate layout: for every piece slot, its tile / facing / on-board flag and geometry features computed from the
wave's routes (path tiles covered by the attack range, standing on the path, how close to the exit the covered tiles
are, whether a flyer route is covered), plus the index of the piece in front / behind (positional traits).
Targets per candidate: mean over seeds — normal: LP lost, battle layers, temp layers, kills; boss: share, kill.
`pos` (positional prep layers, deterministic) is carried as an input-free term added to the objective.

Data version (2026-12-02): ECON_VERSION (econ/version.py, default act3autochess@V3_1) picks the game data the states are
read against (ECON_DATA_DIR overrides the directory). The index spaces (bases, bonds, garrison effect keys, enemies, stages)
are the V3_1 ones frozen in scorer_index_v3_1.json (SCORER_INDEX: another file), so a scorer trained on V3_1 reads a V3_1_1
state with the same meaning: a base by its charId (a renumbered chessId lands on its V3_1 index; a new operator gets an
index past the V3_1 ones, which serve_scorer.py fills with the mean embedding), keys by key (unknown ones are left out),
enemies by key plus ENEMY_ALIAS (a new enemy that took an old one's place in the same waves). V3_1 features are unchanged.

usage: uv run features.py <data dir> <out.npz> [max_states]
"""
import glob, json, sys, math, os
import numpy as np

import importlib.util as _ilu
HERE = os.path.dirname(os.path.abspath(__file__))
_vs = _ilu.spec_from_file_location('econ_version', os.path.join(HERE, '..', 'econ', 'version.py')); version = _ilu.module_from_spec(_vs); _vs.loader.exec_module(version)
REPO = version.REPO
V = version.data_dir()                                   # V3_1: <SP_REPO>/data/versions/act3autochess-v3_1 as before
T = 24                      # piece slots per state
G = 19 * 21                 # tiles
DIRS = {'UP': 0, 'RIGHT': 1, 'DOWN': 2, 'LEFT': 3}
DVEC = {'UP': (1, 0), 'RIGHT': (0, 1), 'DOWN': (-1, 0), 'LEFT': (0, -1)}

chess = json.load(open(f'{V}/chess.json')); chess = chess if isinstance(chess, dict) else {c['chessId']: c for c in chess}
bonds = json.load(open(f'{V}/bonds.json')); bonds = bonds if isinstance(bonds, list) else list(bonds.values())
gar = json.load(open(f'{V}/garrisons.json')); gar = gar if isinstance(gar, list) else list(gar.values())
GAR = {g['garrisonId']: g for g in gar}
stages = json.load(open(f'{V}/stages.json'))
enemies = json.load(open(f'{V}/enemies.json')); enemies = enemies if isinstance(enemies, dict) else {e.get('enemyId') or e.get('id'): e for e in enemies}
bosses_list = sorted({'boss_%d' % i for i in range(1, 20)})
# index spaces: frozen from the V3_1 data (the scorer checkpoints' meaning), translated for another version
IDX = json.load(open(os.environ.get('SCORER_INDEX') or os.path.join(HERE, 'scorer_index_v3_1.json'), encoding='utf-8'))
BOND = IDX['BOND']; BI = {b: i for i, b in enumerate(BOND)}
GKEYS = IDX['GKEYS']; GKI = {k: i for i, k in enumerate(GKEYS)}
def _basekey(b):
    r = chess.get(b) or {}
    return f'id:{b}' if r.get('isDiy') or not r.get('charId') else r['charId']
BASES = list(IDX['BASES']); _BK = {k: i + 1 for i, k in enumerate(IDX['BASEKEY'])}; BASEI = {}   # 0 = pad / token
for _b in sorted({(c.get('baseId') or cid) for cid, c in chess.items()}):
    if _basekey(_b) in _BK: BASEI[_b] = _BK[_basekey(_b)]
    else: BASES.append(_b); BASEI[_b] = len(BASES)                                   # an operator the index never saw
STAGES = IDX['STAGES']; STI = {s: i for i, s in enumerate(STAGES)}
EKEYS = IDX['EKEYS']; EKI = {e: i for i, e in enumerate(EKEYS)}
# a new enemy in an old one's place (same waves, same slot); SCORER_ENEMY_ALIAS=0 leaves new enemies out instead
ENEMY_ALIAS = {'act3autochess@V3_1_1': {'enemy_1111_ucommd_2': 'enemy_10196_ubba_2'}}.get(version.VERSION, {}) if os.environ.get('SCORER_ENEMY_ALIAS', '1') == '1' else {}
for _e, _o in ENEMY_ALIAS.items():
    if _e not in EKI and _o in EKI: EKI[_e] = EKI[_o]
PROF = IDX['PROF']; PRI = {p: i for i, p in enumerate(PROF)}
POS = {'MELEE': 0, 'RANGED': 1, 'ALL': 2}

def rot(dr, dc, d):
    if d == 'UP': return dc, -dr
    if d == 'LEFT': return -dr, -dc
    if d == 'DOWN': return -dc, dr
    return dr, dc

def route_tiles(stage, r):
    """Tile list of one wave route: the stage's ground path for start->end, else a straight line (flyers)."""
    s, e = r.get('s'), r.get('e')
    if not s or not e: return [], False
    gp = stages[stage].get('groundPaths') or {}
    key = f'{s[0]},{s[1]}->{e[0]},{e[1]}'
    if r.get('m') != 'FLY' and key in gp: return [tuple(t) for t in gp[key]], True
    n = max(abs(e[0] - s[0]), abs(e[1] - s[1])) or 1
    return [(round(s[0] + (e[0] - s[0]) * k / n), round(s[1] + (e[1] - s[1]) * k / n)) for k in range(n + 1)], False

def encode_state(s):
    stage = s['stage']
    pieces = s['pieces'][:T]
    uid2slot = {p['uid']: i for i, p in enumerate(pieces)}
    # static piece features
    sid = np.zeros(T, np.int32); sf = np.zeros((T, 8 + len(BOND) + len(GKEYS)), np.float32); smask = np.zeros(T, np.float32)
    rgrid = []
    for i, p in enumerate(pieces):
        smask[i] = 1
        c = chess.get(p['id']) or {}
        if p.get('rec'): c = {**c, **p['rec']}             # a 自选 piece: the operator's bonds / position / range (teacher2 stateOf)
        if p.get('kind') and p.get('kind') != 'chess':
            sf[i, 0] = 1; rgrid.append([[0, 0]]); continue
        sid[i] = BASEI.get(c.get('baseId') or p['id'], 0)
        sf[i, 1] = p.get('e', 0); sf[i, 2] = (p.get('t') or c.get('tier') or 0) / 6; sf[i, 3] = len(p.get('it') or []) / 3
        sf[i, 4 + POS.get((c.get('position') or 'ALL').upper(), 2)] = 1
        sf[i, 7] = 1.0 if c.get('canHitFly') else 0.0
        for b in c.get('bonds') or []:
            if b in BI: sf[i, 8 + BI[b]] = 1
        for g in c.get('garrisonIds') or []:
            gg = GAR.get(g)
            j = GKI.get(f"{gg['eventType']}:{gg['effectKey']}") if gg else None   # a key the index does not have: left out
            if j is not None: sf[i, 8 + len(BOND) + j] = 1
        rgrid.append(c.get('rangeGrid') or [[0, 0]])
    # global
    gl = np.zeros(8 + 3 * len(BOND), np.float32)
    gl[0] = s['round'] / 15; gl[1] = 1.0 if s['boss'] else 0.0; gl[2] = s['lp'] / 30; gl[3] = s['lvl'] / 6; gl[4] = s['cap'] / 10
    gl[5] = (s.get('actLayers') or 0) / 350; gl[6] = 1.0 if s.get('hidden') else 0.0
    for b, v in (s.get('bonds') or {}).items():
        if b in BI: j = 8 + 3 * BI[b]; gl[j] = v[0] / 6; gl[j + 1] = v[1] / 3; gl[j + 2] = v[2] / 200
    ecnt = np.zeros(len(EKEYS), np.float32)
    for k, n in (s['wave'].get('enemies') or {}).items():
        if k in EKI: ecnt[EKI[k]] += n                     # += : an aliased enemy shares its old index (V3_1: one key per index)
    # route geometry: tile -> (weight, best progress in [0,1] toward the exit), ground and fly separately
    ground, fly = {}, {}
    for r in s['wave'].get('routes') or []:
        if not r: continue
        tiles, _ = route_tiles(stage, r)
        L = max(1, len(tiles) - 1)
        tgt = fly if r.get('m') == 'FLY' else ground
        for k, t in enumerate(tiles):
            w, pr = tgt.get(t, (0, 0.0)); tgt[t] = (w + 1, max(pr, k / L))
    return dict(stage=STI.get(stage, 0), boss_id=bosses_list.index(s['bossId']) if s['bossId'] in bosses_list else 0, sid=sid, sf=sf, smask=smask,
                gl=gl, ecnt=ecnt, uid2slot=uid2slot, rgrid=rgrid, ground=ground, fly=fly, pieces=pieces)

GEO = 7
# SCORER_LEADER_OBJ=linear (2026-12-14, leader-prep labels): a leader record with lt / ts (stronghold-rs ECON_GEN_LABEL_LEADER) gets
# y[1] = kill × max(0, 1 − (sec / ts) / lt); train_scorer_v4 then weighs it by SCORER_LEADER_W (0.5 for this objective)
LEADER_LINEAR = os.environ.get('SCORER_LEADER_OBJ', '') == 'linear'
def encode_cand(st, plan):
    """Per slot: tile index (−1 bench), dir, front / behind slot (−1), geometry features."""
    tile = np.full(T, -1, np.int16); dirs = np.zeros(T, np.int8); front = np.full(T, -1, np.int8); behind = np.full(T, -1, np.int8)
    geo = np.zeros((T, GEO), np.float16)
    at = {}
    for u, k, d in plan:
        i = st['uid2slot'].get(u)
        if i is None: continue
        r, c = map(int, k.split(','))
        tile[i] = r * 21 + c if 0 <= r < 19 and 0 <= c < 21 else -1; dirs[i] = DIRS.get(d, 1); at[(r, c)] = i
    for (r, c), i in at.items():
        d = list(DIRS)[dirs[i]]
        fr, fc = DVEC[d]
        front[i] = at.get((r + fr, c + fc), -1); behind[i] = at.get((r - fr, c - fc), -1)
        cov_g = cov_f = 0; prog = 0.0; wsum = 0
        for dr, dc in st['rgrid'][i]:
            a, b = rot(dr, dc, d); t = (r + a, c + b)
            if t in st['ground']: w, pr = st['ground'][t]; cov_g += 1; wsum += w; prog = max(prog, pr)
            if t in st['fly']: cov_f += 1
        g0 = st['ground'].get((r, c))
        geo[i] = [cov_g / 8, wsum / 16, prog, cov_f / 8, 1.0 if g0 else 0.0, g0[1] if g0 else 0.0, len(st['rgrid'][i]) / 20]
    return tile, dirs, front, behind, geo

def main():
    files = sorted(f for d in sys.argv[1].split(',') for f in glob.glob(f'{d}/*.jsonl') + glob.glob(f'{d}/*/pdata.jsonl'))   # dirs, comma-separated
    out = sys.argv[2]; cap = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
    S_sid, S_sf, S_mask, S_gl, S_ecnt, S_meta = [], [], [], [], [], []
    C_state, C_tile, C_dir, C_front, C_behind, C_geo, C_y, C_pos = [], [], [], [], [], [], [], []
    routes_found = routes_total = 0
    n = 0
    for f in files:
        for line in open(f):
            try: s = json.loads(line)
            except json.JSONDecodeError: continue   # a preempted shard's last line
            if 'err' in s or not s.get('cands'): continue
            st = encode_state(s)
            for r in s['wave'].get('routes') or []:
                if r: routes_total += 1; routes_found += route_tiles(s['stage'], r)[1] or r.get('m') == 'FLY'
            si = len(S_sid)
            S_sid.append(st['sid']); S_sf.append(st['sf']); S_mask.append(st['smask']); S_gl.append(st['gl']); S_ecnt.append(st['ecnt'])
            S_meta.append((s['match']['seed'], s['round'], int(s['boss']), st['stage'], st['boss_id']))
            for c in s['cands']:
                tl, dr, fr, bh, geo = encode_cand(st, c['plan'])
                res = np.array(c['res'], np.float32).mean(0)
                y = np.zeros(5, np.float32)
                if s['boss']:   # share, kill × speed (the teacher's objective: share + 0.2 × kill × (1 − t/900)), layers, raw kill
                    R = np.array(c['res'], np.float32)
                    if LEADER_LINEAR and 'lt' in s:   # ECON_GEN_LABEL_LEADER records: kill × max(0, 1 − (sec / ts) / lt) (rl_gen's linear objective)
                        spd = R[:, 1] * np.maximum(0, 1 - (R[:, 2] / float(s.get('ts', 2))) / float(s['lt']))
                    else: spd = R[:, 1] * np.maximum(0, 1 - R[:, 2] / 900)
                    y[0], y[1], y[2], y[3] = res[0], float(spd.mean()), res[3] / 50, res[1]
                else: y[0], y[1], y[2], y[3] = res[0], res[2], res[4], res[3]  # LP lost, battle layers, temp layers, kills
                C_state.append(si); C_tile.append(tl); C_dir.append(dr); C_front.append(fr); C_behind.append(bh); C_geo.append(geo); C_y.append(y); C_pos.append(c.get('pos', 0))
            n += 1
            if n % 2000 == 0: print(f'{n} states, {len(C_state)} candidates', flush=True)
            if n >= cap: break
        if n >= cap: break
    np.savez_compressed(out, s_sid=np.array(S_sid), s_sf=np.array(S_sf), s_mask=np.array(S_mask), s_gl=np.array(S_gl), s_ecnt=np.array(S_ecnt), s_meta=np.array(S_meta),
                        c_state=np.array(C_state, np.int32), c_tile=np.array(C_tile), c_dir=np.array(C_dir), c_front=np.array(C_front), c_behind=np.array(C_behind),
                        c_geo=np.array(C_geo), c_y=np.array(C_y), c_pos=np.array(C_pos, np.float32))
    print(f'done: {n} states, {len(C_state)} candidates → {out}; ground routes resolved {routes_found}/{routes_total}')

if __name__ == '__main__':
    main()
