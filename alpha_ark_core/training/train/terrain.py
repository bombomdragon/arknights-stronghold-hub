"""Tile type of every board cell (2026-12-15): the placement generator's and scorer's terrain input.

The type is a fixed function of (stage, row, col), derived generically from each stage's `rows` + legend (`tiles`) in the
stage data features.py loads (stages.json of ECON_VERSION / SP_REPO) by the engine's own reading of a legend entry
(stronghold-rs src/grid.rs default_legend / norm_entry: key, height, pass, terrain, special), so no stored dataset (the
generator's build_data arrays, the scorer's feature npz) needs a column: the models look it up from the stage index and the
board index they already have. No coordinates are written here; every cell of both board areas is read from the rows.

Ids 0..8 are the ones of the economy net's map tokens (stronghold-rs map-tok src/econ/tokens.rs build_map_tiles, the same
rule) and 1..6 the engine's terrain codes (sim/content/devices.rs):
  0 none (off the board / bench only, see below), 1 mire, 2 smog, 3 deepsea, 4 infection, 5 speedup, 6 duelGrass,
  7 otherSpecial   a legend `special` / terrain / tile key not known here (none in the data so far)
  8 airflow        a cell in an active blower's airflow (stage `devices`, role blower, its rangeTiles; devices.rs: a piece
                   there gets ATK ±0.3 facing with / against the flow — V3_1_1 m05, every blower blowing DOWN; the id does
                   not carry the direction, the models combine it with the stage, the cell and the facing)
Every other cell gets its tile kind, the properties of a cell that change a fight for a piece standing there (grid.rs:
blocking needs a low tile that ground enemies walk on, groundOnly enemies target pieces on low tiles), plus the cells enemy
movement uses:
  9 road           low ground enemies walk on (tile_road, tile_floor): a piece there can block
  10 lowNoWalk     low ground enemies do not walk on (tile_fence_bound): a ground piece that blocks nothing
  11 high          high ground (tile_wall, tile_acbag / tile_achand, tile_forbidden)
  12 start, 13 end, 14 telin, 15 telout   spawn / exit / portal cells (never deployable, so the generator's deploy-tile
                   tokens and the scorer's piece cells never read these four; they are here so the table is complete)
Precedence: special floor (1-7) > airflow (8) > kind.
The four special floors of V3_1 / V3_1_1 (infection m04, mire m06, duelGrass m09, speedup m12, on both board areas) are low
walkable deploy tiles; smog and deepsea appear in the older versions only. A special floor's id takes precedence over its
kind. Id 0 is the models' padding row (bench / off-board slots, padding tiles): its embedding is always zero.

table() → int64 [len(features.STAGES), G + 1]: row = the frozen stage index features.encode_state gives (STI.get(stage, 0),
the scorer npz's s_meta[:, 3], the generator data's `stage`), column = board index r * 21 + c, column G (off the board /
bench) = 0. export_field() is the same as a sparse list for the model exports (stronghold-rs reads it from the bundle).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as Fe   # noqa: E402

TERRAINS = ['mire', 'smog', 'deepsea', 'infection', 'speedup', 'duelGrass']
NAMES = ['none'] + TERRAINS + ['otherSpecial', 'airflow', 'road', 'lowNoWalk', 'high', 'start', 'end', 'telin', 'telout']
N = len(NAMES)
TI = {n: i for i, n in enumerate(NAMES)}
OTHER = TI['otherSpecial']
MOVE = ('start', 'end', 'telin', 'telout')   # grid.rs specials of the enemy movement cells
NR, NC = 19, 21
G = NR * NC
# grid.rs default_legend: glyph → (height, pass, key, terrain); unknown glyphs: low floor
LEGEND = {'#': ('HIGH', 'FLY', 'tile_forbidden', None), 'X': ('HIGH', 'NONE', 'tile_forbidden', None),
          'r': ('LOW', 'ALL', 'tile_road', None), 'R': ('LOW', 'ALL', 'tile_road', None), 'f': ('LOW', 'ALL', 'tile_floor', None),
          'p': ('LOW', 'ALL', 'tile_floor', None), 'h': ('HIGH', 'FLY', 'tile_wall', None), 'b': ('LOW', 'FLY', 'tile_fence_bound', None),
          'a': ('HIGH', 'FLY', 'tile_achand', None), 'A': ('HIGH', 'FLY', 'tile_achand', None), 'S': ('LOW', 'ALL', 'tile_start', None),
          'E': ('LOW', 'ALL', 'tile_end', None), 'I': ('LOW', 'ALL', 'tile_telin', None), 'O': ('LOW', 'ALL', 'tile_telout', None),
          'm': ('LOW', 'ALL', 'tile_mire', 'mire'), 'g': ('LOW', 'ALL', 'tile_smog', 'smog'), 'd': ('LOW', 'ALL', 'tile_deepsea', 'deepsea'),
          'i': ('LOW', 'ALL', 'tile_infection', 'infection'), 'z': ('LOW', 'ALL', 'tile_speedup', 'speedup'), 'w': ('LOW', 'ALL', 'tile_duel_grassland', 'duelGrass')}
BASE_SPECIAL = {'S': 'start', 'E': 'end', 'I': 'telin', 'O': 'telout'}
KEY_TERRAIN = {'tile_mire': 'mire', 'tile_smog': 'smog', 'tile_deepsea': 'deepsea', 'tile_deepwater': 'deepsea', 'tile_infection': 'infection',
               'tile_speedup': 'speedup', 'tile_duel_grassland': 'duelGrass'}
KEY_SPECIAL = {'tile_start': 'start', 'tile_end': 'end', 'tile_telin': 'telin', 'tile_telout': 'telout'}
# tokens.rs PLAIN_TILES: any other tile key (without a known terrain / special) is otherSpecial
PLAIN = {'tile_forbidden', 'tile_road', 'tile_floor', 'tile_wall', 'tile_fence_bound', 'tile_achand', 'tile_acbag', 'tile_start', 'tile_end', 'tile_telin', 'tile_telout'}
UNKNOWN = set()   # terrains / specials seen in the data without an id of their own (→ otherSpecial)


def _nn(e, k):
    v = e.get(k)
    return None if v is None else v


def norm_pass(v):
    """grid.rs norm_pass"""
    if v is True: return 'ALL'
    if v is False: return 'NONE'
    s = v.upper() if isinstance(v, str) else ('' if v is None else str(v).upper())
    if s in ('ALL', 'GROUND', 'WALK'): return 'ALL'
    if 'FLY' in s: return 'FLY'
    if s in ('NONE', ''): return 'NONE'
    return 'ALL'


def cell(glyph, e):
    """grid.rs norm_entry of one legend glyph → (height_low, pass, terrain, special, key)"""
    bh, bp, bk, bt = LEGEND.get(glyph, ('LOW', 'ALL', 'tile_floor', None))
    bs = BASE_SPECIAL.get(glyph)
    if not isinstance(e, dict): return bh == 'LOW', bp, bt, bs, bk
    key = next((e[k] for k in ('tileKey', 'key', 'tile') if _nn(e, k) is not None), None)
    key = key if isinstance(key, str) else bk
    hr = _nn(e, 'height') if _nn(e, 'height') is not None else _nn(e, 'heightType')
    low = bh == 'LOW' if hr is None else 'HIGH' not in (hr.upper() if isinstance(hr, str) else str(hr).upper())
    if _nn(e, 'pass') is not None: ps = norm_pass(e['pass'])
    elif _nn(e, 'passable') is not None or _nn(e, 'passableMask') is not None:
        ps = norm_pass(e['passable'] if _nn(e, 'passable') is not None else e['passableMask'])
    elif _nn(e, 'groundPassable') is not None:
        gp = e['groundPassable']
        ps = 'ALL' if (gp not in (False, 0, '', None) and gp == gp) else ('NONE' if e.get('flyPassable') is False else 'FLY')
    else: ps = bp
    t = e.get('terrain')
    terrain = (t if isinstance(t, str) else None) or KEY_TERRAIN.get(key) or bt
    sp = e.get('special')
    special = (sp if isinstance(sp, str) else None) or KEY_SPECIAL.get(key) or bs
    return low, ps, terrain, special, key


def special_id(terrain, special, key):
    """tokens.rs build_map_tiles' kind: the terrain's id, else the special's if it names a terrain, else otherSpecial for an
    unknown special (not start / end / telin / telout), an unknown terrain or a tile key outside PLAIN; else 0"""
    if terrain in TERRAINS: return TI[terrain]
    if special in TERRAINS: return TI[special]
    if special and special not in MOVE: UNKNOWN.add(f'special:{special}'); return OTHER
    if terrain: UNKNOWN.add(f'terrain:{terrain}'); return OTHER
    if key not in PLAIN: UNKNOWN.add(f'key:{key}'); return OTHER
    return 0


def kind_id(low, ps, special):
    if special in MOVE: return TI[special]
    if low: return TI['road'] if ps == 'ALL' else TI['lowNoWalk']
    return TI['high']


def _truthy(v):   # JS truthiness
    return not (v is None or v is False or v == 0 and not isinstance(v, str) or v == '' or (isinstance(v, float) and v != v))


def airflow_cells(st):
    """board indices in an active blower's airflow (devices.rs / tokens.rs: role blower, active = `active` when a bool, else
    not hidden; its rangeTiles)"""
    out = set()
    for dv in st.get('devices') or []:
        if not isinstance(dv, dict) or dv.get('role') != 'blower': continue
        act = dv['active'] if isinstance(dv.get('active'), bool) else not _truthy(dv.get('hidden'))
        if not act: continue
        for p in dv.get('rangeTiles') or []:
            try: r, c = p[0], p[1]
            except (TypeError, IndexError, KeyError): continue
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and float(x).is_integer() for x in (r, c)): continue
            r, c = int(r), int(c)
            if 0 <= r < NR and 0 <= c < NC: out.add(r * NC + c)
    return out


def stage_row(st):
    """int64 [G + 1] tile-type ids of one stage record (column G: off the board = 0)"""
    out = np.zeros(G + 1, np.int64)
    if not st: return out
    legend = st.get('tiles') if st.get('tiles') is not None else (st.get('legend') or {})
    rows = st.get('rows') or []
    flow = airflow_cells(st)
    for r in range(NR):
        line = rows[r] if r < len(rows) else None
        if isinstance(line, list): line = ''.join(str(x) for x in line)
        line = str(line) if line is not None else ''
        for c in range(NC):
            k = r * NC + c
            # grid.rs: a missing cell is tile_forbidden (X: high, no pass)
            low, ps, terrain, special, key = cell(line[c], legend.get(line[c])) if c < len(line) else (False, 'NONE', None, None, 'tile_forbidden')
            out[k] = special_id(terrain, special, key) or (TI['airflow'] if k in flow else kind_id(low, ps, special))
    return out


_TAB = None


def table():
    global _TAB
    if _TAB is None: _TAB = np.stack([stage_row(Fe.stages.get(s)) for s in Fe.STAGES])
    return _TAB


def export_field():
    """the `terrain` entry of an export header: ids, the stage names of the rows, per stage [[board index, id], …] (every
    cell with a non-zero id)"""
    tab = table()
    return dict(names=list(NAMES), stages=list(Fe.STAGES), cells=[[[int(j), int(tab[i, j])] for j in np.nonzero(tab[i])[0]] for i in range(len(Fe.STAGES))])


if __name__ == '__main__':
    tab = table()
    for i, s in enumerate(Fe.STAGES):
        cnt = {NAMES[k]: int((tab[i, :G] == k).sum()) for k in range(N) if (tab[i, :G] == k).any()}
        sp = {NAMES[k]: [f'{j // NC},{j % NC}' for j in np.nonzero(tab[i] == k)[0]] for k in range(1, 9) if (tab[i] == k).any()}
        print(s, cnt, sp)
    if UNKNOWN: print('without an id of their own (otherSpecial):', sorted(UNKNOWN))
