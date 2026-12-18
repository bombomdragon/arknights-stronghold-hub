"""AlphaArk (Archettto/alpha-ark v0.3.0) 实机大脑适配器。

提供两个可独立或组合使用的神经网络引擎：
1. `AlphaArkEconModel`: 加载 `econ-v0.3.0.pt` (AttnNet, 109万参数, 规程20 实机 96.6%)，
   将 `stronghold_maa` 的实机影子环境 `StrongholdRLEnv` 实时翻译为 `SH_TOK` 5 类 Token +
   92 维候选特征与指针，输出 56 维动作空间内的最优经济决策与 Top-3 置信度理由。
2. `AlphaArkPlacer`: 加载 `placement-v0.1.0.pt` (221万参数自回归站位生成器) +
   `placement-scorer-v0.1.0.pt` (82万参数站位打分器)，在保留实机/预设锁位的前提下，
   批量生成贪心 + 采样站位并用打分器择优，输出严格合法的 `PlacedUnit` 列表。
   可供 `alpha_ark` 模式与 `hybrid`（云端大模型经济 + AlphaArk 站位）模式共同调用。
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False

_AGENT_DIR = Path(__file__).resolve().parent
_MAA_ROOT = _AGENT_DIR.parent
_HUB_ROOT = _MAA_ROOT.parent
_RL_DIR = _HUB_ROOT / "stronghold_rl_ai"
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from combat_sim import (  # noqa: E402
    FACINGS,
    CombatUnitSpec,
    PlacedUnit,
    TacticalPlacer,
    can_place_unit_on_tile,
    compute_attack_cells,
)
from env import (  # noqa: E402
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_EQUIP_DPS,
    ACT_EQUIP_TANK,
    ACT_FREEZE,
    ACT_REFRESH,
    ACT_SELL_START,
    ACT_UPGRADE,
    SHOP_SLOTS,
    StrongholdRLEnv,
)

# ── AlphaArk 常量（与 training/econ/full/attn/attn.mjs & cands.mjs 严格对齐） ──
TI = 12
TF = 32
NTYPE = 5
DYN_BASE = 48
MORPH_DYN = 44
DYN_WIDTH = DYN_BASE + MORPH_DYN  # 92

TYPES = ["END", "BUY", "SELL", "REFRESH", "LEVEL", "FREEZE", "FIELD", "BENCH", "EQUIP", "OFFER", "CARD", "LINK"]
T_CODE = {name: i for i, name in enumerate(TYPES)}
T_CODE["DIY"] = len(TYPES)

BONDS = [
    "yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip",
    "siracusaShip", "kazimierzShip", "ursusShip", "iberiaShip", "lethaniaShip",
    "preciShip", "swiftShip", "skillfulShip", "steadShip", "deputShip",
    "visiShip", "miraShip", "investShip", "raidShip", "indomShip",
    "maniShip", "emptyShip", "soloShip", "suntShip", "docShip", "arcaneShip",
]
BOND_IDX = {b: i for i, b in enumerate(BONDS)}

STAGES = [
    "act3autochess_m01", "act3autochess_m02", "act3autochess_m03",
    "act3autochess_m04", "act3autochess_m05", "act3autochess_m06",
    "act3autochess_m09", "act3autochess_m10", "act3autochess_m11",
    "act3autochess_m12",
]
STAGE_CODE = {s: i + 1 for i, s in enumerate(STAGES)}

TERRAINS = ["mire", "smog", "deepsea", "infection", "speedup", "duelGrass"]
TERRAIN_IDX = {t: i + 1 for i, t in enumerate(TERRAINS)}
TILE_OTHER = 7
TILE_AIRFLOW = 8
CNT_CAP = 15

TERRAIN_BY_KEY = {
    "tile_mire": "mire",
    "tile_smog": "smog",
    "tile_deepsea": "deepsea",
    "tile_deepwater": "deepsea",
    "tile_infection": "infection",
    "tile_speedup": "speedup",
    "tile_duel_grassland": "duelGrass",
}
GLYPH_KEY = {
    "#": "tile_forbidden", "X": "tile_forbidden", "r": "tile_road", "R": "tile_road",
    "f": "tile_floor", "p": "tile_floor", "h": "tile_wall", "b": "tile_fence_bound",
    "a": "tile_achand", "A": "tile_achand", "S": "tile_start", "E": "tile_end",
    "I": "tile_telin", "O": "tile_telout", "m": "tile_mire", "g": "tile_smog",
    "d": "tile_deepsea", "i": "tile_infection", "z": "tile_speedup", "w": "tile_duel_grassland",
}
GLYPH_TERRAIN = {
    "m": "mire", "g": "smog", "d": "deepsea", "i": "infection", "z": "speedup", "w": "duelGrass",
}
PLAIN_TILES = {
    "tile_forbidden", "tile_road", "tile_floor", "tile_wall", "tile_fence_bound",
    "tile_achand", "tile_acbag", "tile_start", "tile_end", "tile_telin", "tile_telout",
}
PLAIN_SPECIAL = {"start", "end", "telin", "telout"}

RULE_LEVEL = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5]
DIR_TO_ECON = {"UP": 1, "RIGHT": 2, "DOWN": 3, "LEFT": 4}
OPP_DIR = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}

# 站位生成器 / 打分器常量（19x21 官方棋盘网格）
NR, NC = 19, 21
G_TILES = NR * NC  # 399
FIELD_R0, FIELD_R1 = 9, 12
FIELD_C0, FIELD_C1 = 2, 10
GEN_T_SLOTS = 24
GEN_DIRS = ("UP", "RIGHT", "DOWN", "LEFT")  # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
GEN_DIR_IDX = {d: i for i, d in enumerate(GEN_DIRS)}
GEN_DVEC = {"UP": (1, 0), "RIGHT": (0, 1), "DOWN": (-1, 0), "LEFT": (0, -1)}

# 站位编码枚举（与 alpha-ark/training/train/gen/common.py 严格一致：tcls 0=pad, 1=melee, 2=ranged）
K_PAD, K_FIELD, K_TOKEN, K_BENCH = 0, 1, 2, 3
C_MELEE, C_ANY = 0, 1
T_MELEE, T_RANGED = 1, 2

# 坐标双向映射：garrison_maps (col=0..6, row=0..3 top->bottom) <-> AlphaArk (r=12..9 bottom->top, c=3..9)
def garrison_to_sim(col: int, row: int) -> tuple[int, int]:
    return 12 - int(row), int(col) + 3


def sim_to_garrison(sr: int, sc: int) -> tuple[int, int]:
    return int(sc) - 3, 12 - int(sr)


def _rot_sim(dr: int, dc: int, d: str) -> tuple[int, int]:
    if d == "UP":
        return dc, -dr
    if d == "LEFT":
        return -dr, -dc
    if d == "DOWN":
        return -dc, dr
    return dr, dc


def _lg_dps(val: float) -> float:
    return math.log1p(max(0.0, float(val)) / 100.0) / 3.0


def _h16(x: float) -> float:
    return float(np.float16(x)) if math.isfinite(x) else 0.0


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块 {name}: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 自包含 AlphaArk 数据表加载器 ──────────────────────────────────────────────

class AlphaArkData:
    """一次性加载 simdata_v3_1_1、vocab、cycle_dps2、scorer_index，提供中英文/ID/地形双向映射。"""

    _singleton: AlphaArkData | None = None

    @classmethod
    def get(cls, core_dir: Path | None = None) -> AlphaArkData:
        if cls._singleton is None:
            cls._singleton = cls(core_dir or (_HUB_ROOT / "alpha_ark_core"))
        return cls._singleton

    def __init__(self, core_dir: Path) -> None:
        self.core_dir = Path(core_dir)
        sim_path = self.core_dir / "data" / "simdata_v3_1_1_diy_p1.json"
        vocab_path = self.core_dir / "training" / "econ" / "versions" / "v3_1_1" / "full" / "vocab.json"
        dps_path = self.core_dir / "training" / "econ" / "versions" / "v3_1_1" / "cycle_dps2.json"
        sidx_path = self.core_dir / "training" / "train" / "scorer_index_v3_1.json"
        tables_path = self.core_dir / "engine" / "tables_v3_1_1.json"

        sim = json.loads(sim_path.read_text(encoding="utf-8"))
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        dps_raw = json.loads(dps_path.read_text(encoding="utf-8"))
        sidx = json.loads(sidx_path.read_text(encoding="utf-8"))
        tables = json.loads(tables_path.read_text(encoding="utf-8"))

        self.vocab_chess: list[str] = list(vocab["chess"])
        self.vocab_items: list[str] = list(vocab["items"])
        self.chess_idx: dict[str, int] = {cid: i + 1 for i, cid in enumerate(self.vocab_chess)}
        self.item_idx: dict[str, int] = {iid: i + 1 for i, iid in enumerate(self.vocab_items)}
        self.dps_ops: dict[str, Any] = dps_raw.get("ops", {})
        self.tables_chess: dict[str, Any] = tables.get("chess", {})

        # 盟约映射（中文名 <-> bondId）
        self.bonds_meta: dict[str, dict[str, Any]] = dict(sim["game"].get("bonds", {}))
        self.cn_to_bond: dict[str, str] = {}
        self.bond_to_cn: dict[str, str] = {}
        for bid, rec in self.bonds_meta.items():
            nm = str(rec.get("name") or "").strip()
            if nm:
                self.cn_to_bond[nm] = bid
                self.bond_to_cn[bid] = nm
        # 兼容别名
        self.cn_to_bond.setdefault("协防干员", "deputShip")
        self.cn_to_bond.setdefault("远见", "visiShip")
        self.cn_to_bond.setdefault("灵巧", "skillfulShip")
        self.cn_to_bond.setdefault("绝技", "suntShip")
        self.cn_to_bond.setdefault("聚合", "maniShip")
        self.cn_to_bond.setdefault("助力", "docShip")
        self.cn_to_bond.setdefault("调和", "emptyShip")

        # 干员映射（含常驻 142 干员与 DIY 5 阶自选）
        self.chess_meta: dict[str, dict[str, Any]] = {}
        self.name_to_chess: dict[tuple[str, bool], str] = {}
        self.diy_meta_by_name: dict[tuple[str, bool], dict[str, Any]] = {}
        self.garrisons_by_owner: dict[str, list[str]] = {}
        self.garrisons_meta: dict[str, dict[str, Any]] = dict(sim["game"].get("garrisons", {}))
        for gid, g in self.garrisons_meta.items():
            for own in g.get("owners") or []:
                self.garrisons_by_owner.setdefault(own, []).append(gid)

        for rec in sim.get("chess", {}).values():
            cid = rec.get("id")
            if not cid:
                continue
            self.chess_meta[cid] = rec
            nm = str(rec.get("name") or "").strip()
            if nm:
                self.name_to_chess[(nm, bool(rec.get("golden", False)))] = cid

        for rec in sim.get("diy", {}).values():
            cid = rec.get("id")
            nm = str(rec.get("name") or "").strip()
            if cid and nm:
                self.diy_meta_by_name[(nm, bool(rec.get("golden", False)))] = rec
                self.name_to_chess.setdefault((nm, bool(rec.get("golden", False))), cid)
                self.chess_meta.setdefault(cid, rec)

        # 装备映射（70/70 全覆盖）
        self.item_meta: dict[str, dict[str, Any]] = dict(sim["game"].get("items", {}))
        self.name_to_item: dict[tuple[str, bool], str] = {}
        for iid, rec in self.item_meta.items():
            nm = str(rec.get("name") or "").strip()
            if nm:
                self.name_to_item[(nm, bool(rec.get("isGolden", False)))] = iid

        # 关卡原始数据与特殊地形表（SH_MAP_FEAT=1）
        self.stages_raw: dict[str, dict[str, Any]] = {}
        self.map_tiles_cache: dict[str, dict[str, Any]] = {}
        for sid, srec in sim.get("stages", {}).items():
            raw = srec.get("raw") or srec
            self.stages_raw[sid] = raw
            short = sid.replace("act3autochess_", "")
            self.stages_raw[short] = raw

        # Scorer / Generator 冻结索引空间 (scorer_index_v3_1.json)
        self.sidx = sidx
        self.s_bonds: list[str] = list(sidx["BOND"])
        self.s_bond_i: dict[str, int] = {b: i for i, b in enumerate(self.s_bonds)}
        self.s_gkeys: list[str] = list(sidx["GKEYS"])
        self.s_gkey_i: dict[str, int] = {k: i for i, k in enumerate(self.s_gkeys)}
        self.s_stages: list[str] = list(sidx["STAGES"])
        self.s_stage_i: dict[str, int] = {s: i for i, s in enumerate(self.s_stages)}
        self.s_ekeys: list[str] = list(sidx["EKEYS"])
        self.s_ekey_i: dict[str, int] = {e: i for i, e in enumerate(self.s_ekeys)}

        # BASEI 映射（charId -> frozen index 1..NB-1）
        self.s_bases: list[str] = list(sidx["BASES"])
        basekey_map = {k: i + 1 for i, k in enumerate(sidx["BASEKEY"])}
        self.base_i: dict[str, int] = {}
        for cid, rec in self.chess_meta.items():
            base_id = rec.get("baseId") or cid
            if base_id in self.base_i:
                continue
            bk = f"id:{base_id}" if (rec.get("isDiy") or not rec.get("charId")) else rec["charId"]
            if bk in basekey_map:
                self.base_i[base_id] = basekey_map[bk]
            else:
                self.s_bases.append(base_id)
                self.base_i[base_id] = len(self.s_bases)

        # 站位生成器 range_table
        self.sorted_chess_ids = sorted(self.chess_meta.keys())
        self.rgi: dict[str, int] = {c: i + 1 for i, c in enumerate(self.sorted_chess_ids)}

    def chess_id_of(self, cn_name: str, elite: bool = False) -> str | None:
        cid = self.name_to_chess.get((cn_name, bool(elite)))
        if cid:
            return cid
        return self.name_to_chess.get((cn_name, False))

    def item_id_of(self, cn_name: str, elite: bool = False) -> str | None:
        iid = self.name_to_item.get((cn_name, bool(elite)))
        if iid:
            return iid
        return self.name_to_item.get((cn_name, False))

    def tab_lg(self, chess_id: str | None, pair: str = "300/30") -> float:
        if not chess_id:
            return 0.0
        row = self.dps_ops.get(chess_id)
        if not row:
            return 0.0
        tmap = row.get("t") or {}
        vals = tmap.get(pair) or tmap.get("300/30")
        if not vals:
            return 0.0
        return _lg_dps(vals[0])

    def full_stage_id(self, map_id: str | None) -> str | None:
        if not map_id:
            return None
        s = str(map_id).strip()
        if s.startswith("act3autochess_"):
            return s
        return f"act3autochess_{s}"

    def _deploy_cells_sim(self, stage: dict[str, Any], field: str = "normal") -> dict[tuple[int, int], str]:
        rows = stage.get("rows") or []
        legend = stage.get("tiles") or stage.get("legend") or {}
        out: dict[tuple[int, int], str] = {}
        for r in range(FIELD_R0, FIELD_R1 + 1):
            for c in range(FIELD_C0, FIELD_C1 + 1):
                sr, sc = (r - 7, c) if field == "bossL" else (r, c)
                if 0 <= sr < len(rows) and 0 <= sc < len(rows[sr]):
                    g = rows[sr][sc]
                    t = legend.get(g)
                    if isinstance(t, dict):
                        b, h = t.get("buildable"), t.get("height")
                        if h == "LOW" and b in ("ALL", "MELEE"):
                            out[(r, c)] = "melee"
                        elif (h == "HIGH" and b in ("ALL", "RANGED")) or (h == "LOW" and b == "RANGED"):
                            out[(r, c)] = "ranged"
        for dv in stage.get("devices") or []:
            if not isinstance(dv, dict):
                continue
            pos = dv.get("pos")
            if not isinstance(pos, list) or len(pos) < 2:
                continue
            active = dv["active"] if isinstance(dv.get("active"), bool) else (not dv.get("hidden", False))
            if not active:
                continue
            pr, pc = int(pos[0]), int(pos[1])
            r, c = (pr + 7, pc) if field == "bossL" else (pr, pc)
            if not (FIELD_R0 <= r <= FIELD_R1 and FIELD_C0 <= c <= FIELD_C1):
                continue
            role = dv.get("role")
            if role in ("crate", "mound"):
                out.pop((r, c), None)
            elif role == "platform":
                out[(r, c)] = "ranged"
            elif role == "waterPlatform":
                out[(r, c)] = "melee"
        return out

    def map_tiles(self, map_id: str | None) -> dict[str, Any] | None:
        sid = self.full_stage_id(map_id)
        if not sid or sid not in self.stages_raw:
            return None
        if sid in self.map_tiles_cache:
            return self.map_tiles_cache[sid]
        stage = self.stages_raw[sid]
        kind = np.zeros(G_TILES, dtype=np.uint8)
        flow: list[dict[str, Any] | None] = [None] * G_TILES
        legend = stage.get("tiles") or stage.get("legend") or {}
        rows = stage.get("rows") or []
        for r in range(min(NR, len(rows))):
            line = rows[r]
            for c in range(min(NC, len(line))):
                g = line[c]
                e = legend.get(g) if isinstance(legend.get(g), dict) else None
                key = (e.get("tileKey") or e.get("key") or e.get("tile")) if e else None
                key = key or GLYPH_KEY.get(g, "tile_floor")
                terrain = (e.get("terrain") if e else None) or TERRAIN_BY_KEY.get(key) or GLYPH_TERRAIN.get(g)
                special = (e.get("special") if e else None)
                tk = TERRAIN_IDX.get(terrain or "", 0) or TERRAIN_IDX.get(special or "", 0)
                if not tk:
                    if special and special not in PLAIN_SPECIAL:
                        tk = TILE_OTHER
                    elif terrain:
                        tk = TILE_OTHER
                    elif key not in PLAIN_TILES:
                        tk = TILE_OTHER
                kind[r * NC + c] = tk

        sp_bb = ((stage.get("special") or {}).get("blower") or {}).get("bb") or {}
        for dv in stage.get("devices") or []:
            if not isinstance(dv, dict) or dv.get("role") != "blower":
                continue
            active = dv["active"] if isinstance(dv.get("active"), bool) else (not dv.get("hidden", False))
            if not active:
                continue
            d = str(dv.get("dir") or "UP").upper()
            if d not in OPP_DIR:
                continue
            bb = (dv.get("skill") or {}).get("bb") or sp_bb
            atk = [
                float(bb.get("blower_s_character[equal].atk", 0.0) or 0.0),
                float(bb.get("blower_s_character[vertical].atk", 0.0) or 0.0),
                float(bb.get("blower_s_character[opposite].atk", 0.0) or 0.0),
            ]
            for p in dv.get("rangeTiles") or []:
                if isinstance(p, list) and len(p) >= 2:
                    pr, pc = int(p[0]), int(p[1])
                    if 0 <= pr < NR and 0 <= pc < NC:
                        flow[pr * NC + pc] = {"dir": d, "atk": atk}

        counts_by_field: dict[str, list[int]] = {}
        for field in ("normal", "bossL"):
            cnt = [0] * 8
            for (r, c) in self._deploy_cells_sim(stage, field):
                sr, sc = (r - 7, c) if field == "bossL" else (r, c)
                if 0 <= sr < NR and 0 <= sc < NC:
                    idx = sr * NC + sc
                    if kind[idx]:
                        cnt[int(kind[idx]) - 1] = min(255, cnt[int(kind[idx]) - 1] + 1)
                    if flow[idx] is not None:
                        cnt[TILE_AIRFLOW - 1] = min(255, cnt[TILE_AIRFLOW - 1] + 1)
            counts_by_field[field] = cnt

        mt = {"kind": kind, "flow": flow, "counts": counts_by_field, "stage": stage}
        self.map_tiles_cache[sid] = mt
        return mt

    def tile_counts_int(self, map_id: str | None, is_boss: bool = False) -> list[int]:
        mt = self.map_tiles(map_id)
        out = [0, 0, 0, 0, 0]
        if not mt:
            return out
        cnt = mt["counts"]["bossL" if is_boss else "normal"]
        j = 0
        for k in range(8):
            if cnt[k] > 0 and j < 5:
                out[j] = k * CNT_CAP + min(cnt[k], CNT_CAP)
                j += 1
        return out

    def tile_feats_unit(
        self, map_id: str | None, sr: int, sc: int, facing_upper: str, is_boss: bool = False
    ) -> list[float]:
        out = [0.0] * 9
        mt = self.map_tiles(map_id)
        if not mt:
            return out
        r, c = (sr - 7, sc) if is_boss else (sr, sc)
        if not (0 <= r < NR and 0 <= c < NC):
            return out
        idx = r * NC + c
        tk = int(mt["kind"][idx])
        if tk > 0:
            out[tk - 1] = 1.0
        fl = mt["flow"][idx]
        if fl is not None:
            ud = facing_upper if facing_upper in DIR_TO_ECON else "RIGHT"
            out[7] = 1.0
            if ud == fl["dir"]:
                out[8] = fl["atk"][0]
            elif ud == OPP_DIR[fl["dir"]]:
                out[8] = fl["atk"][2]
            else:
                out[8] = fl["atk"][1]
        return out

    def route_map_for_stage(self, map_id: str | None, is_boss: bool = False) -> np.ndarray:
        """返回 [399, 3] (ground_weight, ground_progress, fly_weight)，供站位生成器 geometry 使用。"""
        out = np.zeros((G_TILES, 3), dtype=np.float32)
        sid = self.full_stage_id(map_id)
        if not sid or sid not in self.stages_raw:
            return out
        stage = self.stages_raw[sid]
        gp = stage.get("groundPathsWithDevices") or stage.get("groundPaths") or {}
        ground: dict[tuple[int, int], tuple[int, float]] = {}
        fly: dict[tuple[int, int], tuple[int, float]] = {}
        for key, tiles in gp.items():
            if not tiles:
                continue
            # 普通回合看上半部 r >= 8，首领回合看下半部 r < 8
            r0 = int(tiles[0][0])
            if is_boss and r0 >= 8:
                continue
            if (not is_boss) and r0 < 8:
                continue
            # 映射回棋盘坐标系 (r 9..12)
            L = max(1, len(tiles) - 1)
            for k, t in enumerate(tiles):
                tr, tc = int(t[0]), int(t[1])
                if is_boss:
                    tr += 7
                if 0 <= tr < NR and 0 <= tc < NC:
                    w, pr = ground.get((tr, tc), (0, 0.0))
                    ground[(tr, tc)] = (w + 1, max(pr, k / L))
                    # 直线近似飞行路线覆盖
                    fw, fpr = fly.get((tr, tc), (0, 0.0))
                    fly[(tr, tc)] = (fw + 1, max(fpr, k / L))
        for (r, c), (w, pr) in ground.items():
            out[r * NC + c, 0] = float(w)
            out[r * NC + c, 1] = float(pr)
        for (r, c), (w, _) in fly.items():
            out[r * NC + c, 2] = float(w)
        return out


# ── AlphaArk 注意力经济模型 (econ-v0.3.0.pt) ──────────────────────────────────

class AlphaArkEconModel:
    """加载 AlphaArk econ-v0.3.0.pt (AttnNet)，将实机影子环境映射到 56 维动作。"""

    def __init__(
        self,
        ckpt_path: Path | None = None,
        core_dir: Path | None = None,
    ) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("AlphaArk 经济模型需要 PyTorch (torch)")
        self.core_dir = Path(core_dir or (_HUB_ROOT / "alpha_ark_core"))
        self.ckpt_path = Path(ckpt_path or (_HUB_ROOT / "models" / "alpha_ark" / "econ-v0.3.0.pt"))
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"未找到 AlphaArk 经济模型权重: {self.ckpt_path}")

        self.data = AlphaArkData.get(self.core_dir)
        attn_mod = _load_py_module(
            "alpha_ark_attn_model",
            self.core_dir / "training" / "econ" / "full" / "attn" / "model.py",
        )
        self.net = attn_mod.AttnNet(d=128, layers=3, heads=4, ffn=512, dyn=DYN_WIDTH)
        ck = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
        sd = ck.get("net") if isinstance(ck, dict) and "net" in ck else ck
        attn_mod.pad_emb(sd, self.net)
        self.net.load_state_dict(sd, strict=True)
        self.net.eval()

        self.last_top_candidates: list[dict[str, Any]] = []
        self.last_equip_hint: tuple[str, str] | None = None
        self.last_infer_ms: float = 0.0

    def _build_tokens_and_cands(
        self,
        env: StrongholdRLEnv,
        legal_mask: np.ndarray,
        live_positions: dict[str, tuple[int, int, str]] | None = None,
        phase: str = "econ",
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[tuple[int, int]]]:
        D = self.data
        r = max(1, int(getattr(env, "round_num", 1) or 1))
        is_boss = r >= 14
        map_id = getattr(getattr(env, "map_data", None), "map_id", None)
        stage_id = D.full_stage_id(map_id)
        pair = "300/30"

        # 统计已有干员数量（普通计数、精锐集合、场上计数、医疗数）
        all_units = list(env.board) + list(env.bench)
        normal_cnt: dict[str, int] = {}
        elite_set: set[str] = set()
        owned_bases: set[str] = set()
        board_bases: dict[str, int] = {}
        healers = 0
        for u in all_units:
            cid = D.chess_id_of(u.spec.name, u.elite)
            rec = D.chess_meta.get(cid or "", {})
            base_id = rec.get("baseId") or cid or u.spec.name
            owned_bases.add(base_id)
            if u.elite:
                elite_set.add(base_id)
            else:
                normal_cnt[base_id] = normal_cnt.get(base_id, 0) + 1
            if u.spec.is_healer or rec.get("profession") == "MEDIC":
                healers += 1
        for u in env.board:
            cid = D.chess_id_of(u.spec.name, u.elite)
            rec = D.chess_meta.get(cid or "", {})
            base_id = rec.get("baseId") or cid or u.spec.name
            board_bases[base_id] = board_bases.get(base_id, 0) + 1

        # 禁用盟约集合
        banned_bonds: set[str] = set()
        for cn in set(getattr(env, "banned_core", set()) or set()) | set(getattr(env, "banned_add", set()) or set()):
            bid = D.cn_to_bond.get(cn)
            if bid:
                banned_bonds.add(bid)

        # 当前盟约人数与激活档位
        cov_counts_cn = env._covenant_counts()
        bond_state: dict[str, tuple[int, bool, int, int]] = {}
        for bid in BONDS:
            cn = D.bond_to_cn.get(bid, "")
            cnt = int(cov_counts_cn.get(cn, 0)) if cn else 0
            rec = D.bonds_meta.get(bid, {})
            ths = rec.get("thresholds") or [rec.get("activeCount", 3)]
            tier = sum(1 for x in ths if cnt >= int(x))
            active = tier >= 1
            layers = int((env.layers or {}).get(cn, 0)) if cn else 0
            bond_state[bid] = (cnt, active, tier, layers)

        # 拟态物质检查
        mimic_indices = [
            idx for idx, eq in enumerate(env.equip_bag)
            if "拟态物质" in eq.spec.name
        ]
        any_mimic_merge = bool(mimic_indices) and any(v >= 2 for v in normal_cnt.values())

        ti_rows: list[list[int]] = []
        tf_rows: list[list[float]] = []

        def push_tok() -> tuple[list[int], list[float], int]:
            idx = len(ti_rows)
            row_i = [0] * TI
            row_f = [0.0] * TF
            ti_rows.append(row_i)
            tf_rows.append(row_f)
            return row_i, row_f, idx

        # ── 1. Global token (ty=0) ──
        gi, gf, _ = push_tok()
        gi[0] = 0
        gi[1] = 0  # boss unknown in live rest unless read
        gi[2] = 11  # default pair bucket
        gi[3] = max(0, min(16, r))
        gi[4] = {"econ": 1, "offer": 2, "card": 3, "diy": 4}.get(phase, 1)
        gi[5] = 0
        gi[6] = STAGE_CODE.get(stage_id or "", 0)
        for j, tc_val in enumerate(D.tile_counts_int(map_id, is_boss=is_boss)):
            gi[7 + j] = tc_val

        deploy_cap = max(1, int(env.deploy_cap() if callable(env.deploy_cap) else env.deploy_cap))
        hand_free = max(0, 10 - len(env.bench))
        up_cost = max(0, int(env.upgrade_cost))
        items_on = sum(len(u.equips) for u in env.board)
        g_floats = [
            r / 14.0,
            float(env.money) / 20.0,
            float(env.hp) / 40.0,
            float(env.level) / 6.0,
            float(up_cost) / 15.0,
            float(env.free_refreshes) / 3.0,
            float(env.refreshes_this_round) / 16.0,
            float(getattr(env, "_ops_acquired_this_round", 0)) / 10.0,
            0.0,  # sells this round
            float(hand_free) / 10.0,
            float(deploy_cap) / 10.0,
            float(healers) / 3.0,
            float(len(all_units)) / 18.0,
            1.0 if env.money >= up_cost else 0.0,
            float(RULE_LEVEL[max(0, min(15, r))]) / 6.0,
            float(env.steps_this_round) / 40.0,
            float(len(env.board)) / float(deploy_cap),
            0.5 if env.in_promo_shop else 0.0,
            0.0, 0.0, 0.0, 0.0,  # score parts (zeroed safely when unavailable)
            0.0,  # bounties
            float(items_on) / 10.0,
            1.0 if env.frozen else 0.0,
            float(len(env.equip_bag)) / 6.0,
            0.0,  # temp chess
            1.0 if env.level < 6 else 0.0,
            0.0,  # econ links
            1.0,  # bias
        ]
        for k, v in enumerate(g_floats):
            gf[k] = _h16(v)

        # ── 2. Unit tokens (ty=1): board then bench ──
        board_tok_idx: list[int] = []
        bench_tok_idx: list[int] = []

        def add_unit_tok(u, where: int, pos_info: tuple[int, int, str] | None) -> int:
            ui, uf, tidx = push_tok()
            cid = D.chess_id_of(u.spec.name, u.elite)
            rec = D.chess_meta.get(cid or "", {})
            base_id = rec.get("baseId") or cid or u.spec.name
            ui[0] = 1
            ui[1] = D.chess_idx.get(cid or "", 0)
            for j, eq in enumerate(u.equips[:3]):
                iid = D.item_id_of(eq.spec.name, eq.elite)
                ui[2 + j] = D.item_idx.get(iid or "", 0)
            sr = sc = -1
            facing_up = "RIGHT"
            if where == 1 and pos_info is not None:
                gc, gr, fac = pos_info
                sr, sc = garrison_to_sim(gc, gr)
                facing_up = str(fac or "right").upper()
                if FIELD_R0 <= sr <= FIELD_R1 and FIELD_C0 <= sc <= FIELD_C1:
                    ui[5] = 1 + (sr - FIELD_R0) * 9 + (sc - FIELD_C0)
                ui[6] = DIR_TO_ECON.get(facing_up, 2)
            # 干员自身盟约 + 变形同构体附赠盟约
            b_ids: list[str] = []
            for cn in u.effective_covenants():
                bid = D.cn_to_bond.get(cn)
                if bid and bid not in b_ids:
                    b_ids.append(bid)
            for j, bid in enumerate(b_ids[:4]):
                ui[7 + j] = BOND_IDX.get(bid, -1) + 1
            ui[11] = where

            nrm_b = normal_cnt.get(base_id, 0)
            is_diy = bool(rec.get("isDiy")) or ("_diy" in (cid or ""))
            is_banned = any(b in banned_bonds for b in b_ids)
            u_floats = [
                1.0 if u.elite else 0.0,
                float(u.spec.tier) / 6.0,
                float(nrm_b) / 2.0,
                1.0 if base_id in elite_set else 0.0,
                1.0 if u.spec.is_healer else 0.0,
                float(len(u.equips)) / 2.0,
                0.0,  # age
                1.0 if is_banned else 0.0,
                float(u.sell_value()) / 6.0,
                D.tab_lg(cid, pair),
                1.0 if is_diy else 0.0,
                float(max(0, 2 - len(u.equips))) / 3.0,
                float(nrm_b) / 3.0,
                float(board_bases.get(base_id, 0)) / 2.0,
                1.0 if where == 1 else 0.0,
                1.0 if where == 2 else 0.0,
                0.0,
                0.0, 0.0,
                float(sr - FIELD_R0) / 3.0 if (where == 1 and sr >= FIELD_R0) else 0.0,
                float(sc - FIELD_C0) / 8.0 if (where == 1 and sc >= FIELD_C0) else 0.0,
                1.0,
            ]
            for k, v in enumerate(u_floats):
                uf[k] = _h16(v)
            if (not u.elite) and bool(mimic_indices) and nrm_b >= 2:
                uf[22] = 1.0
            if where == 1 and FIELD_R0 <= sr <= FIELD_R1 and FIELD_C0 <= sc <= FIELD_C1:
                tfeats = D.tile_feats_unit(map_id, sr, sc, facing_up, is_boss=is_boss)
                for k, v in enumerate(tfeats):
                    uf[23 + k] = _h16(v)
            return tidx

        used_pos = dict(live_positions or {})
        for u in env.board:
            pinfo = used_pos.get(u.spec.name)
            board_tok_idx.append(add_unit_tok(u, 1, pinfo))
        for u in env.bench:
            bench_tok_idx.append(add_unit_tok(u, 2, None))

        # ── 3. Shop slot tokens (ty=2) ──
        shop_tok_idx: dict[int, int] = {}
        for k, card in enumerate(env.shop[:8]):
            si, sf, tidx = push_tok()
            shop_tok_idx[card.slot] = tidx
            si[0] = 2
            si[5] = k + 1
            if not card.name:
                sf[15] = 1.0
                continue
            sf[2] = _h16(float(card.price) / 5.0)
            sf[3] = 1.0 if card.price <= env.money else 0.0
            sf[4] = 1.0 if env.frozen else 0.0
            sf[5] = 1.0 if card.bought else 0.0
            if card.kind == "operator" and card.op_spec is not None:
                cid = D.chess_id_of(card.name, False)
                rec = D.chess_meta.get(cid or "", {})
                base_id = rec.get("baseId") or cid or card.name
                si[1] = D.chess_idx.get(cid or "", 0)
                cbids = [D.cn_to_bond[cn] for cn in card.op_spec.all_covenants if cn in D.cn_to_bond]
                for j, bid in enumerate(cbids[:4]):
                    si[7 + j] = BOND_IDX.get(bid, -1) + 1
                nrm_b = normal_cnt.get(base_id, 0)
                has_elite = base_id in elite_set
                completes = (not has_elite) and (nrm_b >= 2)
                is_banned = any(b in banned_bonds for b in cbids)
                owned = has_elite or (nrm_b > 0)
                sc_h = 3 * card.tier
                if not has_elite:
                    if nrm_b >= 2:
                        sc_h += 26
                    elif nrm_b >= 1:
                        sc_h += 3
                else:
                    sc_h -= 20
                if card.op_spec.is_healer:
                    sc_h += (-25 if healers >= 1 else (8 if r >= 3 else 0))
                for bid in cbids:
                    if bond_state[bid][0] > 0 and not owned:
                        sc_h += 3
                sf[0] = 1.0
                sf[6] = _h16(float(card.tier) / 6.0)
                sf[7] = _h16(float(nrm_b) / 2.0)
                sf[8] = 1.0 if has_elite else 0.0
                sf[9] = 1.0 if card.op_spec.is_healer else 0.0
                sf[10] = 1.0 if completes else 0.0
                sf[11] = _h16(D.tab_lg(cid, pair))
                sf[12] = 1.0 if is_banned else 0.0
                sf[13] = _h16(float(sc_h) / 40.0)
            else:
                iid = D.item_id_of(card.name, False)
                si[2] = D.item_idx.get(iid or "", 0)
                sf[1] = 1.0
            sf[14] = 1.0

        # ── 4. Bond tokens (ty=3): 26 bonds ──
        for i, bid in enumerate(BONDS):
            bi, bf, _ = push_tok()
            bi[0] = 3
            bi[1] = i + 1
            cnt, active, tier, layers = bond_state[bid]
            rec = D.bonds_meta.get(bid, {})
            ths = rec.get("thresholds") or [rec.get("activeCount", 3)]
            nxt = next((int(x) for x in ths if cnt < int(x)), None)
            is_off = bid in banned_bonds
            b_floats = [
                float(cnt) / 6.0,
                1.0 if active else 0.0,
                float(tier) / 2.0,
                min(3.0, float(layers) / 100.0),
                1.0 if is_off else 0.0,
                0.0 if is_off else 1.0,
                float(ths[0]) / 6.0 if ths else 0.0,
                float(nxt - cnt) / 6.0 if nxt is not None else 0.0,
                1.0 if (nxt is None and ths) else 0.0,
                0.0,
                1.0,
            ]
            for k, v in enumerate(b_floats):
                bf[k] = _h16(v)

        # ── 5. Item card tokens (ty=4): 5-slot equip_bag ──
        item_tok_idx: list[int] = []
        for idx, eq in enumerate(env.equip_bag):
            ii, ifv, tidx = push_tok()
            item_tok_idx.append(tidx)
            iid = D.item_id_of(eq.spec.name, eq.elite)
            rec = D.item_meta.get(iid or "", {})
            ii[0] = 4
            ii[1] = D.item_idx.get(iid or "", 0)
            ii[11] = 3
            consume = str(rec.get("kind") or "").startswith("consume_on_equip")
            ifv[0] = 1.0 if rec.get("itemType", "EQUIP") == "EQUIP" else 0.0
            ifv[1] = 1.0 if consume else 0.0
            ifv[2] = 1.0 if eq.elite else 0.0
            ifv[3] = _h16(float(eq.spec.tier) / 6.0)
            ifv[4] = 0.0
            ifv[5] = 1.0
            ifv[6] = 1.0
            if any_mimic_merge and idx in mimic_indices:
                ifv[7] = 1.0

        # ── 6. Candidate enumeration (aligned with cands.mjs & legal_mask) ──
        MISC = 2 * 8 + len(BONDS)  # 42
        cands: list[dict[str, Any]] = []
        ptrs: list[tuple[int, int]] = []

        def make_cand(t_code: int, action_id: int, label: str, slot: int = 0, price: int = 0, meta: Any = None) -> dict[str, Any]:
            dyn = np.zeros(DYN_WIDTH, dtype=np.float32)
            dyn[MISC] = _h16(float(env.money) / 20.0)
            dyn[MISC + 1] = _h16(float(price) / max(1.0, float(env.money)))
            dyn[MISC + 2] = _h16(float(slot) / 5.0)
            dyn[MISC + 3] = _h16(float(len(env.board)) / float(deploy_cap))
            dyn[MISC + 4] = _h16(float(hand_free) / 10.0)
            return {
                "t": t_code, "A": 0, "B": 0, "I": 0, "Y": 0,
                "dyn": dyn, "action_id": action_id, "label": label, "meta": meta,
            }

        def fill_piece_dyn(dyn: np.ndarray, offset: int, cn_name: str, elite: bool, loc: str, n_equips: int, price: int, sell_val: int) -> None:
            cid = D.chess_id_of(cn_name, elite)
            rec = D.chess_meta.get(cid or "", {})
            base_id = rec.get("baseId") or cid or cn_name
            nrm_b = normal_cnt.get(base_id, 0)
            has_elite = base_id in elite_set
            dyn[offset] = 1.0 if loc == "board" else 0.0
            dyn[offset + 1] = 1.0 if loc == "hand" else 0.0
            dyn[offset + 2] = _h16(float(n_equips) / 2.0)
            dyn[offset + 3] = _h16(float(nrm_b) / 3.0)
            dyn[offset + 4] = 1.0 if has_elite else 0.0
            dyn[offset + 5] = 1.0 if (loc == "shop" and (not has_elite) and nrm_b >= 2) else 0.0
            dyn[offset + 6] = _h16(D.tab_lg(cid, pair))
            dyn[offset + 7] = _h16((float(price) if loc == "shop" else float(sell_val)) / 6.0)

        def fill_bond_delta(dyn: np.ndarray, cn_covs: tuple[str, ...], cn_name: str, sign: int) -> None:
            cid = D.chess_id_of(cn_name, False)
            rec = D.chess_meta.get(cid or "", {})
            base_id = rec.get("baseId") or cid or cn_name
            for cn in cn_covs:
                bid = D.cn_to_bond.get(cn)
                if not bid or bid not in BOND_IDX:
                    continue
                bi = BOND_IDX[bid]
                if sign == 0:
                    dyn[16 + bi] = 0.0 if base_id in owned_bases else 0.5
                else:
                    cnt, _, cur_tier, _ = bond_state[bid]
                    brec = D.bonds_meta.get(bid, {})
                    ths = brec.get("thresholds") or [brec.get("activeCount", 3)]
                    new_tier = sum(1 for x in ths if (cnt + sign) >= int(x))
                    dyn[16 + bi] = float(new_tier - cur_tier)

        # END
        if legal_mask[ACT_END_BALANCED]:
            cands.append(make_cand(T_CODE["END"], ACT_END_BALANCED, "结束休整"))
            ptrs.append((-1, -1))

        # REFRESH
        if phase == "econ" and legal_mask[ACT_REFRESH]:
            rprice = 0 if env.free_refreshes > 0 else int(env.refresh_cost)
            cands.append(make_cand(T_CODE["REFRESH"], ACT_REFRESH, "刷新商店", 0, rprice))
            ptrs.append((-1, -1))

        # LEVEL (UPGRADE)
        if phase == "econ" and legal_mask[ACT_UPGRADE]:
            cands.append(make_cand(T_CODE["LEVEL"], ACT_UPGRADE, "升级商店", 0, up_cost))
            ptrs.append((-1, -1))

        # FREEZE
        if phase == "econ" and legal_mask[ACT_FREEZE] and not env.frozen:
            cands.append(make_cand(T_CODE["FREEZE"], ACT_FREEZE, "冻结商店"))
            ptrs.append((-1, -1))

        # BUY / OFFER (shop slots)
        for card in env.shop:
            act_id = ACT_BUY_START + card.slot
            if (not card.name) or card.bought or not (0 <= act_id < len(legal_mask)) or not legal_mask[act_id]:
                continue
            t_code = T_CODE["OFFER"] if phase == "offer" else T_CODE["BUY"]
            c = make_cand(t_code, act_id, f"买#{card.slot} {card.name}({card.price}金)", card.slot, card.price)
            if card.kind == "operator" and card.op_spec is not None:
                cid = D.chess_id_of(card.name, False)
                c["A"] = D.chess_idx.get(cid or "", 0)
                loc_str = "offer" if phase == "offer" else "shop"
                fill_piece_dyn(c["dyn"], 0, card.name, False, loc_str, 0, card.price, 1)
                fill_bond_delta(c["dyn"], card.op_spec.all_covenants, card.name, 0)
            else:
                iid = D.item_id_of(card.name, False)
                c["I"] = D.item_idx.get(iid or "", 0)
            cands.append(c)
            ptrs.append((shop_tok_idx.get(card.slot, -1), -1))

        # SELL (bench units)
        if phase == "econ":
            for b_idx, u in enumerate(env.bench):
                act_id = ACT_SELL_START + b_idx
                if not (0 <= act_id < len(legal_mask)) or not legal_mask[act_id]:
                    continue
                c = make_cand(T_CODE["SELL"], act_id, f"卖整备#{b_idx} {u.spec.name}")
                cid = D.chess_id_of(u.spec.name, u.elite)
                c["A"] = D.chess_idx.get(cid or "", 0)
                fill_piece_dyn(c["dyn"], 0, u.spec.name, u.elite, "hand", len(u.equips), 0, u.sell_value())
                cands.append(c)
                ptrs.append((bench_tok_idx[b_idx], -1))

        # EQUIP (map AlphaArk per-(item, target) equip candidates into ACT_EQUIP_DPS / ACT_EQUIP_TANK)
        if phase == "econ" and (legal_mask[ACT_EQUIP_DPS] or legal_mask[ACT_EQUIP_TANK]):
            for e_idx, eq in enumerate(env.equip_bag):
                iid = D.item_id_of(eq.spec.name, eq.elite)
                irec = D.item_meta.get(iid or "", {})
                consume = str(irec.get("kind") or "").startswith("consume_on_equip")
                for u_idx, u in enumerate(env.board):
                    if (not consume) and len(u.equips) >= 2:
                        continue
                    is_tank = u.spec.profession == "重装" or u.spec.is_healer
                    act_id = ACT_EQUIP_TANK if (is_tank and legal_mask[ACT_EQUIP_TANK]) else (
                        ACT_EQUIP_DPS if legal_mask[ACT_EQUIP_DPS] else ACT_EQUIP_TANK
                    )
                    if not legal_mask[act_id]:
                        continue
                    c = make_cand(
                        T_CODE["EQUIP"], act_id,
                        f"装 {eq.spec.name}->{u.spec.name}",
                        meta=(eq.spec.name, u.spec.name),
                    )
                    cid = D.chess_id_of(u.spec.name, u.elite)
                    c["I"] = D.item_idx.get(iid or "", 0)
                    c["B"] = D.chess_idx.get(cid or "", 0)
                    fill_piece_dyn(c["dyn"], 8, u.spec.name, u.elite, "board", len(u.equips), 0, u.sell_value())
                    cands.append(c)
                    ptrs.append((board_tok_idx[u_idx], item_tok_idx[e_idx]))

        ti_arr = np.asarray(ti_rows, dtype=np.int64)
        tf_arr = np.asarray(tf_rows, dtype=np.float32)
        return ti_arr, tf_arr, cands, ptrs

    @torch.no_grad()
    def decide(
        self,
        env: StrongholdRLEnv,
        legal_mask: np.ndarray,
        live_positions: dict[str, tuple[int, int, str]] | None = None,
    ) -> tuple[int, float, str]:
        t0 = time.perf_counter()
        phase = "offer" if getattr(env, "in_promo_shop", False) else "econ"
        ti_np, tf_np, cands, ptrs = self._build_tokens_and_cands(env, legal_mask, live_positions, phase=phase)
        if not cands:
            legal_ids = np.flatnonzero(legal_mask)
            fallback = int(ACT_END_BALANCED if legal_mask[ACT_END_BALANCED] else (legal_ids[0] if len(legal_ids) else ACT_END_BALANCED))
            return fallback, 0.0, "AlphaArk: 无可枚举候选，兜底执行"

        K = len(cands)
        T = ti_np.shape[0]
        ti = torch.from_numpy(ti_np).unsqueeze(0)
        tf = torch.from_numpy(tf_np).unsqueeze(0)
        tmask = torch.ones((1, T), dtype=torch.bool)
        ct = torch.tensor([[c["t"] for c in cands]], dtype=torch.long)
        cA = torch.tensor([[c["A"] for c in cands]], dtype=torch.long)
        cB = torch.tensor([[c["B"] for c in cands]], dtype=torch.long)
        cI = torch.tensor([[c["I"] for c in cands]], dtype=torch.long)
        cY = torch.tensor([[c["Y"] for c in cands]], dtype=torch.long)
        cd = torch.from_numpy(np.stack([c["dyn"] for c in cands], axis=0)).unsqueeze(0)
        cp = torch.tensor([ptrs], dtype=torch.long)
        cmask = torch.ones((1, K), dtype=torch.bool)

        h, ty = self.net.encode(ti, tf, tmask)
        val = float(self.net.value(h, ty, tmask)[0].item())
        logits = self.net.logits(h, tmask, ct, cA, cB, cI, cY, cd, cp, cmask)[0].cpu().numpy()

        order = np.argsort(-logits)
        best_i = int(order[0])
        best = cands[best_i]
        self.last_equip_hint = best["meta"] if best["t"] == T_CODE["EQUIP"] else None
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        self.last_top_candidates = [
            {"label": cands[int(i)]["label"], "logit": round(float(logits[int(i)]), 3), "action": int(cands[int(i)]["action_id"])}
            for i in order[:3]
        ]
        top_txt = " | ".join(f"{x['label']}({x['logit']:+.2f})" for x in self.last_top_candidates)
        reason = f"[AlphaArk econ-v0.3.0 | {self.last_infer_ms:.1f}ms | V={val:.2f}] {top_txt}"
        return int(best["action_id"]), val, reason


# ── AlphaArk 生成式站位模型 + 打分器 (placement-v0.1.0 + scorer-v0.1.0) ──────────

class _StandaloneScorer(nn.Module if _HAS_TORCH else object):  # type: ignore[misc]
    """与 alpha-ark/training/train/gen/scorer_ref.py 完全同构的独立 Scorer（不依赖 SP_REPO）。"""

    def __init__(self, nb: int, fs: int = 99, fg: int = 86, fe: int = 343, d: int = 128, L: int = 3) -> None:
        super().__init__()
        self.idemb = nn.Embedding(nb, 32)
        self.temb = nn.Embedding(G_TILES + 1, 16)
        self.demb = nn.Embedding(4, 4)
        self.tok = nn.Sequential(nn.Linear(32 + fs + 16 + 4 + 1 + 7 + 2 * (32 + fs), d), nn.GELU(), nn.Linear(d, d))
        self.glob = nn.Sequential(nn.Linear(fg + fe + 16 + 16, d), nn.GELU(), nn.Linear(d, d))
        self.semb = nn.Embedding(16, 16)
        self.bemb = nn.Embedding(20, 16)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.05, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.head_n = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 4))
        self.head_b = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 3))
        self.leader_w = 0.2

    def forward(self, sid, sf, mask, gl, ecnt, stage, boss, tile, dirs, front, behind, geo):
        base = torch.cat([self.idemb(sid), sf], -1)

        def nb_fn(idx):
            ok = (idx >= 0).float().unsqueeze(-1)
            return torch.gather(base, 1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, base.shape[-1])) * ok

        onb = (tile < G_TILES).float().unsqueeze(-1)
        x = self.tok(torch.cat([base, self.temb(tile), self.demb(dirs), onb, geo, nb_fn(front), nb_fn(behind)], -1))
        g = self.glob(torch.cat([gl, ecnt, self.semb(stage), self.bemb(boss)], -1)).unsqueeze(1)
        h = self.enc(torch.cat([g, x], 1), src_key_padding_mask=torch.cat([torch.zeros_like(mask[:, :1]), 1 - mask], 1).bool())
        m = mask.unsqueeze(-1)
        pooled = torch.cat([h[:, 0], (h[:, 1:] * m * onb).sum(1) / (m * onb).sum(1).clamp(min=1)], -1)
        return self.head_n(pooled), self.head_b(pooled)


class AlphaArkPlacer:
    """AlphaArk 站位生成器 (placement-v0.1.0.pt) + 站位打分器 (placement-scorer-v0.1.0.pt)。"""

    def __init__(
        self,
        gen_ckpt: Path | None = None,
        scorer_ckpt: Path | None = None,
        core_dir: Path | None = None,
    ) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("AlphaArk 站位模型需要 PyTorch (torch)")
        self.core_dir = Path(core_dir or (_HUB_ROOT / "alpha_ark_core"))
        self.gen_ckpt = Path(gen_ckpt or (_HUB_ROOT / "models" / "alpha_ark" / "placement-v0.1.0.pt"))
        self.scorer_ckpt = Path(scorer_ckpt or (_HUB_ROOT / "models" / "alpha_ark" / "placement-scorer-v0.1.0.pt"))
        if not self.gen_ckpt.is_file():
            raise FileNotFoundError(f"未找到 AlphaArk 站位生成器权重: {self.gen_ckpt}")

        self.data = AlphaArkData.get(self.core_dir)
        gen_mod = _load_py_module(
            "alpha_ark_gen_model",
            self.core_dir / "training" / "train" / "gen" / "model.py",
        )
        self._gen_mod = gen_mod

        ck = torch.load(str(self.gen_ckpt), map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        sd = dict(ck["model"])
        need_nb = max(int(cfg["NB"]), len(self.data.s_bases) + 1)
        if need_nb > int(cfg["NB"]):
            w = sd["idemb.weight"]
            w2 = w.mean(0, keepdim=True).repeat(need_nb, 1)
            w2[: w.shape[0]] = w
            sd["idemb.weight"] = w2
            cfg["NB"] = need_nb
        self.gen = gen_mod.Generator(**cfg)
        self.gen.load_state_dict(sd, strict=True)
        self.gen.eval()
        self.nb = need_nb

        # 可选打分器
        self.scorer: _StandaloneScorer | None = None
        if self.scorer_ckpt.is_file():
            sck = torch.load(str(self.scorer_ckpt), map_location="cpu", weights_only=False)
            ssd = dict(sck["model"])
            snb = ssd["idemb.weight"].shape[0]
            if snb < need_nb:
                w = ssd["idemb.weight"]
                w2 = w.mean(0, keepdim=True).repeat(need_nb, 1)
                w2[:snb] = w
                ssd["idemb.weight"] = w2
                snb = need_nb
            d = ssd["tok.0.weight"].shape[0]
            L = len({k.split(".")[2] for k in ssd if k.startswith("enc.layers.")})
            self.scorer = _StandaloneScorer(nb=snb, d=d, L=L)
            self.scorer.load_state_dict(ssd, strict=True)
            self.scorer.leader_w = float(sck.get("leader_w", 0.2))
            self.scorer.eval()

        self._tables = self._build_range_tables()
        self.last_note: str = ""

    def _build_range_tables(self):
        D = self.data
        grids: list[list[list[int]]] = [[[0, 0]]]
        for cid in D.sorted_chess_ids:
            rec = D.chess_meta.get(cid, {})
            trec = D.tables_chess.get(cid, {})
            rg = trec.get("rangeRecGrid") or rec.get("rangeGrid") or [[0, 0]]
            grids.append([[int(p[0]), int(p[1])] for p in rg] if rg else [[0, 0]])
        K = max(len(g) for g in grids)
        rg_off = np.zeros((len(grids), K, 2), dtype=np.int8)
        rg_n = np.zeros(len(grids), dtype=np.int8)
        for i, g in enumerate(grids):
            rg_n[i] = max(1, len(g))
            for j, (a, b) in enumerate(g):
                rg_off[i, j] = (a, b)
        return self._gen_mod.Tables(
            {
                "rg_off": rg_off,
                "rg_n": rg_n,
                "dm_tiles": np.zeros((1, 1), dtype=np.int16),
                "dm_cls": np.zeros((1, 1), dtype=np.int8),
                "routes": np.zeros((1, G_TILES + 1, 3), dtype=np.float16),
            },
            torch.device("cpu"),
        )

    def _encode_inputs(
        self,
        env: StrongholdRLEnv,
        specs: list[CombatUnitSpec],
        pinned: dict[int, tuple[int, int, str]],
    ) -> dict[str, Any]:
        D = self.data
        map_data = env.map_data
        map_id = getattr(map_data, "map_id", "m01")
        sid_full = D.full_stage_id(map_id) or "act3autochess_m01"
        r = max(1, int(getattr(env, "round_num", 1) or 1))
        is_boss = r >= 14

        # 合法可部署格（map_data.tiles 仅收录可部署格，保证与实机 100% 同步）
        dmap: list[tuple[int, int, int, int]] = []  # (sim_tile_idx, tcls, gcol, grow)
        for (gc, gr), tile in sorted(map_data.tiles.items()):
            sr, sc = garrison_to_sim(gc, gr)
            if not (0 <= sr < NR and 0 <= sc < NC):
                continue
            tcls = T_RANGED if tile.is_high else T_MELEE
            dmap.append((sr * NC + sc, tcls, gc, gr))
        dmap.sort(key=lambda x: x[0])
        tile_to_j = {t_idx: j for j, (t_idx, _, _, _) in enumerate(dmap)}
        NT = len(dmap)

        # 干员槽（最多 24 槽）
        sid = np.zeros(GEN_T_SLOTS, dtype=np.int64)
        sf = np.zeros((GEN_T_SLOTS, 8 + len(D.s_bonds) + len(D.s_gkeys)), dtype=np.float32)
        smask = np.zeros(GEN_T_SLOTS, dtype=np.int64)
        kind = np.zeros(GEN_T_SLOTS, dtype=np.int64)
        pcls = np.full(GEN_T_SLOTS, C_ANY, dtype=np.int64)
        rg = np.zeros(GEN_T_SLOTS, dtype=np.int64)
        tok_t = np.full(GEN_T_SLOTS, -1, dtype=np.int64)
        tok_d = np.zeros(GEN_T_SLOTS, dtype=np.int64)
        rgrids: list[list[tuple[int, int]]] = [[(0, 0)] for _ in range(GEN_T_SLOTS)]

        n_specs = min(len(specs), GEN_T_SLOTS)
        fsl_list: list[int] = []
        for i in range(n_specs):
            sp = specs[i]
            smask[i] = 1
            cid = D.chess_id_of(sp.name, sp.elite)
            rec = D.chess_meta.get(cid or "", {})
            base_id = rec.get("baseId") or cid or ""
            sid[i] = min(self.nb - 1, D.base_i.get(base_id, 0))
            sf[i, 1] = 1.0 if sp.elite else 0.0
            sf[i, 2] = float(sp.tier) / 6.0
            sf[i, 3] = 0.0
            pos_str = (rec.get("position") or ("MELEE" if sp.is_melee else "RANGED")).upper()
            pos_idx = {"MELEE": 0, "RANGED": 1, "ALL": 2}.get(pos_str, 2)
            sf[i, 4 + pos_idx] = 1.0
            sf[i, 7] = 1.0 if (sp.anti_air or rec.get("canHitFly")) else 0.0
            for b in rec.get("bonds") or []:
                if b in D.s_bond_i:
                    sf[i, 8 + D.s_bond_i[b]] = 1.0
            for gid in D.garrisons_by_owner.get(cid or "", []):
                gg = D.garrisons_meta.get(gid)
                if gg:
                    gk = f"{gg.get('eventType')}:{gg.get('effectKey')}"
                    if gk in D.s_gkey_i:
                        sf[i, 8 + len(D.s_bonds) + D.s_gkey_i[gk]] = 1.0

            is_melee_only = sp.is_melee and (not getattr(sp, "place_on_ranged", False))
            pcls[i] = C_MELEE if is_melee_only else C_ANY
            rg[i] = D.rgi.get(cid or "", 0)
            rgrids[i] = [(int(a), int(b)) for a, b in (rec.get("rangeGrid") or [[0, 0]])]

            if i in pinned:
                pgc, pgr, pfac = pinned[i]
                psr, psc = garrison_to_sim(pgc, pgr)
                pj = tile_to_j.get(psr * NC + psc, -1)
                if pj >= 0:
                    kind[i] = K_TOKEN  # 固定锁位，生成器保持不动并围绕它摆其余干员
                    tok_t[i] = pj
                    tok_d[i] = GEN_DIR_IDX.get(str(pfac).upper(), 1)
                    continue
            kind[i] = K_FIELD
            fsl_list.append(i)

        # 全局特征 gl[86]
        gl = np.zeros(8 + 3 * len(D.s_bonds), dtype=np.float32)
        gl[0] = float(r) / 15.0
        gl[1] = 1.0 if is_boss else 0.0
        gl[2] = float(env.hp) / 30.0
        gl[3] = float(env.level) / 6.0
        gl[4] = float(max(1, int(env.deploy_cap() if callable(env.deploy_cap) else env.deploy_cap))) / 10.0
        gl[5] = float(sum((env.layers or {}).values())) / 350.0
        gl[6] = 1.0 if r >= 15 else 0.0
        cov_counts_cn = env._covenant_counts()
        for b, bi in D.s_bond_i.items():
            cn = D.bond_to_cn.get(b, "")
            cnt = int(cov_counts_cn.get(cn, 0)) if cn else 0
            brec = D.bonds_meta.get(b, {})
            ths = brec.get("thresholds") or [brec.get("activeCount", 3)]
            tier = sum(1 for x in ths if cnt >= int(x))
            layers = int((env.layers or {}).get(cn, 0)) if cn else 0
            j = 8 + 3 * bi
            gl[j] = float(cnt) / 6.0
            gl[j + 1] = float(tier) / 3.0
            gl[j + 2] = float(layers) / 200.0

        ecnt = np.zeros(len(D.s_ekeys), dtype=np.float32)
        route_399 = D.route_map_for_stage(map_id, is_boss=is_boss)
        route_pad = np.concatenate([route_399, np.zeros((1, 3), dtype=np.float32)], axis=0)

        return {
            "dmap": dmap,
            "NT": NT,
            "sid": sid,
            "sf": sf,
            "smask": smask,
            "kind": kind,
            "pcls": pcls,
            "rg": rg,
            "tok_t": tok_t,
            "tok_d": tok_d,
            "fsl": fsl_list,
            "gl": gl,
            "ecnt": ecnt,
            "stage": D.s_stage_i.get(sid_full, 0),
            "bossid": 0,
            "is_boss": is_boss,
            "route": route_pad,
            "route_399": route_399,
            "rgrids": rgrids,
        }

    @torch.no_grad()
    def _score_candidates(
        self, enc: dict[str, Any], cur_t_batch: np.ndarray, cur_d_batch: np.ndarray
    ) -> np.ndarray:
        B = cur_t_batch.shape[0]
        if self.scorer is None:
            return np.zeros(B, dtype=np.float32)
        tiles_arr = np.array([t for t, _, _, _ in enc["dmap"]], dtype=np.int64)
        route_399 = enc["route_399"]
        rgrids = enc["rgrids"]

        tiles_t = np.full((B, GEN_T_SLOTS), G_TILES, dtype=np.int64)
        dirs_t = np.zeros((B, GEN_T_SLOTS), dtype=np.int64)
        front_t = np.full((B, GEN_T_SLOTS), -1, dtype=np.int64)
        behind_t = np.full((B, GEN_T_SLOTS), -1, dtype=np.int64)
        geo_t = np.zeros((B, GEN_T_SLOTS, 7), dtype=np.float32)

        for b in range(B):
            at: dict[tuple[int, int], int] = {}
            for i in range(GEN_T_SLOTS):
                tj = int(cur_t_batch[b, i])
                if tj < 0 or tj >= len(tiles_arr):
                    continue
                tidx = int(tiles_arr[tj])
                tiles_t[b, i] = tidx
                dirs_t[b, i] = int(cur_d_batch[b, i])
                at[(tidx // NC, tidx % NC)] = i
            for (r, c), i in at.items():
                d = GEN_DIRS[int(dirs_t[b, i])]
                fr, fc = GEN_DVEC[d]
                front_t[b, i] = at.get((r + fr, c + fc), -1)
                behind_t[b, i] = at.get((r - fr, c - fc), -1)
                cov_g = cov_f = 0
                wsum = 0.0
                prog = 0.0
                for dr, dc in rgrids[i]:
                    a, bb = _rot_sim(dr, dc, d)
                    tr, tc = r + a, c + bb
                    if 0 <= tr < NR and 0 <= tc < NC:
                        rv = route_399[tr * NC + tc]
                        if rv[0] > 0:
                            cov_g += 1
                            wsum += float(rv[0])
                            prog = max(prog, float(rv[1]))
                        if rv[2] > 0:
                            cov_f += 1
                selfv = route_399[r * NC + c]
                geo_t[b, i] = [
                    cov_g / 8.0, wsum / 16.0, prog, cov_f / 8.0,
                    1.0 if selfv[0] > 0 else 0.0, float(selfv[1]), len(rgrids[i]) / 20.0,
                ]

        sid_t = torch.from_numpy(np.repeat(enc["sid"][None, :], B, axis=0))
        sf_t = torch.from_numpy(np.repeat(enc["sf"][None, :, :], B, axis=0))
        mask_t = torch.from_numpy(np.repeat(enc["smask"][None, :].astype(np.float32), B, axis=0))
        gl_t = torch.from_numpy(np.repeat(enc["gl"][None, :], B, axis=0))
        ecnt_t = torch.from_numpy(np.repeat(np.log1p(enc["ecnt"])[None, :], B, axis=0))
        stage_t = torch.full((B,), int(enc["stage"]), dtype=torch.long)
        boss_t = torch.full((B,), int(enc["bossid"]), dtype=torch.long)
        pn, pb = self.scorer(
            sid_t, sf_t, mask_t, gl_t, ecnt_t, stage_t, boss_t,
            torch.from_numpy(tiles_t), torch.from_numpy(dirs_t),
            torch.from_numpy(front_t), torch.from_numpy(behind_t), torch.from_numpy(geo_t),
        )
        ys = torch.tensor([10.0, 20.0, 10.0, 50.0])
        if enc["is_boss"]:
            obj = pb[:, 0] + self.scorer.leader_w * pb[:, 1]
        else:
            yn = pn * ys
            obj = -yn[:, 0] + 0.5 * (yn[:, 1] + yn[:, 2])
        return obj.cpu().numpy()

    @torch.no_grad()
    def score_layouts(
        self,
        env: StrongholdRLEnv,
        specs: list[CombatUnitSpec],
        layouts: list[dict[int, tuple[int, int, str]]],
    ) -> list[float]:
        """使用 placement-scorer-v0.1.0 对多套候选布阵进行批量神经网络评分。"""
        if not specs or not layouts or self.scorer is None:
            return [0.0 for _ in layouts]
        enc = self._encode_inputs(env, specs, {})
        tile_to_j = {(gc, gr): j for j, (_, _, gc, gr) in enumerate(enc["dmap"])}
        B = len(layouts)
        cur_t = np.full((B, GEN_T_SLOTS), -1, dtype=np.int64)
        cur_d = np.zeros((B, GEN_T_SLOTS), dtype=np.int64)
        for b, lay in enumerate(layouts):
            for idx, (gc, gr, fac) in lay.items():
                if 0 <= idx < GEN_T_SLOTS:
                    j = tile_to_j.get((int(gc), int(gr)), -1)
                    if j >= 0:
                        cur_t[b, idx] = j
                        cur_d[b, idx] = GEN_DIR_IDX.get(str(fac).upper(), 1)
        scores = self._score_candidates(enc, cur_t, cur_d)
        return [float(x) for x in scores]

    @torch.no_grad()
    def plan_deployment(
        self,
        env: StrongholdRLEnv,
        specs: list[CombatUnitSpec],
        *,
        pinned_cells: dict[int, tuple[int, int, str]] | None = None,
        sample_k: int = 8,
        seed: int = 42,
    ) -> tuple[list[PlacedUnit], str]:
        t0 = time.perf_counter()
        if not specs:
            return [], "AlphaArk 站位: 无待部署干员"

        pinned = dict(pinned_cells or {})
        enc = self._encode_inputs(env, specs, pinned)
        dmap = enc["dmap"]
        NT = enc["NT"]
        fsl_list = enc["fsl"]
        map_data = env.map_data

        # 如果所有干员均已锁位，直接构建 PlacedUnit
        if not fsl_list or NT == 0:
            out: list[PlacedUnit] = []
            for i, sp in enumerate(specs):
                if i in pinned:
                    gc, gr, fac = pinned[i]
                    tile = map_data.tiles.get((gc, gr))
                    if tile is not None:
                        out.append(self._make_placed(sp, gc, gr, fac, tile))
            self.last_note = f"[AlphaArk 站位] 全部 {len(out)} 名干员保持锁位"
            return out, self.last_note

        B = 1 + max(0, int(sample_k))
        P = len(fsl_list)
        tiles_np = np.array([t for t, _, _, _ in dmap], dtype=np.int64)
        tcls_np = np.array([c for _, c, _, _ in dmap], dtype=np.int64)

        def rep(arr):
            return torch.from_numpy(np.repeat(arr[None, ...], B, axis=0))

        fsl_arr = np.array(fsl_list, dtype=np.int64)
        fpcls_arr = np.array([enc["pcls"][i] for i in fsl_list], dtype=np.int64)
        frg_arr = np.array([enc["rg"][i] for i in fsl_list], dtype=np.int64)
        bt = {
            "sid": rep(enc["sid"]),
            "sf": rep(enc["sf"]),
            "smask": rep(enc["smask"]),
            "gl": rep(enc["gl"]),
            "ecnt": rep(np.log1p(enc["ecnt"])),
            "stage": torch.full((B,), int(enc["stage"]), dtype=torch.long),
            "bossid": torch.full((B,), int(enc["bossid"]), dtype=torch.long),
            "kind": rep(enc["kind"]),
            "pcls": rep(enc["pcls"]),
            "fsl": rep(fsl_arr),
            "fval": torch.ones((B, P), dtype=torch.bool),
            "fpcls": rep(fpcls_arr),
            "frg": rep(frg_arr),
            "tiles": rep(tiles_np),
            "tcls": rep(tcls_np),
            "route": rep(enc["route"].astype(np.float16)),
        }
        geo = self._gen_mod.geometry(self._tables, bt["frg"], bt["tiles"], bt["route"])
        cur_t = rep(enc["tok_t"]).clone()
        cur_d = rep(enc["tok_d"]).clone()
        rng = np.random.default_rng(seed)
        U = torch.from_numpy(rng.random((B, P, 2)).astype(np.float32))
        greedy_mask = torch.zeros(B, dtype=torch.bool)
        greedy_mask[0] = True
        ar = torch.arange(B)
        NEG = -1e9

        for step in range(P):
            lp, lt, legal4, rem = self.gen.forward(bt, cur_t, cur_d, geo)  # [B,P], [B,P,NT,4], [B,P,NT,4], [B,P]
            legal = legal4.reshape(B, P, NT * 4)
            sel = rem & legal.any(2)
            act = sel.any(1)
            if not act.any():
                break
            lpp = F.log_softmax(lp.masked_fill(~sel, NEG), dim=-1)
            lpl = F.log_softmax(lt.reshape(B, P, NT * 4).masked_fill(~legal, NEG), dim=-1)
            joint = (lpp.unsqueeze(2) + lpl).masked_fill(~(legal & sel.unsqueeze(2)), NEG).reshape(B, -1)
            a = joint.argmax(1)
            ig = a // (NT * 4)
            tdg = a % (NT * 4)
            # 采样分支
            p_piece = (lpp.exp() * sel.float()).clamp(min=0.0)
            c_piece = p_piece.cumsum(1)
            i_s = torch.searchsorted(c_piece.contiguous(), (U[:, step, 0].clamp(min=1e-7) * c_piece[:, -1]).unsqueeze(1).contiguous()).squeeze(1).clamp(max=P - 1)
            p_td = (lpl[ar, i_s].exp() * legal[ar, i_s].float()).clamp(min=0.0)
            c_td = p_td.cumsum(1)
            td_s = torch.searchsorted(c_td.contiguous(), (U[:, step, 1].clamp(min=1e-7) * c_td[:, -1]).unsqueeze(1).contiguous()).squeeze(1).clamp(max=NT * 4 - 1)
            i_pick = torch.where(greedy_mask, ig, i_s)
            td_pick = torch.where(greedy_mask, tdg, td_s)
            slot = torch.where(act, bt["fsl"][ar, i_pick], torch.zeros_like(i_pick))
            cur_t[ar, slot] = torch.where(act, td_pick // 4, cur_t[ar, slot])
            cur_d[ar, slot] = torch.where(act, td_pick % 4, cur_d[ar, slot])

        ct_np = cur_t.cpu().numpy()
        cd_np = cur_d.cpu().numpy()
        scores = self._score_candidates(enc, ct_np, cd_np)
        best_b = int(np.argmax(scores))

        placed_out: list[PlacedUnit] = []
        used_cells: set[tuple[int, int]] = set()
        leftover: list[CombatUnitSpec] = []
        for i, sp in enumerate(specs):
            if i < GEN_T_SLOTS and ct_np[best_b, i] >= 0:
                tj = int(ct_np[best_b, i])
                _, _, gc, gr = dmap[tj]
                fac = GEN_DIRS[int(cd_np[best_b, i])].lower()
                tile = map_data.tiles.get((gc, gr))
                if tile is not None and (gc, gr) not in used_cells and can_place_unit_on_tile(sp, tile):
                    placed_out.append(self._make_placed(sp, gc, gr, fac, tile))
                    used_cells.add((gc, gr))
                    continue
            leftover.append(sp)

        # 若有极少数超长/非法漏摆干员，用 TacticalPlacer 合法补位
        has_flying = bool(getattr(getattr(env, "current_preview", None), "has_flying", False))
        for sp in leftover:
            for (gc, gr), tile in map_data.tiles.items():
                if (gc, gr) not in used_cells and can_place_unit_on_tile(sp, tile):
                    pu = TacticalPlacer.place_unit_at_cell(map_data, sp, gc, gr, placed_out, has_flying=has_flying)
                    if pu is not None:
                        placed_out.append(pu)
                        used_cells.add((gc, gr))
                        break

        ms = (time.perf_counter() - t0) * 1000.0
        src = "greedy" if best_b == 0 else f"sample#{best_b}"
        self.last_note = f"[AlphaArk placement-v0.1.0 + scorer | {ms:.1f}ms | {src} score={scores[best_b]:.2f} / {B}候选]"
        return placed_out, self.last_note

    @staticmethod
    def _make_placed(sp: CombatUnitSpec, col: int, row: int, facing: str, tile) -> PlacedUnit:
        fac = facing if facing in FACINGS else "right"
        atk_cells = compute_attack_cells(col, row, sp.range_offsets, fac)
        sk_cells = (
            compute_attack_cells(col, row, sp.skill_range_offsets, fac)
            if getattr(sp, "skill_range_offsets", None)
            else atk_cells
        )
        return PlacedUnit(
            unit=sp,
            col=int(col),
            row=int(row),
            facing=fac,
            is_high=bool(tile.is_high),
            attack_cells=atk_cells,
            is_sealed_ground=bool(tile.is_sealed_ground),
            special_terrain=str(getattr(tile, "special_terrain", "") or ""),
            skill_attack_cells=sk_cells,
        )
