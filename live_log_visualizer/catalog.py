"""只读加载《卫戍协议》官方静态数据（地图、干员、装备、盟约、策略）与双态头像白名单索引。"""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any

# 十核心阵营专属辨识色（克制高对比，便于在深色战术面板中一眼区分）
CORE_FACTION_COLORS: dict[str, str] = {
    "乌萨斯": "#E05A5A",
    "维多利亚": "#E5B449",
    "谢拉格": "#5DC8F2",
    "炎": "#F28B3C",
    "叙拉古": "#9B7CEB",
    "伊比利亚": "#46BFA8",
    "莱塔尼亚": "#C98BFA",
    "卡西米尔": "#F5D061",
    "萨尔贡": "#76C868",
    "阿戈尔": "#4E9CF5",
}

SPECIAL_TERRAIN_LABELS: dict[str, str] = {
    "ice": "冰面",
    "swamp": "沼泽",
    "redFloor": "红地板",
    "conceal": "隐匿格",
    "blueArrow": "蓝箭头",
    "cactus": "仙人掌",
    "activeOriginium": "活性源石",
    "medicRune": "医疗符文",
    "atkRune": "攻击符文",
    "defRune": "防御符文",
    "spdRune": "攻速符文",
}


def _parse_map_entry(raw_map: dict[str, Any]) -> dict[str, Any]:
    """将官方 garrison_maps.json 的单张地图规范化为 7×4 网格、出入口和路径几何。"""
    routes = raw_map.get("routes") if isinstance(raw_map.get("routes"), list) else []
    route_set: set[tuple[int, int]] = set()
    for rt in routes:
        pts = rt.get("cells") if isinstance(rt, dict) else []
        if not isinstance(pts, list):
            continue
        for pt in pts:
            if isinstance(pt, list) and len(pt) >= 2:
                route_set.add((int(pt[0]), int(pt[1])))

    special_map: dict[tuple[int, int], str] = {}
    terrain_dict = raw_map.get("terrain")
    if isinstance(terrain_dict, dict):
        for kind, pts in terrain_dict.items():
            if not isinstance(pts, list):
                continue
            for pt in pts:
                if isinstance(pt, list) and len(pt) >= 2:
                    special_map[(int(pt[0]), int(pt[1]))] = str(kind)

    rows = raw_map.get("cells") if isinstance(raw_map.get("cells"), list) else []
    left_gates = [False, False, False, False]
    right_gates = [False, False, False, False]
    grid_cells: list[dict[str, Any]] = []

    for r in range(4):
        line = str(rows[r]) if r < len(rows) else ""
        if len(line) >= 2 and (line[0] == "D" or line[1] == "D"):
            left_gates[r] = True
        if len(line) >= 10 and any(ch == "S" for ch in line[9:12]):
            right_gates[r] = True
        for c in range(7):
            ch = line[c + 2] if (c + 2) < len(line) else "G"
            sp = special_map.get((c, r), "")
            if ch == "X":
                kind = "obstacle"
            elif ch == "H":
                kind = "high"
            elif ch in ("G", "T"):
                kind = "route" if (c, r) in route_set else "sealed"
            else:
                kind = "route"
            grid_cells.append(
                {
                    "col": c,
                    "row": r,
                    "ch": ch,
                    "terrain_kind": kind,
                    "deployable": kind != "obstacle",
                    "special": sp,
                    "special_label": SPECIAL_TERRAIN_LABELS.get(sp, sp),
                }
            )

    return {
        "id": str(raw_map.get("id", "")),
        "name": str(raw_map.get("name", "")),
        "cells": rows,
        "routes": routes,
        "left_gates": left_gates,
        "right_gates": right_gates,
        "grid_cells": grid_cells,
    }


def _pick_subdir_avatars(op_dir: Path) -> tuple[Path | None, Path | None]:
    """从干员子目录挑选普态与精锐态头像文件。"""
    pngs = sorted(p for p in op_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".webp", ".jpg"))
    if not pngs:
        return None, None
    normal = None
    elite = None
    normal_cands = [p for p in pngs if "_2" not in p.stem and "#" not in p.stem]
    elite_cands = [p for p in pngs if p.stem.endswith("_2") and "#" not in p.stem]
    if normal_cands:
        normal = min(normal_cands, key=lambda p: len(p.name))
    else:
        normal = pngs[0]
    if elite_cands:
        elite = min(elite_cands, key=lambda p: len(p.name))
    else:
        elite = normal
    return normal, elite


class LiveCatalog:
    """只读官方游戏档案与双态头像内存白名单。"""

    def __init__(
        self,
        repo_root: Path,
        maps: dict[str, dict[str, Any]],
        operators: dict[str, dict[str, Any]],
        equipment: dict[str, dict[str, Any]],
        covenants: dict[str, dict[str, Any]],
        strategies: dict[str, dict[str, Any]],
        avatars: dict[str, dict[str, Path]],
    ) -> None:
        self.repo_root = repo_root
        self.maps = maps
        self.operators = operators
        self.equipment = equipment
        self.covenants = covenants
        self.strategies = strategies
        self._avatars = avatars
        self.avatar_coverage = {
            "total_operators": len(operators),
            "with_avatar": sum(1 for nm in operators if nm in avatars),
            "with_elite_art": sum(
                1
                for nm in operators
                if nm in avatars and avatars[nm].get("elite") != avatars[nm].get("normal")
            ),
        }

    @classmethod
    def load(cls, repo_root: Path) -> "LiveCatalog":
        """只读加载仓库内的官方 JSON 与本地自包含干员头像库。"""
        data_dir = repo_root / "stronghold_rl_ai" / "data"
        avatar_dir = repo_root / "stronghold_maa" / "data" / "operator_avatars"

        maps: dict[str, dict[str, Any]] = {}
        maps_path = data_dir / "garrison_maps.json"
        if maps_path.is_file():
            raw = json.loads(maps_path.read_text(encoding="utf-8"))
            for entry in raw.get("maps", []):
                parsed = _parse_map_entry(entry)
                if parsed["id"]:
                    maps[parsed["id"]] = parsed

        profiles_by_name: dict[str, dict[str, Any]] = {}
        prof_path = data_dir / "operator_profiles.json"
        if prof_path.is_file():
            raw_prof = json.loads(prof_path.read_text(encoding="utf-8"))
            op_profs = raw_prof.get("operators", {})
            if isinstance(op_profs, dict):
                profiles_by_name = op_profs

        operators: dict[str, dict[str, Any]] = {}
        ops_path = data_dir / "operators.json"
        if ops_path.is_file():
            raw_ops = json.loads(ops_path.read_text(encoding="utf-8"))
            for item in raw_ops.get("operators", []):
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                prof = profiles_by_name.get(name, {})
                pos = str(prof.get("position", ""))
                profession = str(prof.get("profession", ""))
                role = "奶" if profession == "医疗" else ("远" if pos == "远程" else ("近" if pos == "近战" else ""))
                operators[name] = {
                    "name": name,
                    "tier": int(item.get("tier", 1) or 1),
                    "core_covenants": list(item.get("coreCovenants") or []),
                    "additional_covenants": list(item.get("additionalCovenants") or []),
                    "profession": profession,
                    "position": pos,
                    "role": role,
                }

        equipment: dict[str, dict[str, Any]] = {}
        eq_path = data_dir / "equipment.json"
        if eq_path.is_file():
            raw_eq = json.loads(eq_path.read_text(encoding="utf-8"))
            for item in raw_eq.get("equipment", []):
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                equipment[name] = {
                    "name": name,
                    "tier": int(item.get("tier", 1) or 1),
                    "price": int(item.get("price", 1) or 1),
                    "effect": str((item.get("normal") or {}).get("effectDescription", "")),
                    "elite_effect": str((item.get("elite") or {}).get("effectDescription", "")),
                }

        covenants: dict[str, dict[str, Any]] = {}
        cov_path = data_dir / "covenants.json"
        if cov_path.is_file():
            raw_cov = json.loads(cov_path.read_text(encoding="utf-8"))
            for item in raw_cov.get("covenants", []):
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                is_core = str(item.get("bondType", "")).upper() == "SEASON"
                activate_cnt = int(item.get("activateCount", 3 if is_core else 2) or (3 if is_core else 2))
                covenants[name] = {
                    "name": name,
                    "is_core": is_core,
                    "threshold": activate_cnt,
                    "max_threshold": activate_cnt * 2 if is_core else activate_cnt * 2,
                    "color": CORE_FACTION_COLORS.get(name, "#7DA2C8"),
                }

        strategies: dict[str, dict[str, Any]] = {}
        strat_path = data_dir / "strategies.json"
        if strat_path.is_file():
            raw_strat = json.loads(strat_path.read_text(encoding="utf-8"))
            for item in raw_strat.get("strategies", []):
                sid = str(item.get("id", "")).strip()
                if not sid:
                    continue
                strategies[sid] = {
                    "id": sid,
                    "name": str(item.get("name", sid)),
                    "initiator": str(item.get("initiator", "")),
                    "description": str(item.get("description", "")),
                    "initial_hp": int(item.get("initialHp", 25) or 25),
                }

        avatars: dict[str, dict[str, Path]] = {}
        if avatar_dir.is_dir():
            base = avatar_dir.resolve()
            # 预先索引所有已登记干员，绝不依赖未过滤路径拼接
            for name in operators:
                if any(ch in name for ch in ("/", "\\", ":", "\x00")) or ".." in name:
                    continue
                flat = base / f"{name}.png"
                sub = base / name
                normal_p: Path | None = flat if flat.is_file() else None
                elite_p: Path | None = None
                if sub.is_dir():
                    sn, se = _pick_subdir_avatars(sub)
                    if normal_p is None:
                        normal_p = sn
                    elite_p = se
                if normal_p is not None:
                    avatars[name] = {
                        "normal": normal_p.resolve(),
                        "elite": (elite_p or normal_p).resolve(),
                    }

        return cls(
            repo_root=repo_root,
            maps=maps,
            operators=operators,
            equipment=equipment,
            covenants=covenants,
            strategies=strategies,
            avatars=avatars,
        )

    def read_avatar(self, name: str, elite: bool = False) -> tuple[bytes, str] | None:
        """仅按内存白名单返回干员头像字节流与 MIME 类型。"""
        nm = str(name or "").strip()
        if not nm or nm not in self._avatars:
            return None
        entry = self._avatars[nm]
        target = entry["elite"] if elite else entry["normal"]
        try:
            raw = target.read_bytes()
        except OSError:
            return None
        mime, _ = mimetypes.guess_type(target.name)
        return raw, mime or "image/png"

    def lookup_card_meta(self, name: str) -> dict[str, Any]:
        """查询商店/整备卡片是干员还是装备，并附带阶位、盟约与职业元数据。"""
        nm = str(name or "").strip()
        if nm in self.operators:
            op = self.operators[nm]
            return {
                "kind": "operator",
                "tier": op["tier"],
                "role": op["role"],
                "profession": op["profession"],
                "core_covenants": op["core_covenants"],
                "additional_covenants": op["additional_covenants"],
                "has_avatar": nm in self._avatars,
            }
        if nm in self.equipment:
            eq = self.equipment[nm]
            return {
                "kind": "equipment",
                "tier": eq["tier"],
                "role": "装",
                "profession": "装备",
                "core_covenants": [],
                "additional_covenants": [],
                "effect": eq["effect"],
                "has_avatar": False,
            }
        return {
            "kind": "unknown",
            "tier": 1,
            "role": "",
            "profession": "",
            "core_covenants": [],
            "additional_covenants": [],
            "has_avatar": nm in self._avatars,
        }

    def compute_covenants(
        self,
        board_units: list[dict[str, Any]],
        layers: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        """根据当前场上干员列表去重统计各核心/辅助盟约激活状态。"""
        seen_ops: set[str] = set()
        counts: dict[str, int] = {}
        for unit in board_units:
            nm = str(unit.get("name", "")).strip()
            if not nm or nm in seen_ops:
                continue
            seen_ops.add(nm)
            op = self.operators.get(nm)
            if not op:
                continue
            for cov in op["core_covenants"]:
                counts[cov] = counts.get(cov, 0) + 1
            for cov in op["additional_covenants"]:
                counts[cov] = counts.get(cov, 0) + 1

        layers = layers or {}
        all_names = set(counts.keys()) | set(layers.keys())
        result: list[dict[str, Any]] = []
        for cov_name in all_names:
            meta = self.covenants.get(
                cov_name,
                {"name": cov_name, "is_core": cov_name in CORE_FACTION_COLORS, "threshold": 3, "color": "#7DA2C8"},
            )
            cnt = counts.get(cov_name, 0)
            thr = int(meta["threshold"])
            stage = 0
            if thr > 0:
                if cnt >= thr * 2:
                    stage = 2
                elif cnt >= thr:
                    stage = 1
            result.append(
                {
                    "name": cov_name,
                    "count": cnt,
                    "threshold": thr,
                    "stage": stage,
                    "layers": int(layers.get(cov_name, 0) or 0),
                    "is_core": bool(meta["is_core"]),
                    "color": meta["color"],
                }
            )
        result.sort(key=lambda x: (-int(x["is_core"]), -x["stage"], -x["count"], -x["layers"], x["name"]))
        return result

    def export_client_meta(self) -> dict[str, Any]:
        """导出供前端初始化使用的轻量官方字典。"""
        return {
            "maps": self.maps,
            "covenants": self.covenants,
            "strategies": self.strategies,
            "operators": {
                nm: {
                    "tier": op["tier"],
                    "role": op["role"],
                    "profession": op["profession"],
                    "core_covenants": op["core_covenants"],
                    "additional_covenants": op["additional_covenants"],
                    "has_avatar": nm in self._avatars,
                }
                for nm, op in self.operators.items()
            },
            "equipment": {
                nm: {
                    "tier": eq["tier"],
                    "price": eq["price"],
                    "effect": eq["effect"],
                }
                for nm, eq in self.equipment.items()
            },
            "avatar_coverage": self.avatar_coverage,
        }
