"""候选阵容与站位评估器（吸纳 ArkHarness lineupRequest 思路，结合 AlphaArk placement-scorer 实测打分）。

供 MCP Server (`stronghold_evaluate_lineup`) 与 Web HTTP API (`POST /api/lineup/evaluate`) 调用：
- 校验每套候选站位在指定地图上的格位合法性（高台/地面/封锁格/重格）；
- 调用本地 AlphaArk `placement-scorer-v0.1.0` 对所有候选站位进行毫秒级批量神经网络打分；
- 可选自动生成 AlphaArk `placement-v0.1.0` 基线方案一起横向对比；
- 返回盟约激活、路线覆盖格数、前排阻挡/医疗位体检与综合排序建议。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

_MAA_ROOT = Path(__file__).resolve().parents[1]
_HUB_ROOT = _MAA_ROOT.parent
_RL_ROOT = _HUB_ROOT / "stronghold_rl_ai"
for _p in (_HUB_ROOT, _MAA_ROOT, _RL_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stronghold_rl_ai.combat_sim import (
    CombatUnitSpec,
    FACINGS,
    can_place_unit_on_tile,
    compute_attack_cells,
)
from stronghold_rl_ai.env import StrongholdRLEnv, UnitInst

from agent.alpha_ark_brain import AlphaArkPlacer

_CACHED_ENV: StrongholdRLEnv | None = None
_CACHED_PLACER: AlphaArkPlacer | None = None


def _get_eval_runtime() -> tuple[StrongholdRLEnv, AlphaArkPlacer | None]:
    global _CACHED_ENV, _CACHED_PLACER
    if _CACHED_ENV is None:
        _CACHED_ENV = StrongholdRLEnv()
    if _CACHED_PLACER is None:
        try:
            _CACHED_PLACER = AlphaArkPlacer()
        except Exception:
            _CACHED_PLACER = None
    return _CACHED_ENV, _CACHED_PLACER


def _norm_facing(val: Any) -> str:
    s = str(val or "right").strip().lower()
    alias = {"r": "right", "l": "left", "u": "up", "d": "down", "右": "right", "左": "left", "上": "up", "下": "down"}
    s = alias.get(s, s)
    return s if s in FACINGS else "right"


def evaluate_lineup_plans(payload: dict[str, Any]) -> dict[str, Any]:
    """评估一组候选站位方案并按合法性与 AlphaArk 神经网络得分排序。"""
    t0 = time.perf_counter()
    env, placer = _get_eval_runtime()
    catalog = env.catalog

    map_id = str(payload.get("map_id") or "m06").strip()
    if map_id not in catalog.maps:
        return {"ok": False, "error": f"未知地图 ID: {map_id}", "available_maps": sorted(catalog.maps.keys())}
    map_data = catalog.maps[map_id]

    round_num = max(1, min(15, int(payload.get("round_num") or payload.get("round") or 6)))
    hp = max(1, int(payload.get("hp") or 25))
    level = max(1, min(6, int(payload.get("level") or min(6, max(1, (round_num + 1) // 2)))))
    strategy_id = str(payload.get("strategy_id") or "band_amedic").strip()
    include_baseline = bool(payload.get("include_alpha_ark_baseline", True))

    # 解析阵容干员列表（支持 ["霜叶", ...] 或 [{"name": "霜叶", "elite": true, ...}]）
    raw_units = payload.get("units") or payload.get("board") or []
    raw_plans = payload.get("plans") or []

    # 若调用方只传了 plans 未单传 units，则从首套方案自动反推出场干员列表
    if not raw_units and raw_plans:
        first_pls = raw_plans[0].get("placements") if isinstance(raw_plans[0], dict) else []
        raw_units = [{"name": p.get("name"), "elite": bool(p.get("elite", False))} for p in (first_pls or []) if isinstance(p, dict) and p.get("name")]

    env.reset(seed=0)
    env.round_num = round_num
    env.hp = hp
    env.level = level
    env.strategy_id = strategy_id
    env.map_data = map_data
    env.board = []
    env.bench = []

    specs: list[CombatUnitSpec] = []
    unknown_units: list[str] = []
    for item in raw_units:
        if isinstance(item, str):
            nm, elite = item.strip(), False
        elif isinstance(item, dict):
            nm = str(item.get("name") or "").strip()
            elite = bool(item.get("elite", False))
        else:
            continue
        if not nm:
            continue
        op = catalog.operators.get(nm)
        if op is None:
            unknown_units.append(nm)
            continue
        u = UnitInst(spec=op, elite=elite)
        env.board.append(u)
        specs.append(u.to_combat_spec())

    if not specs:
        return {
            "ok": False,
            "error": "未提供有效干员（units/board 为空或名称均不在干员库内）",
            "unknown_units": unknown_units,
        }

    # 阵容基础体检（盟约、医疗、前排/高台）
    cov_counts = env._covenant_counts()
    active_covs = [
        {"name": c, "count": int(cnt)}
        for c, cnt in sorted(cov_counts.items(), key=lambda x: (-x[1], x[0]))
        if cnt > 0
    ]
    medics = [u.spec.name for u in env.board if u.spec.profession == "医疗" or u.spec.is_healer]
    frontline = [s.name for s in specs if s.is_melee]
    ranged = [s.name for s in specs if not s.is_melee]
    roster_warnings: list[str] = []
    if round_num >= 8 and not medics:
        roster_warnings.append("R8+ 阵容缺少医疗干员，建议尽快补充治疗位。")
    if round_num >= 4 and len(frontline) < 2:
        roster_warnings.append("近战阻挡位不足 2 人，防线存在漏怪风险。")

    # 整理候选站位列表
    candidate_records: list[dict[str, Any]] = []
    for idx_p, p_obj in enumerate(raw_plans):
        if not isinstance(p_obj, dict):
            continue
        label = str(p_obj.get("label") or f"plan_{idx_p + 1}").strip()
        pls = p_obj.get("placements") or []
        if isinstance(pls, list):
            candidate_records.append({"label": label, "source": "candidate", "placements": pls})

    # 可选生成 AlphaArk 基线方案参与对比
    if include_baseline and placer is not None:
        try:
            aa_placed, aa_note = placer.plan_deployment(env, specs, sample_k=8, seed=42)
            candidate_records.append(
                {
                    "label": "alpha_ark_baseline",
                    "source": "alpha_ark",
                    "note": aa_note,
                    "placements": [
                        {"name": pu.unit.name, "col": int(pu.col), "row": int(pu.row), "facing": str(pu.facing)}
                        for pu in aa_placed
                    ],
                }
            )
        except Exception as exc:
            roster_warnings.append(f"AlphaArk 基线生成失败: {exc}")

    # 校验每一套候选站位并映射为 spec index -> (col, row, facing)
    route_cells = {
        (gc, gr)
        for (gc, gr), t in map_data.tiles.items()
        if not t.is_high and not t.is_sealed_ground
    }

    layouts_for_scorer: list[dict[int, tuple[int, int, str]]] = []
    evaluated: list[dict[str, Any]] = []

    for rec in candidate_records:
        # 按名称顺序匹配同名多张干员
        name_queues: dict[str, list[int]] = {}
        for si, sp in enumerate(specs):
            name_queues.setdefault(sp.name, []).append(si)

        used_cells: dict[tuple[int, int], str] = {}
        lay_map: dict[int, tuple[int, int, str]] = {}
        errors: list[str] = []
        clean_placements: list[dict[str, Any]] = []
        covered_route: set[tuple[int, int]] = set()
        high_ranged = 0
        route_blockers = 0

        for item in rec["placements"]:
            if not isinstance(item, dict):
                continue
            nm = str(item.get("name") or "").strip()
            q = name_queues.get(nm)
            if not q:
                errors.append(f"干员「{nm}」不在本次阵容列表内或重复超出")
                continue
            si = q.pop(0)
            sp = specs[si]
            try:
                col = int(item["col"])
                row = int(item["row"])
            except Exception:
                errors.append(f"干员「{nm}」坐标非法: {item}")
                continue
            fac = _norm_facing(item.get("facing"))
            tile = map_data.tiles.get((col, row))
            if tile is None:
                errors.append(f"「{nm}」@({col},{row}) 不可部署或越界")
                continue
            if not can_place_unit_on_tile(sp, tile):
                errors.append(f"「{nm}」({'近战' if sp.is_melee else '远程'}) 无法部署在 ({col},{row})({'高台' if tile.is_high else '地面'})")
                continue
            if (col, row) in used_cells:
                errors.append(f"格位 ({col},{row}) 冲突：「{used_cells[(col, row)]}」与「{nm}」重叠")
                continue
            used_cells[(col, row)] = nm
            lay_map[si] = (col, row, fac)
            clean_placements.append({"name": nm, "col": col, "row": row, "facing": fac})
            atk = compute_attack_cells(col, row, sp.range_offsets, fac)
            covered_route.update(atk & route_cells)
            if tile.is_high and not sp.is_melee:
                high_ranged += 1
            if (not tile.is_high) and (not tile.is_sealed_ground) and sp.is_melee:
                route_blockers += 1

        unplaced = [specs[si].name for si in range(len(specs)) if si not in lay_map]
        if unplaced:
            errors.append(f"未安排落位: {', '.join(unplaced)}")

        layouts_for_scorer.append(lay_map)
        evaluated.append(
            {
                "label": rec["label"],
                "source": rec["source"],
                "valid": len(errors) == 0,
                "errors": errors,
                "placed_count": len(lay_map),
                "route_cells_covered": len(covered_route),
                "route_coverage_ratio": round(len(covered_route) / max(1, len(route_cells)), 3),
                "high_ground_ranged": high_ranged,
                "route_blockers": route_blockers,
                "neural_score": None,
                "placements": clean_placements,
            }
        )

    # 一次性批量跑 AlphaArk placement-scorer-v0.1.0 神经网络打分
    if placer is not None and layouts_for_scorer:
        scores = placer.score_layouts(env, specs, layouts_for_scorer)
        for ev, sc in zip(evaluated, scores):
            ev["neural_score"] = round(float(sc), 4)

    evaluated.sort(
        key=lambda x: (
            1 if x["valid"] else 0,
            x["neural_score"] if x["neural_score"] is not None else -1e9,
            x["route_cells_covered"],
        ),
        reverse=True,
    )
    best = evaluated[0] if evaluated else None
    ms = round((time.perf_counter() - t0) * 1000.0, 1)

    lines = [
        f"【站位评估完成 | {ms}ms】地图={map_id}({map_data.name}) | R{round_num} | 干员={len(specs)}人",
    ]
    for rank, ev in enumerate(evaluated, 1):
        status = "合法" if ev["valid"] else f"非法({len(ev['errors'])}项)"
        lines.append(
            f"  #{rank} {ev['label']} [{status}] | 神经分={ev['neural_score']} | 路线覆盖={ev['route_cells_covered']}/{len(route_cells)}({int(ev['route_coverage_ratio']*100)}%) | 高台远={ev['high_ground_ranged']} 地面挡={ev['route_blockers']}"
        )
    for w in roster_warnings:
        lines.append(f"  ⚠ {w}")

    return {
        "ok": True,
        "elapsed_ms": ms,
        "map_id": map_id,
        "map_name": map_data.name,
        "round": round_num,
        "scorer_enabled": placer is not None and placer.scorer is not None,
        "unknown_units": unknown_units,
        "roster_summary": {
            "count": len(specs),
            "frontline": frontline,
            "ranged": ranged,
            "medics": medics,
            "covenants": active_covs[:8],
            "warnings": roster_warnings,
        },
        "best_label": best["label"] if best else None,
        "ranked_plans": evaluated,
        "summary_text": "\n".join(lines),
    }
