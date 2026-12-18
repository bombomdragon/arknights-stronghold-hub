"""QA Trace 实机截图轨迹包（history.jsonl + *_memory.json + *_frame.png）与 ai_memory_state.json 加载融合。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .catalog import LiveCatalog


def _trace_time_to_sec(tag: str) -> float:
    """将形如 '230633_517' 或 '23:06:33.517' 的时间标签换算为当天秒数。"""
    s = str(tag or "").strip()
    if "_" in s:
        hms, ms = s.split("_", 1)
        if len(hms) == 6 and hms.isdigit():
            h, m, sec = int(hms[0:2]), int(hms[2:4]), int(hms[4:6])
            frac = int(ms) / 1000.0 if ms.isdigit() else 0.0
            return h * 3600 + m * 60 + sec + frac
    if ":" in s:
        parts = s.split(":")
        if len(parts) == 3:
            try:
                return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            except ValueError:
                return 0.0
    return 0.0


def _fmt_trace_ts(tag: str) -> str:
    s = str(tag or "").strip()
    if "_" in s:
        hms, ms = s.split("_", 1)
        if len(hms) == 6 and hms.isdigit():
            return f"{hms[0:2]}:{hms[2:4]}:{hms[4:6]}.{ms[:3]}"
    return s


def _memory_dict_to_state(mem: dict[str, Any], catalog: LiveCatalog) -> dict[str, Any]:
    """将 ai_memory_state.json / *_memory.json 标准化为前端统一 state 结构。"""
    match = mem.get("match") if isinstance(mem.get("match"), dict) else {}
    ocr = mem.get("ocr") if isinstance(mem.get("ocr"), dict) else {}
    board_obj = mem.get("board") if isinstance(mem.get("board"), dict) else {}
    shadow = mem.get("shadow") if isinstance(mem.get("shadow"), dict) else {}

    board_units: list[dict[str, Any]] = []
    for cell in board_obj.get("cells") or []:
        if not isinstance(cell, dict):
            continue
        if not cell.get("live_occupied"):
            continue
        nm = str(cell.get("live_unit") or cell.get("name") or "").strip()
        if not nm:
            nm = "未查名干员"
        meta = catalog.lookup_card_meta(nm)
        board_units.append(
            {
                "col": int(cell.get("col", 0)),
                "row": int(cell.get("row", 0)),
                "name": nm,
                "elite": bool(cell.get("elite", False)),
                "facing": str(cell.get("facing") or "right"),
                "tier": int(cell.get("live_tier") or meta["tier"]),
                "role": str(cell.get("live_role") or meta["role"]),
                "profession": meta["profession"],
                "core_covenants": meta["core_covenants"],
                "equips": list(cell.get("equips") or []),
                "verify_status": str(cell.get("inspect_status") or "confirmed"),
                "source": str(cell.get("source") or "memory"),
            }
        )

    bench_units: list[dict[str, Any]] = []
    for b in mem.get("bench_slots") or []:
        if not isinstance(b, dict) or not b.get("occupied"):
            continue
        nm = str(b.get("tracked_name") or b.get("name") or "").strip() or f"整备#{b.get('slot', 0)}"
        meta = catalog.lookup_card_meta(nm)
        bench_units.append(
            {
                "slot": int(b.get("slot", 0)),
                "name": nm,
                "elite": bool(b.get("elite", False)),
                "tier": int(b.get("tier") or meta["tier"]),
                "role": str(b.get("role") or meta["role"]),
                "core_covenants": meta["core_covenants"],
                "kind": meta["kind"],
            }
        )

    shop_cards: list[dict[str, Any]] = []
    for item in mem.get("shop") or []:
        if not isinstance(item, dict):
            continue
        nm = str(item.get("name") or item.get("synced_name") or "").strip()
        meta = catalog.lookup_card_meta(nm) if nm else {"kind": "empty", "tier": 0, "role": "", "core_covenants": []}
        shop_cards.append(
            {
                "slot": int(item.get("slot", len(shop_cards))),
                "name": nm,
                "price": item.get("cost") if item.get("cost") is not None else item.get("synced_price"),
                "kind": str(item.get("kind") or meta["kind"]) if nm else "empty",
                "tier": int(item.get("synced_tier") or meta["tier"]),
                "role": meta["role"],
                "core_covenants": list(item.get("covenants") or meta["core_covenants"]),
                "bought": bool(item.get("bought", not nm)),
                "highlighted": False,
            }
        )
    while len(shop_cards) < 6:
        shop_cards.append(
            {"slot": len(shop_cards), "name": "", "price": None, "kind": "empty", "tier": 0, "role": "", "core_covenants": [], "bought": True, "highlighted": False}
        )

    layers = match.get("layers") if isinstance(match.get("layers"), dict) else {}
    shadow_covs = shadow.get("covenants") if isinstance(shadow.get("covenants"), list) else []
    if shadow_covs:
        covenants = []
        for sc in shadow_covs:
            nm = str(sc.get("name", ""))
            cm = catalog.covenants.get(nm, {})
            covenants.append(
                {
                    "name": nm,
                    "count": int(sc.get("count", 0) or 0),
                    "threshold": int(sc.get("threshold", cm.get("threshold", 3)) or 3),
                    "stage": int(sc.get("stage", 0) or 0),
                    "layers": int(sc.get("layers", layers.get(nm, 0)) or 0),
                    "is_core": bool(sc.get("is_core", cm.get("is_core", False))),
                    "color": cm.get("color", "#7DA2C8"),
                }
            )
    else:
        covenants = catalog.compute_covenants(board_units, layers)

    map_id = str(match.get("map_id") or "")
    map_name = str(match.get("map_name") or (catalog.maps.get(map_id, {}).get("name", "") if map_id else ""))
    strat_id = str(match.get("strategy_id") or "")
    strat_name = str(match.get("strategy_name") or (catalog.strategies.get(strat_id, {}).get("name", "") if strat_id else ""))

    return {
        "map_id": map_id,
        "map_name": map_name,
        "map_locked": bool(match.get("map_locked", bool(map_id))),
        "strategy_id": strat_id,
        "strategy_name": strat_name,
        "posture": str(match.get("posture") or "blue_turtle"),
        "round": ocr.get("round") if ocr.get("round") is not None else shadow.get("round", 1),
        "money": ocr.get("money"),
        "level": ocr.get("level"),
        "upgrade_cost": ocr.get("upgrade_cost"),
        "hp": ocr.get("hp"),
        "promo_active": bool(ocr.get("in_promo_pick", False)),
        "hand_full": bool(ocr.get("hand_full", False)),
        "frozen": bool(ocr.get("frozen", False)),
        "remaining_deploy": ocr.get("remaining_deploy"),
        "phase": str(mem.get("phase") or ocr.get("phase") or ""),
        "updated_at": str(mem.get("updated_at") or ""),
        "engine": str(match.get("engine") or ""),
        "decision": mem.get("decision") if isinstance(mem.get("decision"), dict) else None,
        "last_reward": match.get("last_reward") if isinstance(match.get("last_reward"), dict) else None,
        "board": board_units,
        "bench": bench_units,
        "shop": shop_cards[:6],
        "covenants": covenants,
    }


def normalize_memory_snapshot(raw_json_text: str, catalog: LiveCatalog) -> dict[str, Any] | None:
    """解析单个 ai_memory_state.json 文本为标准状态对象。"""
    try:
        mem = json.loads(raw_json_text)
    except (ValueError, TypeError):
        return None
    if not isinstance(mem, dict):
        return None
    return _memory_dict_to_state(mem, catalog)


def _classify_trace_phase(phase: str) -> tuple[str, str, str, bool]:
    if phase.startswith("已发送:"):
        return "decision", "trace_action", "ok", ("升级" in phase or "买商店" in phase)
    if phase.startswith("采购决策"):
        return "decision", "trace_step", "info", False
    if "部署完成" in phase:
        return "deploy", "trace_deploy_done", "ok", True
    if "准备部署" in phase:
        return "deploy", "trace_deploy_prep", "info", False
    if "自动选奖" in phase:
        return "decision", "reward_pick", "highlight", True
    if "发现休整期" in phase:
        return "vision", "rest_detected", "ok", False
    if "准备就绪" in phase:
        return "deploy", "ready_check", "info", False
    if "画面自检" in phase:
        return "vision", "self_check", "info", False
    return "combat", "trace_wait", "info", False


def load_trace_bundle(
    qa_dir: Path,
    catalog: LiveCatalog,
    frame_registry: dict[str, Path],
) -> dict[str, Any] | None:
    """加载 QA_*/trace 目录的实机截图与每步内存快照，构建高保真图文同步会话。"""
    trace_dir = qa_dir / "trace"
    hist_path = trace_dir / "history.jsonl"
    if not hist_path.is_file():
        return None

    entries: list[dict[str, Any]] = []
    for line_no, raw in enumerate(hist_path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict):
            obj["_line_no"] = line_no
            entries.append(obj)
    if not entries:
        return None

    # 注册该目录全部实机截图到白名单并按时间戳排序
    bundle_tag = qa_dir.name
    frame_list: list[tuple[float, str, str]] = []
    for png in sorted(trace_dir.glob("*_frame.png")):
        stem_tag = png.name.replace("_frame.png", "")
        key = f"trace::{bundle_tag}::{png.name}"
        frame_registry[key] = png.resolve()
        frame_list.append((_trace_time_to_sec(stem_tag), key, stem_tag))

    def _match_nearest_frame(sec: float) -> tuple[str | None, bool]:
        if not frame_list:
            return None, False
        best_key = None
        best_diff = 1e9
        for fsec, fkey, _ in frame_list:
            diff = abs(fsec - sec)
            if diff < best_diff:
                best_diff = diff
                best_key = fkey
        exact = best_diff <= 1.2
        return (best_key if best_diff <= 45.0 else None), exact

    events: list[dict[str, Any]] = []
    decision_series: list[dict[str, Any]] = []
    round_buckets: dict[int, dict[str, Any]] = {}
    raw_lines: list[dict[str, Any]] = []

    t0 = _trace_time_to_sec(entries[0].get("time", ""))
    last_state: dict[str, Any] | None = None
    last_sig: tuple[Any, ...] | None = None
    last_round_valid = 1
    max_round = 1
    engine_label = ""
    map_id = ""
    map_name = ""
    strategy_id = ""
    strategy_name = ""
    total_steps = 0
    total_buys = 0
    total_deploys = 0
    highlight_count = 0

    for entry in entries:
        tag = str(entry.get("time", ""))
        sec = _trace_time_to_sec(tag)
        phase = str(entry.get("phase", ""))
        mem_path = trace_dir / f"{tag}_memory.json"
        if mem_path.is_file():
            try:
                mem_dict = json.loads(mem_path.read_text(encoding="utf-8"))
                state = _memory_dict_to_state(mem_dict, catalog)
                last_state = state
            except ValueError:
                state = last_state
        else:
            state = last_state

        if state is None:
            continue

        # 纠偏等待期偶发 OCR 回合毛刺（如 R1 战斗中短暂读成 R11/R14）
        rnd = entry.get("round")
        if phase == "等待休整期" and isinstance(rnd, int) and rnd > last_round_valid + 2:
            rnd = last_round_valid
        elif isinstance(rnd, int) and 1 <= rnd <= 15:
            last_round_valid = rnd
        else:
            rnd = last_round_valid
        state = dict(state)
        state["round"] = rnd
        if state.get("map_id"):
            map_id = state["map_id"]
            map_name = state.get("map_name", "")
        if state.get("strategy_id"):
            strategy_id = state["strategy_id"]
            strategy_name = state.get("strategy_name", "")
        if state.get("engine"):
            engine_label = state["engine"]
        max_round = max(max_round, rnd)

        frame_key, is_exact_frame = _match_nearest_frame(sec)
        raw_lines.append(
            {
                "line_no": entry["_line_no"],
                "ts": _fmt_trace_ts(tag),
                "level": "ok" if phase.startswith("已发送:") else "info",
                "msg": f"[{phase}] R{rnd} 钱={entry.get('money')} 本={entry.get('level')} 血={entry.get('hp')} 场上={entry.get('live')} 整备={entry.get('bench')}",
            }
        )

        # 去重连续完全相同的等待休整期（保留带实机原图的帧）
        sig = (phase, rnd, entry.get("money"), entry.get("level"), entry.get("hp"), entry.get("live"), tuple(entry.get("bench") or []))
        if phase == "等待休整期" and sig == last_sig and not is_exact_frame:
            continue
        last_sig = sig

        cat_name, kind, sev, is_hl = _classify_trace_phase(phase)
        if is_hl:
            highlight_count += 1
        if phase.startswith("采购决策"):
            total_steps += 1
        if "买商店" in phase:
            total_buys += 1
        if "部署完成" in phase:
            total_deploys += 1

        if rnd not in round_buckets:
            round_buckets[rnd] = {
                "round": rnd,
                "steps": 0,
                "buys": 0,
                "refreshes": 0,
                "upgrades": 0,
                "deploys": 0,
                "swaps": 0,
                "elites": 0,
                "equips": 0,
                "recoveries": 0,
                "avg_ocr_s": None,
                "avg_infer_ms": None,
                "end_money": state.get("money"),
                "end_level": state.get("level"),
                "end_v": None,
                "combat_duration_s": None,
                "kills_text": "",
            }
        rb = round_buckets[rnd]
        if phase.startswith("采购决策"):
            rb["steps"] += 1
        if "买商店" in phase:
            rb["buys"] += 1
        if "部署完成" in phase:
            rb["deploys"] += 1
        rb["end_money"] = state.get("money")
        rb["end_level"] = state.get("level")

        ev_idx = len(events)
        title = f"R{rnd} {phase}"
        if is_exact_frame:
            title += " · 实机截图帧"
        detail = (
            f"资金 {state.get('money')} 金 · {state.get('level')} 本 · 生命 {state.get('hp')} · "
            f"场上 {len(state.get('board', []))} 人 · 整备 {len(state.get('bench', []))} 人"
        )
        events.append(
            {
                "idx": ev_idx,
                "ts": _fmt_trace_ts(tag),
                "elapsed_s": round(max(0.0, sec - t0), 2),
                "round": rnd,
                "category": cat_name,
                "kind": kind,
                "severity": sev,
                "is_highlight": is_hl or is_exact_frame,
                "title": title,
                "detail": detail,
                "line_start": entry["_line_no"],
                "line_end": entry["_line_no"],
                "metrics": {
                    "money": state.get("money"),
                    "level": state.get("level"),
                    "hp": state.get("hp"),
                    "exact_frame": is_exact_frame,
                },
                "focus_cells": [],
                "focus_shop_slot": None,
                "focus_bench_slot": None,
                "frame_key": frame_key,
                "frame_exact": is_exact_frame,
                "state": state,
            }
        )
        if phase.startswith("采购决策") or phase.startswith("已发送:"):
            decision_series.append(
                {
                    "event_idx": ev_idx,
                    "step_seq": len(decision_series) + 1,
                    "round": rnd,
                    "money": state.get("money"),
                    "level": state.get("level"),
                    "v": None,
                    "total_s": None,
                    "ocr_s": None,
                    "infer_ms": None,
                    "ocr_calls": None,
                    "action_kind": "buy" if "买商店" in phase else "other",
                }
            )

    if not events:
        return None

    r_min = min(round_buckets.keys()) if round_buckets else 1
    r_max = max(round_buckets.keys()) if round_buckets else max_round
    duration_s = round(max(0.0, _trace_time_to_sec(entries[-1].get("time", "")) - t0), 1)
    return {
        "session_id": f"trace::{bundle_tag}",
        "source_id": f"trace::{bundle_tag}",
        "source_name": f"{bundle_tag}/trace（实机截图轨迹）",
        "title": f"实机截图轨迹 · {bundle_tag} · {map_id.upper()} {map_name} · R{r_min}–R{r_max}".strip(),
        "is_featured": True,
        "has_frames": len(frame_list) > 0,
        "frame_count": len(frame_list),
        "start_ts": events[0]["ts"],
        "end_ts": events[-1]["ts"],
        "line_start": 1,
        "line_end": len(entries),
        "mode": "trace_bundle",
        "device_channel": "adb",
        "device_name": "MuMu12 实机录档",
        "device_addr": "",
        "ai_label": engine_label or "ONNX V8 实机录档",
        "engine_label": engine_label,
        "map_id": map_id,
        "map_name": map_name,
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "kpis": {
            "max_round": r_max,
            "total_steps": total_steps,
            "total_buys": total_buys,
            "total_refreshes": 0,
            "total_upgrades": 0,
            "total_deploys": total_deploys,
            "total_swaps": 0,
            "total_elites": sum(1 for u in events[-1]["state"]["board"] if u.get("elite")),
            "total_equips": sum(len(u.get("equips") or []) for u in events[-1]["state"]["board"]),
            "verify_total": 0,
            "verify_consistent": 0,
            "verify_corrected": 0,
            "verify_accuracy_pct": None,
            "avg_infer_ms": None,
            "p95_infer_ms": None,
            "avg_ocr_s": None,
            "total_recoveries": 0,
            "total_safety_pauses": 0,
            "duration_s": duration_s,
            "outcome": f"含 {len(frame_list)} 张实机截图帧",
            "highlight_count": highlight_count,
        },
        "decision_series": decision_series,
        "round_summary": [round_buckets[k] for k in sorted(round_buckets.keys())],
        "events": events,
        "raw_lines": raw_lines,
    }
