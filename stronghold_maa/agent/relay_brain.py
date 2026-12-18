"""Antigravity / 外部指挥官实时接力大脑 (`relay` 模式)。

工作流：
1. 每当休整期需要新一轮决策（队列为空、换回合、进入晋升三选一或商店刷新变化），
   `RelayStrongholdBrain` 将当前完整结构化局面 + 合法动作编号表 + 可选 AlphaArk 参考估值
   原子写入 `debug/relay_state.json`（`status="waiting_plan"`，带唯一 `request_id`），
   Web UI 通过 `GET /api/relay/state` 实时暴露给外部指挥官（Antigravity 或人工脚本）。
2. 外部指挥官通过 `POST /api/relay/plan` 写入多步宏动作计划（`debug/relay_plan.json`），
   可同时指定本回合摆位方式（`placement_engine`: `"alpha_ark"` / `"tactical"` / `"custom"`）
   及自定义精确落位 `placements`。
3. `RelayStrongholdBrain` 毫秒级读取计划并入队，后续合法步骤 0ms 弹出交给 MaaFramework 高速执行。
4. 若超时未收到指令或收到 `auto_fallback: true`，无缝降级至本地兜底决策，绝不死锁。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

_AGENT_DIR = Path(__file__).resolve().parent
_MAA_ROOT = _AGENT_DIR.parent
_HUB_ROOT = _MAA_ROOT.parent
_RL_DIR = _HUB_ROOT / "stronghold_rl_ai"
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from agent.llm_brain import build_state_prompt, describe_legal_actions  # noqa: E402
from agent.runtime import debug_dir  # noqa: E402
from env import (  # noqa: E402
    ACT_END_BALANCED,
    ACT_END_FRONTPUSH,
    ACT_END_TURTLE,
    ACT_REFRESH,
    ACT_UPGRADE,
    StrongholdRLEnv,
)

RELAY_STATE_NAME = "relay_state.json"
RELAY_PLAN_NAME = "relay_plan.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def relay_paths(root: Path | None = None) -> tuple[Path, Path]:
    d = debug_dir(root or _MAA_ROOT)
    return d / RELAY_STATE_NAME, d / RELAY_PLAN_NAME


def read_relay_state(root: Path | None = None) -> dict[str, Any]:
    state_path, _ = relay_paths(root)
    data = _read_json_safe(state_path)
    if data is None:
        return {"ok": True, "status": "idle", "request_id": None, "state": None, "legal_actions": []}
    return {"ok": True, **data}


def submit_relay_plan(payload: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """供 Web UI `POST /api/relay/plan` 或命令行调用，下发宏决策与可选摆位。"""
    state_path, plan_path = relay_paths(root)
    cur_state = _read_json_safe(state_path) or {}
    req_id = str(payload.get("request_id") or "").strip()
    if not req_id or req_id == "latest":
        req_id = str(cur_state.get("request_id") or "").strip()
    if not req_id:
        return {"ok": False, "error": "当前没有等待决策的 relay 请求（请先启动 --brain relay）"}

    plan_in = payload.get("plan")
    steps: list[dict[str, Any]] = []
    if isinstance(plan_in, list):
        for item in plan_in[:12]:
            if isinstance(item, int):
                steps.append({"action": int(item), "reason": "指挥官决策"})
            elif isinstance(item, dict) and "action" in item:
                steps.append({
                    "action": int(item["action"]),
                    "reason": str(item.get("reason") or "指挥官决策").strip()[:80],
                })
    elif isinstance(payload.get("action"), int):
        steps.append({
            "action": int(payload["action"]),
            "reason": str(payload.get("reason") or "指挥官决策").strip()[:80],
        })

    auto_fb = bool(payload.get("auto_fallback", False))
    if not steps and not auto_fb:
        return {"ok": False, "error": "plan 不能为空（除非指定 auto_fallback=true）"}

    placement_engine = str(payload.get("placement_engine") or "alpha_ark").strip().lower()
    if placement_engine not in ("alpha_ark", "tactical", "custom"):
        placement_engine = "alpha_ark"

    placements_clean: list[dict[str, Any]] = []
    raw_pl = payload.get("placements")
    if isinstance(raw_pl, list):
        for p in raw_pl:
            if not isinstance(p, dict):
                continue
            nm = str(p.get("name") or "").strip()
            if not nm:
                continue
            try:
                col = int(p["col"])
                row = int(p["row"])
            except Exception:
                continue
            facing = str(p.get("facing") or "right").strip().lower()
            if facing not in ("right", "left", "up", "down"):
                facing = "right"
            placements_clean.append({"name": nm, "col": col, "row": row, "facing": facing})

    doc = {
        "request_id": req_id,
        "submitted_at": time.time(),
        "strategy_note": str(payload.get("strategy_note") or "").strip()[:120],
        "plan": steps,
        "auto_fallback": auto_fb,
        "placement_engine": placement_engine,
        "placements": placements_clean,
    }
    _atomic_write_json(plan_path, doc)
    return {
        "ok": True,
        "request_id": req_id,
        "queued_steps": len(steps),
        "placement_engine": placement_engine,
        "custom_placements": len(placements_clean),
    }


class RelayStrongholdBrain:
    """运行在实机代理进程内的外部接力大脑，按需等待 JSON API 下发宏动作队列。"""

    def __init__(
        self,
        *,
        root: Path | None = None,
        timeout_sec: float | None = None,
        poll_interval: float = 0.15,
    ) -> None:
        self.root = Path(root or _MAA_ROOT)
        self.state_path, self.plan_path = relay_paths(self.root)
        env_t = os.environ.get("STRONGHOLD_RELAY_TIMEOUT", "").strip()
        self.timeout_sec = float(timeout_sec if timeout_sec is not None else (float(env_t) if env_t else 180.0))
        self.poll_interval = max(0.05, float(poll_interval))
        self._queue: list[tuple[int, str]] = []
        self._last_phase_key: tuple[int, bool, int] | None = None
        self._last_shop_cards: frozenset[tuple[int, str, int]] = frozenset()
        self._req_seq: int = 0
        self.last_strategy_note: str = ""
        self.placement_engine: str = "alpha_ark"
        self.custom_placements: list[dict[str, Any]] = []
        self.total_relays: int = 0
        self.total_queue_hits: int = 0

    def reset_plan(self) -> None:
        self._queue.clear()
        self._last_phase_key = None
        self._last_shop_cards = frozenset()

    def mark_idle(self, note: str = "") -> None:
        _atomic_write_json(
            self.state_path,
            {
                "status": "idle",
                "request_id": None,
                "updated_at": time.time(),
                "note": note,
                "state": None,
                "legal_actions": [],
            },
        )

    @staticmethod
    def _shop_sig(env: StrongholdRLEnv) -> tuple[tuple[int, bool, int], frozenset[tuple[int, str, int]]]:
        phase_key = (int(env.round_num), bool(env.in_promo_shop), int(env.level))
        cards = frozenset((int(c.slot), c.name, int(c.price)) for c in env.shop if c.name and not c.bought)
        return phase_key, cards

    @staticmethod
    def _serialize_state(env: StrongholdRLEnv) -> dict[str, Any]:
        deploy_cap = int(env.deploy_cap() if callable(env.deploy_cap) else env.deploy_cap)
        map_data = getattr(env, "map_data", None)
        cov_counts = env._covenant_counts()
        owned_nrm: dict[str, int] = {}
        owned_elite: set[str] = set()
        for u in list(env.board) + list(env.bench):
            if u.elite:
                owned_elite.add(u.spec.name)
            else:
                owned_nrm[u.spec.name] = owned_nrm.get(u.spec.name, 0) + 1

        shop_list = []
        for c in env.shop:
            if not c.name:
                continue
            item: dict[str, Any] = {
                "slot": int(c.slot),
                "kind": c.kind,
                "name": c.name,
                "tier": int(c.tier),
                "price": int(c.price),
                "bought": bool(c.bought),
            }
            if c.kind == "operator" and c.op_spec is not None:
                item["covenants"] = list(c.op_spec.all_covenants)
                item["profession"] = c.op_spec.profession
                if c.name in owned_elite:
                    item["merge_hint"] = "已有精锐"
                elif owned_nrm.get(c.name, 0) >= 2:
                    item["merge_hint"] = "买即三合一精锐!"
                elif owned_nrm.get(c.name, 0) == 1:
                    item["merge_hint"] = "已有1张"
            shop_list.append(item)

        return {
            "round": int(env.round_num),
            "hp": int(env.hp),
            "money": int(env.money),
            "level": int(env.level),
            "upgrade_cost": int(env.upgrade_cost),
            "refresh_cost": int(env.refresh_cost),
            "free_refreshes": int(env.free_refreshes),
            "frozen": bool(env.frozen),
            "in_promo_shop": bool(env.in_promo_shop),
            "deploy_cap": deploy_cap,
            "strategy_id": str(env.strategy_id or ""),
            "map_id": getattr(map_data, "map_id", ""),
            "map_name": getattr(map_data, "name", ""),
            "special_terrains": sorted(getattr(map_data, "special_kinds", set()) or set()),
            "banned_core": sorted(env.banned_core),
            "banned_add": sorted(env.banned_add),
            "active_covenants": [
                {"name": c, "count": int(cnt), "layers": int(env.layers.get(c, 0))}
                for c, cnt in sorted(cov_counts.items(), key=lambda x: (-x[1], -env.layers.get(x[0], 0)))
                if cnt > 0
            ],
            "board": [
                {
                    "name": u.spec.name,
                    "elite": bool(u.elite),
                    "tier": int(u.spec.tier),
                    "profession": u.spec.profession,
                    "covenants": list(u.effective_covenants()),
                    "equips": [e.spec.name for e in u.equips],
                }
                for u in env.board
            ],
            "bench": [
                {
                    "slot": idx,
                    "name": u.spec.name,
                    "elite": bool(u.elite),
                    "tier": int(u.spec.tier),
                    "covenants": list(u.effective_covenants()),
                    "sell_value": int(u.sell_value()),
                }
                for idx, u in enumerate(env.bench)
            ],
            "equip_bag": [
                {"slot": idx, "name": e.spec.name, "elite": bool(e.elite), "tier": int(e.spec.tier)}
                for idx, e in enumerate(env.equip_bag)
            ],
            "shop": shop_list,
        }

    def decide(
        self,
        env: StrongholdRLEnv,
        legal_mask: np.ndarray,
        *,
        focus_faction: str | None = None,
        alpha_hint: dict[str, Any] | None = None,
        fallback_fn: Callable[[], tuple[int, float]] | None = None,
        non_blocking: bool = False,
    ) -> tuple[int, float, str]:
        phase_key, cards_set = self._shop_sig(env)
        if self._last_phase_key != phase_key or not cards_set.issubset(self._last_shop_cards):
            self._queue.clear()
        self._last_phase_key = phase_key
        self._last_shop_cards = cards_set

        # 1. 命中本地宏队列：0ms 弹出
        while self._queue:
            q_act, q_reason = self._queue.pop(0)
            if 0 <= q_act < len(legal_mask) and legal_mask[q_act]:
                self.total_queue_hits += 1
                note = f" | {self.last_strategy_note}" if self.last_strategy_note else ""
                return q_act, 1.0, f"[接力指挥·队列命中] {q_reason}{note}"

        legal_actions = describe_legal_actions(env, legal_mask)
        if not legal_actions:
            return ACT_END_BALANCED, 0.0, "[接力指挥] 无合法动作，结束休整"
        if len(legal_actions) == 1:
            only_act, only_desc = legal_actions[0]
            return only_act, 1.0, f"[接力指挥·唯一合法] {only_desc}"

        # 演练预览（dry / fork）不阻塞等人工，直接走参考提示或兜底
        if non_blocking:
            if alpha_hint and alpha_hint.get("top3"):
                a0 = int(alpha_hint["top3"][0]["action"])
                if 0 <= a0 < len(legal_mask) and legal_mask[a0]:
                    return a0, float(alpha_hint.get("value", 0.0)), "[接力指挥·预览] 等待正式接力，暂按 AlphaArk 参考展示"
            if fallback_fn is not None:
                a0, v0 = fallback_fn()
                return a0, v0, "[接力指挥·预览] 暂按规则参考展示"
            return legal_actions[0][0], 0.0, "[接力指挥·预览]"

        # 2. 发布 waiting_plan 状态并等待外部 JSON API 下发宏计划
        self._req_seq += 1
        req_id = f"r{env.round_num}-q{self._req_seq}-{int(time.time() * 1000)}"
        prompt_text = build_state_prompt(env, legal_actions, focus_faction=focus_faction)
        state_doc = {
            "status": "waiting_plan",
            "request_id": req_id,
            "created_at": time.time(),
            "state": self._serialize_state(env),
            "legal_actions": [{"id": int(a), "desc": desc} for a, desc in legal_actions],
            "alpha_ark_hint": alpha_hint,
            "prompt_text": prompt_text,
        }
        _atomic_write_json(self.state_path, state_doc)
        print(
            f"  [接力指挥] R{env.round_num} 钱={env.money} 本={env.level} 等待 JSON API 下发决策 (request_id={req_id})...",
            flush=True,
        )

        legal_set = {a for a, _ in legal_actions}
        deadline = time.monotonic() + self.timeout_sec
        received: dict[str, Any] | None = None

        while time.monotonic() < deadline:
            plan_doc = _read_json_safe(self.plan_path)
            if plan_doc and str(plan_doc.get("request_id") or "") == req_id:
                received = plan_doc
                break
            time.sleep(self.poll_interval)

        if received is None:
            self.mark_idle(f"timeout waiting for {req_id}")
            if fallback_fn is not None:
                fb_act, fb_val = fallback_fn()
                return fb_act, fb_val, f"[接力指挥·等待超时({self.timeout_sec:.0f}s)] 自动兜底"
            return ACT_END_BALANCED if ACT_END_BALANCED in legal_set else legal_actions[0][0], 0.0, "[接力指挥·超时兜底]"

        self.total_relays += 1
        self.last_strategy_note = str(received.get("strategy_note") or "").strip()
        self.placement_engine = str(received.get("placement_engine") or "alpha_ark").strip().lower()
        self.custom_placements = list(received.get("placements") or [])

        if received.get("auto_fallback"):
            _atomic_write_json(self.state_path, {"status": "executing", "request_id": req_id, "updated_at": time.time()})
            if fallback_fn is not None:
                fb_act, fb_val = fallback_fn()
                return fb_act, fb_val, f"[接力指挥] 指挥官委托本地自动决策 ({self.last_strategy_note or 'auto_fallback'})"

        raw_steps = received.get("plan") or []
        steps: list[tuple[int, str]] = []
        for s in raw_steps:
            if isinstance(s, dict) and "action" in s:
                steps.append((int(s["action"]), str(s.get("reason") or "指挥官决策")))
            elif isinstance(s, int):
                steps.append((int(s), "指挥官决策"))

        if steps and steps[0][0] in legal_set:
            first_act, first_reason = steps[0]
            if first_act not in (ACT_REFRESH, ACT_UPGRADE, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                rest: list[tuple[int, str]] = []
                for a_i, r_i in steps[1:]:
                    rest.append((a_i, r_i))
                    if a_i in (ACT_REFRESH, ACT_UPGRADE, ACT_END_BALANCED, ACT_END_FRONTPUSH, ACT_END_TURTLE):
                        break
                self._queue = rest
            _atomic_write_json(
                self.state_path,
                {
                    "status": "executing",
                    "request_id": req_id,
                    "updated_at": time.time(),
                    "strategy_note": self.last_strategy_note,
                    "remaining_queue": len(self._queue),
                },
            )
            q_tag = f" (+{len(self._queue)}步已入队)" if self._queue else ""
            note = f" | {self.last_strategy_note}" if self.last_strategy_note else ""
            return first_act, 1.0, f"[接力指挥{q_tag}] {first_reason}{note}"

        # 若首步不合法则安全兜底
        _atomic_write_json(self.state_path, {"status": "executing", "request_id": req_id, "updated_at": time.time()})
        if fallback_fn is not None:
            fb_act, fb_val = fallback_fn()
            return fb_act, fb_val, f"[接力指挥] 收到非法动作 {steps[:1]}，已安全兜底"
        return ACT_END_BALANCED if ACT_END_BALANCED in legal_set else legal_actions[0][0], 0.0, "[接力指挥] 非法动作兜底"
