"""StrongholdMAA 实机日志解析器：多会话切分、事件归一化、7×4 战术棋盘状态机重建与遥测统计。"""

from __future__ import annotations

import copy
from datetime import datetime
import re
from typing import Any

from .catalog import LiveCatalog

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
LINE_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\[(\w+)\]\s*(.*)$")
ALT_LINE_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*(.*)$")

LAUNCH_RE = re.compile(
    r"启动实机任务：mode=(?P<mode>[^|]+)\|\s*device=(?P<device>[^|]+)\|\s*AI=(?P<ai>[^|]+)(?:\|\s*避开阵营=(?P<avoid>.*))?"
)
BANNER_AI_RE = re.compile(r"决策大脑:\s*(?P<engine>[^\(]+\([^\)]+\))")
ADB_DEV_RE = re.compile(r"\[(?:ADB|Win32)\s*#\d+\]\s*名称=(?P<name>[^|]+)\|\s*地址=(?P<addr>.+)$")
STRAT_PICK_RE = re.compile(
    r"自动选策[^\]]*\]\s*扫描\s*(?P<scanned>\d+)\s*策略.*?选择「(?P<name>[^」]+)」\((?P<sid>[a-z0-9_]+)(?:,\s*相似度=(?P<sim>[0-9.]+))?(?:,\s*V=(?P<v>[-+]?[0-9.]+))?\)"
)
MAP_LOCK_RE = re.compile(
    r"已锁定本局官方地图：(?P<mid>m\d+)\s*\((?P<mname>[^|)]+)(?:\|\s*误差=(?P<err>[0-9.]+),\s*分差=(?P<margin>[0-9.]+),\s*票数=(?P<votes>\d+))?"
)
ROUND_START_RE = re.compile(
    r"休整回合启动\s*\|\s*引擎=(?P<engine>[^|]+)\|\s*策略=(?P<strat>[^|]+)\|\s*地图=(?P<map>[^|]+)"
)
LATENCY_RE = re.compile(
    r"\[决策耗时\]\s*R(?P<round>\d+|None)\s*第(?P<step>\d+)步\s*共(?P<total>[0-9.]+)s\s*首帧稳定=(?P<stable>[0-9.]+)s\s*OCR=(?P<ocr>[0-9.]+)s/(?P<calls>\d+)次\s*策略推理=(?P<infer>[0-9.]+)ms"
)
DEPLOY_LATENCY_RE = re.compile(
    r"\[部署耗时\]\s*R(?P<round>\d+|None)\s*部署、回核和穿装共(?P<total>[0-9.]+)s\s*OCR=(?P<ocr>[0-9.]+)s/(?P<calls>\d+)次"
)
STEP_RE = re.compile(
    r"\[Step\s+(?P<step>\d+)\]\s*R(?P<round>\d+|None)\s+钱=(?P<money>-?\d+|None)\s+本=(?P<level>\d+|None)\(升费=(?P<up>\d+|None)\)\s*(?P<promo>\[晋升免费三选一\]\s*)?(?:商店=\[(?P<shop>[^\]]*)\]\s*)?(?:晋升=\w+\s*)?满手牌=(?P<full>True|False)\s*->\s*(?P<action>.+?)\s*\(V=(?P<v>[-+]?[0-9.]+)\)"
)
SHOP_ITEM_RE = re.compile(r"#(?P<slot>\d+):(?P<name>[^,(]+)\((?P<price>\d+|\?)金\)")
BUY_VERIFY_RE = re.compile(
    r"\[购买复核\s*(?P<attempt>\d+)\]\s*卡位#(?P<slot>\d+)「(?P<name>[^」]+)」.*?新增槽=\[(?P<slots>[^\]]*)\]"
)
DELAYED_BUY_RE = re.compile(r"\[延迟成交\]\s*卡位#(?P<slot>\d+)「(?P<name>[^」]+)」\s*(?P<detail>.*)$")
BUY_FAIL_RE = re.compile(r"\[买卡未生效[^\]]*\]\s*卡位#(?P<slot>\d+)「(?P<name>[^」]+)」")
UPGRADE_OK_RE = re.compile(r"\[升本已确认\]\s*(?P<from_lvl>\d+)\s*本\s*(?:→|->)\s*(?P<to_lvl>\d+)\s*本")
UPGRADE_FAIL_RE = re.compile(r"\[升本校验失败\]\s*(?P<detail>.*)$")
DEPLOY_STAGE_RE = re.compile(
    r"\[部署阶段\]\s*阵型=(?P<posture>[^|]+)\|\s*剩余可放=(?P<rem>\d+|None)"
)
DRAG_DEPLOY_RE = re.compile(
    r"->\s*(?:\[换人落位\]\s*)?(?:拖拽)?整备(?:格)?#(?P<slot>\d+)\s*\((?P<name>[^)]+)\)\s*->\s*棋盘\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)\s*朝向=(?P<facing>\w+)(?:\s*\[换格重试#(?P<retry>\d+)\])?"
)
LAND_CONFIRM_RE = re.compile(
    r"\[落格确认\]\s*(?P<name>\S+)\s*计划=\(\s*(?P<pcol>\d+)\s*,\s*(?P<prow>\d+)\s*\)\s*实际=\(\s*(?P<acol>\d+)\s*,\s*(?P<arow>\d+)\s*\)"
)
LAND_BOUNCE_RE = re.compile(r"\[落格弹回\]\s*整备格#(?P<slot>\d+)")
SWAP_SELL_RE = re.compile(
    r"\[满员换人\]\s*直接售出场上弱势\s*(?P<out_name>[^@]+)@\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)\[分=(?P<out_score>[0-9.]+)\]，换上整备#(?P<in_slot>\d+)\s*(?P<in_name>[^\[]+)\[分=(?P<in_score>[0-9.]+)\]"
)
SWAP_KEEP_PAIR_RE = re.compile(
    r"\[满员换人·保留对子\]\s*(?P<name>[^@]+)@\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\).*?撤回整备#(?P<bench>\d+)"
)
ELITE_MERGE_RE = re.compile(
    r"\[账本合精锐\]\s*「(?P<name>[^」]+)」触发\s*(?P<count>[23])\s*合\s*1\s*精锐升级，保留\s*"
    r"(?:场上\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)|整备(?:格)?#(?P<bench>\d+))"
    r"★?\s*(?:并清理\s*(?P<consumed>\d+)\s*个被消耗副本)?"
)
TRIPLE_VERIFY_RE = re.compile(
    r"\[三连回核\]\s*「(?P<name>[^」]+)」精锐确认在\s*\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)"
)
DETAIL_BENCH_RE = re.compile(r"\[详情查名\]\s*整备格#(?P<slot>\d+)\s*->\s*「(?P<name>[^」]+)」")
DETAIL_BOARD_RE = re.compile(
    r"\[详情查名\]\s*(?:回核场上|续局[^\(]*|三连回核)\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)\s*->\s*「(?P<name>[^」]+)」"
)
VERIFY_OK_RE = re.compile(
    r"\[摆阵回核·一致\]\s*场上\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)\s*确认「(?P<name>[^」]+)」"
)
VERIFY_FIX_RE = re.compile(
    r"\[摆阵回核·纠正\]\s*场上\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)\s*预期「(?P<exp>[^」]+)」≠\s*实机「(?P<act>[^」]+)」"
)
VERIFY_RESTORE_RE = re.compile(
    r"\[摆阵回核·占格恢复\]\s*场上\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\).*?实机仍为「(?P<act>[^」]+)」"
)
VERIFY_CLEAR_RE = re.compile(
    r"\[摆阵回核·空位纠正\]\s*场上\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)"
)
VERIFY_SUMMARY_RE = re.compile(
    r"\[摆阵回核完成\]\s*R(?P<round>\d+|None)\s*共核对\s*(?P<total>\d+)\s*格\s*\|\s*一致=(?P<ok>\d+)\s*纠正=(?P<fix>\d+)\s*空位清理=(?P<clr>\d+)\s*占格恢复=(?P<rst>\d+)\s*待复核=(?P<pend>\d+)"
)
AUTO_EQUIP_RE = re.compile(
    r"\[自动穿装\]\s*(?P<eq>[^(\s]+)\(格#(?P<slot>\d+)\)\s*(?:\[(?P<tag>[^\]]+)\]\s*)?->\s*(?P<op>[^@]+)@\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)"
)
LIVE_EQUIP_RE = re.compile(
    r"\[实机穿装\]\s*(?P<eq>\S+)\s*->\s*棋盘\(\s*(?P<col>\d+)\s*,\s*(?P<row>\d+)\s*\)\s*\((?P<op>[^)]+)\)"
)
REWARD_RE = re.compile(
    r"\[StrongholdMAA 自动选奖励\]\s*检测到「(?P<title>[^」]+)」\|\s*候选=\[(?P<cands>.*?)\]\s*->\s*自动选择「(?P<pick>[^」]+)」"
)
BOSS_ROUND_RE = re.compile(r"\[首领回合\]\s*R(?P<round>\d+)\s*(?P<detail>.*)$")
ETHAN_SELL_RE = re.compile(r"\[伊桑即买即卖\]\s*等效阵营=(?P<cov>[^，,]+)[，,]\s*立刻售出整备位#(?P<slot>\d+)「(?P<name>[^」]+)」")
SETTLEMENT_RE = re.compile(
    r"\[对局结算\]\s*第\s*(?P<match_no>\d+)\s*局结束：(?P<outcome>[^|]+)\|\s*最后休整回合\s*R(?P<round>\d+|None)\s*\|\s*策略=(?P<strat>[^|]+)"
)
WAIT_RE = re.compile(
    r"\[等待休整期\]\s*画面=(?P<res>[^|]+)\|\s*顶部横幅=(?P<banner>[^|]+)\|\s*右上按钮=(?P<btn>[^|]+)\|\s*已就绪=(?P<ready>\w+)"
)
COMBAT_PROGRESS_RE = re.compile(r"回合(?P<round>\d+).*?(?P<killed>\d{1,2})/(?P<total>\d{1,2})")
COMBAT_PROGRESS_ALT_RE = re.compile(r"(?P<killed>\d{1,2})/(?P<total>23|49|54|\d{2})")
RESUME_REBUILD_RE = re.compile(r"\[续局重建\]\s*R(?P<round>\d+)\s*(?P<map>m\d+|未知)\s*人数=(?P<cnt>\d+)")


def _parse_ts(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    try:
        return datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _to_int_or_none(raw: str | None) -> int | None:
    if raw is None or raw in ("None", "?", ""):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _classify_action(action: str) -> str:
    if action.startswith("买商店卡位"):
        return "buy"
    if action.startswith("刷新商店"):
        return "refresh"
    if action.startswith("升级商店"):
        return "upgrade"
    if action.startswith("结束休整"):
        return "end_rest"
    if action.startswith("切换冻结"):
        return "freeze"
    if action.startswith("卖"):
        return "sell"
    if "穿" in action:
        return "equip"
    return "other"


def _parse_raw_lines(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(text.splitlines(), 1):
        clean = ANSI_RE.sub("", raw).rstrip("\r\n")
        if not clean.strip():
            continue
        m = LINE_RE.match(clean)
        if m:
            ts, lvl, msg = m.groups()
            rows.append({"line_no": idx, "ts": ts, "dt": _parse_ts(ts), "level": lvl.lower(), "msg": msg.strip(), "raw": clean})
            continue
        m2 = ALT_LINE_RE.match(clean)
        if m2:
            ts, msg = m2.groups()
            rows.append({"line_no": idx, "ts": ts, "dt": _parse_ts(ts), "level": "info", "msg": msg.strip(), "raw": clean})
            continue
        rows.append({"line_no": idx, "ts": "", "dt": None, "level": "info", "msg": clean.strip(), "raw": clean})
    return rows


def _segment_rows(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """按启动实机任务或独立启动横幅将大日志文件切分为多个运行会话，剔除退出后的闲置控制台行。"""
    sessions: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    last_launch_idx = -999
    session_closed = False

    idle_tokens = ("控制台已就绪", "作战台已就绪", "启动任务自动重置", "程序启动自动重置")

    for i, row in enumerate(rows):
        msg = row["msg"]
        is_launch = "启动实机任务：" in msg
        is_banner = "StrongholdMAA V7" in msg and (i - last_launch_idx) > 6
        if is_launch:
            if current:
                sessions.append(current)
            current = [row]
            last_launch_idx = i
            session_closed = False
            continue
        if is_banner:
            if current and (session_closed or any("[Step " in r["msg"] or "休整回合启动" in r["msg"] for r in current)):
                sessions.append(current)
                current = [row]
            else:
                current.append(row)
            last_launch_idx = i
            session_closed = False
            continue
        if session_closed:
            # 实机任务退出后到下一次启动之间的控制台闲置日志不计入上一场耗时
            continue
        if any(tok in msg for tok in idle_tokens):
            continue
        if not current:
            if any(tok in msg for tok in ("[Step ", "休整回合启动", "自动选策", "部署阶段", "摆阵回核", "StrongholdMAA")):
                current.append(row)
        else:
            current.append(row)
            if "实机任务已退出" in msg:
                session_closed = True

    if current:
        sessions.append(current)
    return sessions


def _split_matches(task_rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """同一次托管可连续进行多局。只有结算后又出现开局证据才创建下一局。"""
    new_match_tokens = (
        "自动选策", "已锁定本局官方地图", "休整回合启动", "[Step ", "[部署阶段]",
        "[续局重建]", "[首领回合]", "[StrongholdMAA 自动选奖励]",
    )
    matches = []
    start = 0
    settled = None
    for idx, row in enumerate(task_rows):
        msg = row["msg"]
        if settled is not None and any(token in msg for token in new_match_tokens):
            matches.append(task_rows[start:settled + 1])
            start = settled + 1
            settled = None
        if SETTLEMENT_RE.search(msg):
            settled = idx
    matches.append(task_rows[start:])
    return matches


class _SessionReconstructor:
    """单场实机日志状态机重建器。"""

    def __init__(
        self,
        catalog: LiveCatalog,
        session_id: str,
        source_id: str,
        source_name: str,
        inherited_context: dict[str, str] | None = None,
    ) -> None:
        self.catalog = catalog
        self.session_id = session_id
        self.source_id = source_id
        self.source_name = source_name

        ctx = inherited_context or {}
        self.start_ts = ""
        self.end_ts = ""
        self.start_dt: datetime | None = None
        self.end_dt: datetime | None = None
        self.line_start = 0
        self.line_end = 0

        self.mode = ctx.get("mode") or "auto"
        self.device_channel = ctx.get("device_channel") or "auto"
        self.device_name = ctx.get("device_name") or ""
        self.device_addr = ctx.get("device_addr") or ""
        self.ai_label = ctx.get("ai_label") or ""
        self.engine_label = ctx.get("engine_label") or ""
        self.avoid_covenants = ctx.get("avoid_covenants") or ""

        self.map_id = ""
        self.map_name = ""
        self.map_locked = False
        self.strategy_id = ""
        self.strategy_name = ""
        self.posture = "blue_turtle"

        self.round_num = 1
        self.max_round = 0
        self.money: int | None = None
        self.level: int | None = None
        self.upgrade_cost: int | None = None
        self.hp: int | None = None
        self.promo_active = False
        self.hand_full = False
        self.frozen = False
        self.remaining_deploy: int | None = None
        self.outcome = ""

        self.shop: list[dict[str, Any]] = []
        self.bench: dict[int, dict[str, Any]] = {}
        self.board: dict[tuple[int, int], dict[str, Any]] = {}
        self.layers: dict[str, int] = {}

        # 暂存最近一步的耗时与待确认购买信息
        self._pending_latency: dict[str, Any] | None = None
        self._last_buy: dict[str, Any] | None = None
        self._last_deploy: dict[str, Any] | None = None
        self._seen_equips_round: set[tuple[int, str, int, int]] = set()

        # 连续等待/暂停折叠缓冲
        self._combat_buf: dict[str, Any] | None = None
        self._pause_buf: dict[str, Any] | None = None

        self.events: list[dict[str, Any]] = []
        self.decision_series: list[dict[str, Any]] = []
        self.round_stats: dict[int, dict[str, Any]] = {}
        self.raw_lines: list[dict[str, Any]] = []

        self.kpis: dict[str, Any] = {
            "max_round": 0,
            "total_steps": 0,
            "total_buys": 0,
            "total_refreshes": 0,
            "total_upgrades": 0,
            "total_deploys": 0,
            "total_swaps": 0,
            "total_elites": 0,
            "total_equips": 0,
            "verify_total": 0,
            "verify_consistent": 0,
            "verify_corrected": 0,
            "verify_accuracy_pct": None,
            "avg_infer_ms": None,
            "p95_infer_ms": None,
            "avg_ocr_s": None,
            "total_recoveries": 0,
            "total_safety_pauses": 0,
            "duration_s": 0.0,
            "outcome": "进行中/手动停止",
            "highlight_count": 0,
        }
        self._infer_ms_samples: list[float] = []
        self._ocr_s_samples: list[float] = []

    def _round_bucket(self, rnd: int) -> dict[str, Any]:
        if rnd not in self.round_stats:
            self.round_stats[rnd] = {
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
                "ocr_sum": 0.0,
                "ocr_cnt": 0,
                "infer_sum": 0.0,
                "infer_cnt": 0,
                "end_money": None,
                "end_level": None,
                "end_v": None,
                "combat_duration_s": None,
                "kills_text": "",
            }
        return self.round_stats[rnd]

    def _elapsed(self, dt: datetime | None) -> float:
        if self.start_dt and dt:
            delta = (dt - self.start_dt).total_seconds()
            return round(max(0.0, delta), 2)
        return 0.0

    def _make_board_unit(
        self,
        col: int,
        row: int,
        name: str,
        facing: str = "right",
        elite: bool = False,
        equips: list[str] | None = None,
        verify_status: str = "pending",
        source: str = "deploy",
    ) -> dict[str, Any]:
        meta = self.catalog.lookup_card_meta(name)
        return {
            "col": col,
            "row": row,
            "name": name,
            "elite": bool(elite),
            "facing": facing,
            "tier": meta["tier"],
            "role": meta["role"],
            "profession": meta["profession"],
            "core_covenants": meta["core_covenants"],
            "equips": list(equips or []),
            "verify_status": verify_status,
            "source": source,
        }

    def _make_bench_unit(self, slot: int, name: str, elite: bool = False) -> dict[str, Any]:
        meta = self.catalog.lookup_card_meta(name)
        return {
            "slot": slot,
            "name": name,
            "elite": bool(elite),
            "tier": meta["tier"],
            "role": meta["role"],
            "core_covenants": meta["core_covenants"],
            "kind": meta["kind"],
        }

    def _snapshot_state(self) -> dict[str, Any]:
        board_list = [copy.deepcopy(u) for _, u in sorted(self.board.items(), key=lambda kv: (kv[0][1], kv[0][0]))]
        bench_list = [copy.deepcopy(self.bench[k]) for k in sorted(self.bench.keys())]
        covenants = self.catalog.compute_covenants(board_list, self.layers)
        map_name = self.map_name
        if not map_name and self.map_id in self.catalog.maps:
            map_name = self.catalog.maps[self.map_id]["name"]
        strat_name = self.strategy_name
        if not strat_name and self.strategy_id in self.catalog.strategies:
            strat_name = self.catalog.strategies[self.strategy_id]["name"]
        return {
            "map_id": self.map_id,
            "map_name": map_name,
            "map_locked": self.map_locked,
            "strategy_id": self.strategy_id,
            "strategy_name": strat_name,
            "posture": self.posture,
            "round": self.round_num,
            "money": self.money,
            "level": self.level,
            "upgrade_cost": self.upgrade_cost,
            "hp": self.hp,
            "promo_active": self.promo_active,
            "hand_full": self.hand_full,
            "frozen": self.frozen,
            "remaining_deploy": self.remaining_deploy,
            "board": board_list,
            "bench": bench_list,
            "shop": copy.deepcopy(self.shop),
            "covenants": covenants,
        }

    def _push_event(
        self,
        *,
        row: dict[str, Any],
        category: str,
        kind: str,
        severity: str,
        title: str,
        detail: str = "",
        is_highlight: bool = False,
        metrics: dict[str, Any] | None = None,
        focus_cells: list[dict[str, Any]] | None = None,
        focus_shop_slot: int | None = None,
        focus_bench_slot: int | None = None,
        line_start: int | None = None,
        line_end: int | None = None,
        round_override: int | None = None,
    ) -> dict[str, Any]:
        ev_round = round_override if round_override is not None else self.round_num
        snap = self._snapshot_state()
        snap["round"] = ev_round
        ev = {
            "idx": len(self.events),
            "ts": row["ts"],
            "elapsed_s": self._elapsed(row["dt"]),
            "round": ev_round,
            "category": category,
            "kind": kind,
            "severity": severity,
            "is_highlight": bool(is_highlight),
            "title": title,
            "detail": detail,
            "line_start": line_start if line_start is not None else row["line_no"],
            "line_end": line_end if line_end is not None else row["line_no"],
            "metrics": metrics or {},
            "focus_cells": focus_cells or [],
            "focus_shop_slot": focus_shop_slot,
            "focus_bench_slot": focus_bench_slot,
            "state": snap,
        }
        self.events.append(ev)
        if is_highlight:
            self.kpis["highlight_count"] += 1
        return ev

    def _flush_combat(self) -> None:
        buf = self._combat_buf
        if not buf:
            return
        self._combat_buf = None
        # 仅在进入战斗波次或至少看到回合进度/多次等待时输出折叠事件；开局前的纯等待跳过干扰
        dur = 0.0
        if buf["start_dt"] and buf["end_dt"]:
            dur = round(max(0.0, (buf["end_dt"] - buf["start_dt"]).total_seconds()), 1)
        kills_text = buf["last_kills"]
        if not buf["in_combat"] and not kills_text and buf["polls"] < 2:
            return
        rnd = buf["round"] or self.round_num
        if buf["in_combat"] or kills_text:
            if rnd > self.round_num:
                self.round_num = rnd
                self.max_round = max(self.max_round, rnd)
            title = f"R{rnd} 作战阶段" + (f" · 击破 {kills_text}" if kills_text else "")
            detail = f"持续 {dur:.0f}s，轮询 {buf['polls']} 帧等待下个休整期"
            rb = self._round_bucket(rnd)
            rb["combat_duration_s"] = dur
            if kills_text:
                rb["kills_text"] = kills_text
            self._push_event(
                row=buf["end_row"],
                category="combat",
                kind="combat_wave",
                severity="info",
                title=title,
                detail=detail,
                metrics={"duration_s": dur, "kills_text": kills_text, "poll_count": buf["polls"], "banner": buf["last_banner"]},
                line_start=buf["start_line"],
                line_end=buf["end_line"],
                round_override=rnd,
            )
        else:
            self._push_event(
                row=buf["end_row"],
                category="system",
                kind="wait_phase",
                severity="info",
                title=f"开局/过场等待（{buf['polls']} 帧 · {dur:.0f}s）",
                detail=f"最近识别顶部横幅：{buf['last_banner'] or '空'}",
                metrics={"duration_s": dur, "poll_count": buf["polls"]},
                line_start=buf["start_line"],
                line_end=buf["end_line"],
            )

    def _flush_pause(self) -> None:
        buf = self._pause_buf
        if not buf:
            return
        self._pause_buf = None
        dur = 0.0
        if buf["start_dt"] and buf["end_dt"]:
            dur = round(max(0.0, (buf["end_dt"] - buf["start_dt"]).total_seconds()), 1)
        self._push_event(
            row=buf["end_row"],
            category="safety",
            kind="manual_pause_span",
            severity="warn",
            title=f"人工接管暂停区间（{dur:.0f}s · {buf['polls']} 帧）",
            detail="AI 已让出触控权，等待主人手动操作后点击「交还 AI」。",
            metrics={"duration_s": dur, "poll_count": buf["polls"]},
            line_start=buf["start_line"],
            line_end=buf["end_line"],
        )

    def _free_bench_slot(self) -> int:
        for s in range(9, -1, -1):
            if s not in self.bench:
                return s
        return 0

    def process_rows(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {}
        self.line_start = rows[0]["line_no"]
        self.line_end = rows[-1]["line_no"]
        self.start_ts = rows[0]["ts"]
        self.end_ts = rows[-1]["ts"]
        self.start_dt = rows[0]["dt"]
        self.end_dt = rows[-1]["dt"]

        for row in rows:
            self.raw_lines.append({"line_no": row["line_no"], "ts": row["ts"], "level": row["level"], "msg": row["msg"]})
            if row["dt"]:
                if self.start_dt is None:
                    self.start_dt = row["dt"]
                    self.start_ts = row["ts"]
                self.end_dt = row["dt"]
                self.end_ts = row["ts"]
            self._handle_row(row)

        self._flush_combat()
        self._flush_pause()

        if self.start_dt and self.end_dt:
            self.kpis["duration_s"] = round(max(0.0, (self.end_dt - self.start_dt).total_seconds()), 1)
        self.kpis["max_round"] = self.max_round
        if self.kpis["verify_total"] > 0:
            self.kpis["verify_accuracy_pct"] = round(
                100.0 * self.kpis["verify_consistent"] / self.kpis["verify_total"], 1
            )
        if self._infer_ms_samples:
            sorted_inf = sorted(self._infer_ms_samples)
            self.kpis["avg_infer_ms"] = round(sum(sorted_inf) / len(sorted_inf), 1)
            p95_idx = min(len(sorted_inf) - 1, int(0.95 * len(sorted_inf)))
            self.kpis["p95_infer_ms"] = round(sorted_inf[p95_idx], 1)
        if self._ocr_s_samples:
            self.kpis["avg_ocr_s"] = round(sum(self._ocr_s_samples) / len(self._ocr_s_samples), 2)
        if self.outcome:
            self.kpis["outcome"] = self.outcome

        round_summary = []
        for rnd in sorted(self.round_stats.keys()):
            rb = self.round_stats[rnd]
            round_summary.append(
                {
                    "round": rnd,
                    "steps": rb["steps"],
                    "buys": rb["buys"],
                    "refreshes": rb["refreshes"],
                    "upgrades": rb["upgrades"],
                    "deploys": rb["deploys"],
                    "swaps": rb["swaps"],
                    "elites": rb["elites"],
                    "equips": rb["equips"],
                    "recoveries": rb["recoveries"],
                    "avg_ocr_s": round(rb["ocr_sum"] / rb["ocr_cnt"], 2) if rb["ocr_cnt"] else None,
                    "avg_infer_ms": round(rb["infer_sum"] / rb["infer_cnt"], 1) if rb["infer_cnt"] else None,
                    "end_money": rb["end_money"],
                    "end_level": rb["end_level"],
                    "end_v": rb["end_v"],
                    "combat_duration_s": rb["combat_duration_s"],
                    "kills_text": rb["kills_text"],
                }
            )

        is_featured = self.kpis["total_steps"] >= 8 or len(self.round_stats) >= 2
        map_name = self.map_name or (self.catalog.maps.get(self.map_id, {}).get("name", "") if self.map_id else "")
        strat_name = self.strategy_name or (self.catalog.strategies.get(self.strategy_id, {}).get("name", "") if self.strategy_id else "")

        title_parts = []
        if self.ai_label:
            short_ai = self.ai_label.split("(")[0].strip()
            title_parts.append(short_ai)
        elif self.engine_label:
            title_parts.append(self.engine_label[:28])
        else:
            title_parts.append("实机运行记录")
        if self.map_id:
            title_parts.append(f"{self.map_id.upper()} {map_name}".strip())
        if self.round_stats:
            r_min, r_max = min(self.round_stats.keys()), max(self.round_stats.keys())
            title_parts.append(f"R{r_min}–R{r_max}" if r_max > r_min else f"R{r_max}")
        elif self.max_round > 0:
            title_parts.append(f"R{self.max_round}")

        return {
            "session_id": self.session_id,
            "source_id": self.source_id,
            "source_name": self.source_name,
            "title": " · ".join(title_parts),
            "is_featured": is_featured,
            "has_frames": False,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "mode": self.mode,
            "device_channel": self.device_channel,
            "device_name": self.device_name,
            "device_addr": self.device_addr,
            "ai_label": self.ai_label,
            "engine_label": self.engine_label,
            "map_id": self.map_id,
            "map_name": map_name,
            "strategy_id": self.strategy_id,
            "strategy_name": strat_name,
            "kpis": self.kpis,
            "decision_series": self.decision_series,
            "round_summary": round_summary,
            "events": self.events,
            "raw_lines": self.raw_lines,
        }

    def _handle_row(self, row: dict[str, Any]) -> None:
        msg = row["msg"]

        # 1. 折叠连续的 [人工接管暂停中]
        if "[人工接管暂停中]" in msg:
            self._flush_combat()
            if self._pause_buf is None:
                self._pause_buf = {
                    "start_dt": row["dt"],
                    "end_dt": row["dt"],
                    "start_line": row["line_no"],
                    "end_line": row["line_no"],
                    "end_row": row,
                    "polls": 1,
                }
            else:
                self._pause_buf["end_dt"] = row["dt"]
                self._pause_buf["end_line"] = row["line_no"]
                self._pause_buf["end_row"] = row
                self._pause_buf["polls"] += 1
            return

        # 2. 折叠连续的 [等待休整期]
        wm = WAIT_RE.search(msg)
        if wm:
            self._flush_pause()
            banner = wm.group("banner").strip()
            in_combat = "回合" in banner or bool(COMBAT_PROGRESS_ALT_RE.search(banner))
            kills_text = ""
            rnd = self.round_num
            parsed_round: int | None = None
            cm = COMBAT_PROGRESS_RE.search(banner)
            if cm:
                cand_round = int(cm.group("round"))
                if 1 <= cand_round <= 20:
                    parsed_round = cand_round
                    rnd = cand_round
                kills_text = f"{cm.group('killed')}/{cm.group('total')}"
            else:
                cm2 = COMBAT_PROGRESS_ALT_RE.search(banner)
                if cm2 and self.max_round > 0:
                    kills_text = f"{cm2.group('killed')}/{cm2.group('total')}"
            if self._combat_buf is None:
                self._combat_buf = {
                    "start_dt": row["dt"],
                    "end_dt": row["dt"],
                    "start_line": row["line_no"],
                    "end_line": row["line_no"],
                    "end_row": row,
                    "polls": 1,
                    "in_combat": in_combat,
                    "round": rnd,
                    "last_kills": kills_text,
                    "last_banner": banner,
                }
            else:
                self._combat_buf["end_dt"] = row["dt"]
                self._combat_buf["end_line"] = row["line_no"]
                self._combat_buf["end_row"] = row
                self._combat_buf["polls"] += 1
                self._combat_buf["in_combat"] = self._combat_buf["in_combat"] or in_combat
                if parsed_round is not None:
                    self._combat_buf["round"] = parsed_round
                if kills_text:
                    self._combat_buf["last_kills"] = kills_text
                self._combat_buf["last_banner"] = banner
            return

        # 非等待/暂停行到来时，先冲刷折叠缓冲
        self._flush_combat()
        self._flush_pause()

        # 3. 启动参数 / 设备 / 引擎头
        lm = LAUNCH_RE.search(msg)
        if lm:
            self.mode = lm.group("mode").strip()
            self.device_channel = lm.group("device").strip()
            self.ai_label = lm.group("ai").strip()
            self.avoid_covenants = (lm.group("avoid") or "").strip()
            self._push_event(
                row=row,
                category="system",
                kind="session_start",
                severity="info",
                title="启动实机托管任务",
                detail=f"模型：{self.ai_label} | 通道：{self.device_channel} | 模式：{self.mode}",
            )
            return

        bm = BANNER_AI_RE.search(msg)
        if bm and not self.engine_label:
            self.engine_label = bm.group("engine").strip()
            return

        dm = ADB_DEV_RE.search(msg)
        if dm:
            self.device_name = dm.group("name").strip()
            self.device_addr = dm.group("addr").strip()
            return

        # 4. 开局自动选策
        sm = STRAT_PICK_RE.search(msg)
        if sm:
            self.strategy_id = sm.group("sid").strip()
            self.strategy_name = sm.group("name").strip()
            v_val = float(sm.group("v")) if sm.group("v") else None
            sim_val = float(sm.group("sim")) if sm.group("sim") else None
            strat_meta = self.catalog.strategies.get(self.strategy_id, {})
            if strat_meta.get("initial_hp") and self.hp is None:
                self.hp = int(strat_meta["initial_hp"])
            self._push_event(
                row=row,
                category="decision",
                kind="strategy_pick",
                severity="highlight",
                is_highlight=True,
                title=f"开局 AI 选策：{self.strategy_name}",
                detail=(
                    f"扫描 {sm.group('scanned')} 项策略头像，选中「{self.strategy_name}」({self.strategy_id})"
                    + (f" · 估值 V={v_val:.2f}" if v_val is not None else "")
                    + (f" · 相似度 {sim_val:.2f}" if sim_val is not None else "")
                ),
                metrics={"v": v_val, "similarity": sim_val, "scanned": int(sm.group("scanned"))},
            )
            return

        # 5. 地图锁定
        mm = MAP_LOCK_RE.search(msg)
        if mm:
            self.map_id = mm.group("mid").strip()
            self.map_name = mm.group("mname").strip()
            self.map_locked = True
            err = float(mm.group("err")) if mm.group("err") else None
            margin = float(mm.group("margin")) if mm.group("margin") else None
            self._push_event(
                row=row,
                category="vision",
                kind="map_lock",
                severity="ok",
                is_highlight=True,
                title=f"视觉锁定官方地图：{self.map_id.upper()} {self.map_name}",
                detail=(
                    f"误差={err:.2f}，次优分差={margin:.1f}" if err is not None and margin is not None else "地图自动识别锁定完成"
                ),
                metrics={"error": err, "margin": margin},
            )
            return

        # 6. 休整回合启动（提取未识别时的引擎/策略/地图兜底）
        rsm = ROUND_START_RE.search(msg)
        if rsm:
            if not self.engine_label:
                self.engine_label = rsm.group("engine").strip()
            st = rsm.group("strat").strip()
            if st and st != "默认":
                self.strategy_id = st
                if st in self.catalog.strategies:
                    self.strategy_name = self.catalog.strategies[st]["name"]
            mp = rsm.group("map").strip()
            if mp.startswith("m") and mp[1:].isdigit():
                self.map_id = mp
                self.map_locked = True
                if mp in self.catalog.maps:
                    self.map_name = self.catalog.maps[mp]["name"]
            self.posture = "blue_turtle"
            self._pending_latency = None
            return

        # 7. 自动选奖励/悬赏
        rwm = REWARD_RE.search(msg)
        if rwm:
            self._push_event(
                row=row,
                category="decision",
                kind="reward_pick",
                severity="ok",
                is_highlight=True,
                title=f"自动选赏：{rwm.group('pick')[:32]}",
                detail=f"{rwm.group('title')[:48]} -> 已自动选中",
            )
            return

        # 8. 首领回合阵型切换
        brm = BOSS_ROUND_RE.search(msg)
        if brm:
            self.round_num = int(brm.group("round"))
            self.max_round = max(self.max_round, self.round_num)
            self.posture = "boss_push"
            self._push_event(
                row=row,
                category="deploy",
                kind="boss_round",
                severity="highlight",
                is_highlight=True,
                title=f"首领决战回合 R{self.round_num} · 切换全员前压阵型",
                detail=brm.group("detail").strip() or "boss_push",
            )
            return

        # 9. 决策耗时遥测（绑定到紧随其后的 [Step XX]）
        latm = LATENCY_RE.search(msg)
        if latm:
            self._pending_latency = {
                "total_s": float(latm.group("total")),
                "stable_s": float(latm.group("stable")),
                "ocr_s": float(latm.group("ocr")),
                "ocr_calls": int(latm.group("calls")),
                "infer_ms": float(latm.group("infer")),
            }
            return

        # 10. 决策主步骤 [Step XX]
        stm = STEP_RE.search(msg)
        if stm:
            step_no = int(stm.group("step"))
            rnd_parsed = _to_int_or_none(stm.group("round"))
            if rnd_parsed is not None:
                self.round_num = rnd_parsed
                self.max_round = max(self.max_round, rnd_parsed)
            elif self.max_round == 0:
                self.max_round = 1
            self.money = _to_int_or_none(stm.group("money"))
            self.level = _to_int_or_none(stm.group("level"))
            self.upgrade_cost = _to_int_or_none(stm.group("up"))
            self.promo_active = bool(stm.group("promo"))
            self.hand_full = stm.group("full") == "True"
            action = stm.group("action").strip()
            v_val = float(stm.group("v"))
            act_kind = _classify_action(action)

            # 解析 6 槽商店卡片
            shop_raw = stm.group("shop") or ""
            shop_by_slot: dict[int, dict[str, Any]] = {}
            for sm_item in SHOP_ITEM_RE.finditer(shop_raw):
                sl = int(sm_item.group("slot"))
                nm = sm_item.group("name").strip()
                pr = _to_int_or_none(sm_item.group("price"))
                meta = self.catalog.lookup_card_meta(nm)
                shop_by_slot[sl] = {
                    "slot": sl,
                    "name": nm,
                    "price": pr,
                    "kind": meta["kind"],
                    "tier": meta["tier"],
                    "role": meta["role"],
                    "core_covenants": meta["core_covenants"],
                    "bought": False,
                    "highlighted": False,
                }
            self.shop = [
                shop_by_slot.get(
                    sl,
                    {"slot": sl, "name": "", "price": None, "kind": "empty", "tier": 0, "role": "", "core_covenants": [], "bought": True, "highlighted": False},
                )
                for sl in range(6)
            ]

            focus_shop_slot: int | None = None
            focus_bench_slot: int | None = None
            self._last_buy = None
            if act_kind == "buy":
                bm_slot = re.search(r"#(\d+)", action)
                if bm_slot:
                    focus_shop_slot = int(bm_slot.group(1))
                    if 0 <= focus_shop_slot < 6:
                        self.shop[focus_shop_slot]["highlighted"] = True
                        bought_card = self.shop[focus_shop_slot]
                        if bought_card["name"]:
                            self._last_buy = {"slot": focus_shop_slot, "name": bought_card["name"], "kind": bought_card["kind"], "bench_slot": None}
                            action_display = f"购买 #{focus_shop_slot}「{bought_card['name']}」"
                        else:
                            action_display = action
                    else:
                        action_display = action
                else:
                    action_display = action
            elif act_kind == "sell":
                s_slot = re.search(r"#(\d+)", action)
                if s_slot:
                    focus_bench_slot = int(s_slot.group(1))
                    sold_unit = self.bench.pop(focus_bench_slot, None)
                    action_display = f"卖出整备 #{focus_bench_slot}" + (f"「{sold_unit['name']}」" if sold_unit else "")
                else:
                    action_display = action
            elif act_kind == "freeze":
                self.frozen = not self.frozen
                action_display = "冻结/解冻商店"
            else:
                action_display = action

            # 更新统计与图表序列
            self.kpis["total_steps"] += 1
            rb = self._round_bucket(self.round_num)
            rb["steps"] += 1
            rb["end_money"] = self.money
            rb["end_level"] = self.level
            rb["end_v"] = v_val
            if act_kind == "buy":
                self.kpis["total_buys"] += 1
                rb["buys"] += 1
            elif act_kind == "refresh":
                self.kpis["total_refreshes"] += 1
                rb["refreshes"] += 1
            elif act_kind == "upgrade":
                self.kpis["total_upgrades"] += 1
                rb["upgrades"] += 1

            lat = self._pending_latency or {}
            self._pending_latency = None
            if "infer_ms" in lat:
                self._infer_ms_samples.append(lat["infer_ms"])
                rb["infer_sum"] += lat["infer_ms"]
                rb["infer_cnt"] += 1
            if "ocr_s" in lat:
                self._ocr_s_samples.append(lat["ocr_s"])
                rb["ocr_sum"] += lat["ocr_s"]
                rb["ocr_cnt"] += 1

            metrics = {
                "step": step_no,
                "action_kind": act_kind,
                "v": v_val,
                "money": self.money,
                "level": self.level,
                "upgrade_cost": self.upgrade_cost,
                "promo": self.promo_active,
                **lat,
            }
            lat_str = (
                f" · ONNX {lat['infer_ms']:.0f}ms / OCR {lat['ocr_s']:.2f}s({lat['ocr_calls']}次)"
                if "infer_ms" in lat
                else ""
            )
            promo_tag = "[晋升免费三选一] " if self.promo_active else ""
            ev = self._push_event(
                row=row,
                category="decision",
                kind=f"decision_{act_kind}",
                severity="highlight" if self.promo_active or act_kind == "upgrade" else "ok",
                is_highlight=self.promo_active or act_kind == "upgrade",
                title=f"R{self.round_num} #{step_no:02d} {promo_tag}{action_display}",
                detail=f"资金 {self.money if self.money is not None else '?'} 金 · {self.level or '?'} 本 · V={v_val:+.2f}{lat_str}",
                metrics=metrics,
                focus_shop_slot=focus_shop_slot,
                focus_bench_slot=focus_bench_slot,
            )
            self.decision_series.append(
                {
                    "event_idx": ev["idx"],
                    "step_seq": len(self.decision_series) + 1,
                    "round": self.round_num,
                    "money": self.money,
                    "level": self.level,
                    "v": v_val,
                    "total_s": lat.get("total_s"),
                    "ocr_s": lat.get("ocr_s"),
                    "infer_ms": lat.get("infer_ms"),
                    "ocr_calls": lat.get("ocr_calls"),
                    "action_kind": act_kind,
                }
            )
            return

        # 11. 购买复核与入整备槽跟踪
        bvm = BUY_VERIFY_RE.search(msg)
        if bvm:
            slot = int(bvm.group("slot"))
            name = bvm.group("name").strip()
            new_slots = [int(x.strip()) for x in bvm.group("slots").split(",") if x.strip().isdigit()]
            if 0 <= slot < len(self.shop):
                self.shop[slot]["bought"] = True
            if new_slots:
                meta = self.catalog.lookup_card_meta(name)
                if meta["kind"] != "equipment":
                    target_slot = new_slots[-1]
                    self.bench[target_slot] = self._make_bench_unit(target_slot, name)
                    if self._last_buy and self._last_buy["slot"] == slot:
                        self._last_buy["bench_slot"] = target_slot
            return

        bfm = BUY_FAIL_RE.search(msg)
        if bfm:
            if self._last_buy and self._last_buy.get("bench_slot") is not None:
                self.bench.pop(self._last_buy["bench_slot"], None)
            self._push_event(
                row=row,
                category="safety",
                kind="buy_failed",
                severity="warn",
                title=f"买卡未生效：#{bfm.group('slot')}「{bfm.group('name')}」",
                detail=msg,
                focus_shop_slot=int(bfm.group("slot")),
            )
            return

        dlm = DELAYED_BUY_RE.search(msg)
        if dlm:
            self._push_event(
                row=row,
                category="vision",
                kind="delayed_buy",
                severity="info",
                title=f"延迟成交确认：#{dlm.group('slot')}「{dlm.group('name')}」",
                detail=dlm.group("detail").strip(),
                focus_shop_slot=int(dlm.group("slot")),
            )
            return

        # 12. 升本确认 / 失败
        uom = UPGRADE_OK_RE.search(msg)
        if uom:
            self.level = int(uom.group("to_lvl"))
            self._push_event(
                row=row,
                category="decision",
                kind="upgrade_confirmed",
                severity="ok",
                is_highlight=True,
                title=f"商店升本确认：{uom.group('from_lvl')} 本 → {uom.group('to_lvl')} 本",
                detail="实机 OCR 二次校验商店等级提升成功",
                metrics={"from_level": int(uom.group("from_lvl")), "to_level": self.level},
            )
            return

        ufm = UPGRADE_FAIL_RE.search(msg)
        if ufm:
            self._push_event(
                row=row,
                category="safety",
                kind="upgrade_failed",
                severity="error",
                title="升本校验失败",
                detail=ufm.group("detail").strip(),
            )
            return

        # 13. 详情查名（补充整备槽或场上干员名）
        dbm = DETAIL_BENCH_RE.search(msg)
        if dbm:
            sl = int(dbm.group("slot"))
            nm = dbm.group("name").strip()
            prev = self.bench.get(sl)
            self.bench[sl] = self._make_bench_unit(sl, nm, elite=bool(prev and prev.get("elite")))
            return

        dbrd = DETAIL_BOARD_RE.search(msg)
        if dbrd:
            col, row_i = int(dbrd.group("col")), int(dbrd.group("row"))
            nm = dbrd.group("name").strip()
            existing = self.board.get((col, row_i))
            if existing:
                existing["name"] = nm
                meta = self.catalog.lookup_card_meta(nm)
                existing["tier"] = meta["tier"]
                existing["role"] = meta["role"]
                existing["core_covenants"] = meta["core_covenants"]
            else:
                self.board[(col, row_i)] = self._make_board_unit(col, row_i, nm, facing="right", verify_status="confirmed", source="detail_scan")
            return

        # 14. 部署阶段与逐格落位
        dsm = DEPLOY_STAGE_RE.search(msg)
        if dsm:
            self.posture = dsm.group("posture").strip()
            self.remaining_deploy = _to_int_or_none(dsm.group("rem"))
            return

        ddm = DRAG_DEPLOY_RE.search(msg)
        if ddm:
            slot = int(ddm.group("slot"))
            name = ddm.group("name").strip()
            col, row_i = int(ddm.group("col")), int(ddm.group("row"))
            facing = ddm.group("facing").strip()
            retry_no = int(ddm.group("retry")) if ddm.group("retry") else 0
            is_swap = "[换人落位]" in msg
            # 换格重试时，撤销同一干员刚才未成功的候选落格，避免棋盘出现幽灵分身
            if retry_no > 0 and self._last_deploy and self._last_deploy["slot"] == slot and self._last_deploy["name"] == name:
                prev_xy = (self._last_deploy["col"], self._last_deploy["row"])
                prev_unit = self.board.get(prev_xy)
                if prev_unit and prev_unit["name"] == name and prev_unit["verify_status"] == "pending":
                    self.board.pop(prev_xy, None)
            b_unit = self.bench.pop(slot, None)
            elite = bool(b_unit and b_unit.get("elite"))
            self.board[(col, row_i)] = self._make_board_unit(
                col, row_i, name, facing=facing, elite=elite, verify_status="pending", source="swap" if is_swap else "deploy"
            )
            self._last_deploy = {"slot": slot, "name": name, "col": col, "row": row_i, "facing": facing, "elite": elite}
            if retry_no == 0:
                self.kpis["total_deploys"] += 1
                self._round_bucket(self.round_num)["deploys"] += 1
            retry_tag = f"（换格重试 #{retry_no}）" if retry_no > 0 else ""
            self._push_event(
                row=row,
                category="deploy",
                kind="swap_deploy" if is_swap else "deploy",
                severity="warn" if retry_no > 0 else "ok",
                is_highlight=is_swap,
                title=f"{'换人落位' if is_swap else '部署上场'}：{name} → ({col},{row_i}){retry_tag}",
                detail=f"从整备 #{slot} 拖拽部署 · 朝向 {facing}",
                focus_cells=[{"col": col, "row": row_i, "style": "swap" if is_swap else "deploy"}],
                focus_bench_slot=slot,
            )
            return

        lcm = LAND_CONFIRM_RE.search(msg)
        if lcm:
            nm = lcm.group("name").strip()
            pcol, prow = int(lcm.group("pcol")), int(lcm.group("prow"))
            acol, arow = int(lcm.group("acol")), int(lcm.group("arow"))
            if (pcol, prow) != (acol, arow) and self.board.get((pcol, prow), {}).get("name") == nm:
                unit = self.board.pop((pcol, prow))
                unit["col"], unit["row"] = acol, arow
                self.board[(acol, arow)] = unit
                if (
                    self._last_deploy
                    and self._last_deploy["col"] == pcol
                    and self._last_deploy["row"] == prow
                    and self._last_deploy["name"] == unit["name"]
                ):
                    self._last_deploy["col"] = acol
                    self._last_deploy["row"] = arow
                self._push_event(
                    row=row,
                    category="deploy",
                    kind="deploy_adjust",
                    severity="warn",
                    title=f"落格偏移修正：{nm} ({pcol},{prow}) → ({acol},{arow})",
                    detail=f"实机落格确认实际位置与计划格不一致，已同步棋盘坐标至 ({acol},{arow})",
                    focus_cells=[{"col": acol, "row": arow, "style": "warn"}],
                )
            return

        lbm = LAND_BOUNCE_RE.search(msg)
        if lbm:
            slot = int(lbm.group("slot"))
            if self._last_deploy and self._last_deploy["slot"] == slot:
                key = (self._last_deploy["col"], self._last_deploy["row"])
                if key in self.board and self.board[key]["name"] == self._last_deploy["name"]:
                    self.board.pop(key, None)
                self.bench[slot] = self._make_bench_unit(slot, self._last_deploy["name"], elite=self._last_deploy["elite"])
            self._push_event(
                row=row,
                category="safety",
                kind="deploy_bounce",
                severity="warn",
                title=f"落格弹回：整备 #{slot} 自动切换候选格",
                detail=msg,
                focus_bench_slot=slot,
            )
            return

        # 15. 满员换人（直接售出 / 保留对子撤回）
        swm = SWAP_SELL_RE.search(msg)
        if swm:
            col, row_i = int(swm.group("col")), int(swm.group("row"))
            out_nm = swm.group("out_name").strip()
            in_nm = swm.group("in_name").strip()
            in_slot = int(swm.group("in_slot"))
            self.board.pop((col, row_i), None)
            self.kpis["total_swaps"] += 1
            self._round_bucket(self.round_num)["swaps"] += 1
            self._push_event(
                row=row,
                category="deploy",
                kind="full_board_swap",
                severity="highlight",
                is_highlight=True,
                title=f"满员换人：{out_nm}({swm.group('out_score')}分) → {in_nm}({swm.group('in_score')}分)",
                detail=f"售出场上 ({col},{row_i}) 弱势干员，腾位换上整备 #{in_slot}「{in_nm}」",
                focus_cells=[{"col": col, "row": row_i, "style": "swap"}],
                focus_bench_slot=in_slot,
            )
            return

        skm = SWAP_KEEP_PAIR_RE.search(msg)
        if skm:
            col, row_i = int(skm.group("col")), int(skm.group("row"))
            nm = skm.group("name").strip()
            bsl = int(skm.group("bench"))
            removed = self.board.pop((col, row_i), None)
            self.bench[bsl] = self._make_bench_unit(bsl, nm, elite=bool(removed and removed.get("elite")))
            self.kpis["total_swaps"] += 1
            self._round_bucket(self.round_num)["swaps"] += 1
            self._push_event(
                row=row,
                category="deploy",
                kind="swap_keep_pair",
                severity="highlight",
                is_highlight=True,
                title=f"保对撤回：{nm}@({col},{row_i}) → 整备 #{bsl}",
                detail="检测到未合精锐对子，撤回整备区等待三合一升级",
                focus_cells=[{"col": col, "row": row_i, "style": "warn"}],
                focus_bench_slot=bsl,
            )
            return

        # 16. 精锐升级
        emm = ELITE_MERGE_RE.search(msg)
        if emm:
            nm = emm.group("name").strip()
            focus_cells = []
            focus_bench = None
            keep_board_xy: tuple[int, int] | None = None
            keep_bench_slot: int | None = None
            if emm.group("col") is not None and emm.group("row") is not None:
                col, row_i = int(emm.group("col")), int(emm.group("row"))
                keep_board_xy = (col, row_i)
                if keep_board_xy in self.board:
                    self.board[keep_board_xy]["elite"] = True
                    self.board[keep_board_xy]["name"] = nm
                else:
                    self.board[keep_board_xy] = self._make_board_unit(col, row_i, nm, elite=True, verify_status="confirmed", source="elite_merge")
                focus_cells.append({"col": col, "row": row_i, "style": "elite"})
                loc_text = f"场上 ({col},{row_i})★"
            else:
                bsl = int(emm.group("bench")) if emm.group("bench") is not None else self._free_bench_slot()
                keep_bench_slot = bsl
                self.bench[bsl] = self._make_bench_unit(bsl, nm, elite=True)
                focus_bench = bsl
                loc_text = f"整备 #{bsl}★"

            # 新购卡可能直接合成，未进整备账本。优先按实机报告清理，旧日志才按合成数推断。
            count = int(emm.group("count"))
            consumed = emm.group("consumed")
            to_consume = min(int(consumed), count - 1) if consumed is not None else count - 1
            for roster, keep in ((self.board, keep_board_xy), (self.bench, keep_bench_slot)):
                for key in sorted(roster) if roster is self.board else list(roster):
                    if not to_consume:
                        break
                    unit = roster[key]
                    if key != keep and unit["name"] == nm and not unit["elite"]:
                        del roster[key]
                        to_consume -= 1
            self.kpis["total_elites"] += 1
            self._round_bucket(self.round_num)["elites"] += 1
            self._push_event(
                row=row,
                category="elite",
                kind="elite_merge",
                severity="highlight",
                is_highlight=True,
                title=f"★ {'二' if count == 2 else '三'}合一精锐升级：{nm} ({loc_text})",
                detail=f"触发 {count} 合 1 精锐晋升，自动合并副本并切换精锐立绘",
                focus_cells=focus_cells,
                focus_bench_slot=focus_bench,
            )
            return

        tvm = TRIPLE_VERIFY_RE.search(msg)
        if tvm:
            nm = tvm.group("name").strip()
            col, row_i = int(tvm.group("col")), int(tvm.group("row"))
            if (col, row_i) in self.board:
                self.board[(col, row_i)]["elite"] = True
                self.board[(col, row_i)]["name"] = nm
                self.board[(col, row_i)]["verify_status"] = "confirmed"
            else:
                self.board[(col, row_i)] = self._make_board_unit(col, row_i, nm, elite=True, verify_status="confirmed", source="triple_verify")
            return

        # 17. 摆阵闭环回核
        vok = VERIFY_OK_RE.search(msg)
        if vok:
            col, row_i = int(vok.group("col")), int(vok.group("row"))
            nm = vok.group("name").strip()
            if (col, row_i) in self.board:
                self.board[(col, row_i)]["name"] = nm
                self.board[(col, row_i)]["verify_status"] = "confirmed"
            else:
                self.board[(col, row_i)] = self._make_board_unit(col, row_i, nm, verify_status="confirmed", source="verify")
            return

        vfx = VERIFY_FIX_RE.search(msg)
        if vfx:
            col, row_i = int(vfx.group("col")), int(vfx.group("row"))
            exp_nm, act_nm = vfx.group("exp").strip(), vfx.group("act").strip()
            prev = self.board.get((col, row_i))
            self.board[(col, row_i)] = self._make_board_unit(
                col,
                row_i,
                act_nm,
                facing=(prev["facing"] if prev else "right"),
                elite=bool(prev and prev["elite"]),
                equips=(prev["equips"] if prev else []),
                verify_status="corrected",
                source="verify_fix",
            )
            self._push_event(
                row=row,
                category="verify",
                kind="verify_correction",
                severity="warn",
                is_highlight=True,
                title=f"闭环纠偏 ({col},{row_i})：{exp_nm} → 实机「{act_nm}」",
                detail="回合末逐格点击详情查名发现账本偏差，已自动修正影子阵容",
                focus_cells=[{"col": col, "row": row_i, "style": "warn"}],
            )
            return

        vrst = VERIFY_RESTORE_RE.search(msg)
        if vrst:
            col, row_i = int(vrst.group("col")), int(vrst.group("row"))
            act_nm = vrst.group("act").strip()
            self.board[(col, row_i)] = self._make_board_unit(col, row_i, act_nm, verify_status="restored", source="verify_restore")
            self._push_event(
                row=row,
                category="verify",
                kind="verify_restore",
                severity="warn",
                title=f"占格恢复 ({col},{row_i})：实机保留「{act_nm}」",
                detail="已恢复账本占格记录",
                focus_cells=[{"col": col, "row": row_i, "style": "warn"}],
            )
            return

        vclr = VERIFY_CLEAR_RE.search(msg)
        if vclr:
            col, row_i = int(vclr.group("col")), int(vclr.group("row"))
            self.board.pop((col, row_i), None)
            return

        vsm = VERIFY_SUMMARY_RE.search(msg)
        if vsm:
            tot = int(vsm.group("total"))
            ok_c = int(vsm.group("ok"))
            fix_c = int(vsm.group("fix"))
            self.kpis["verify_total"] += tot
            self.kpis["verify_consistent"] += ok_c
            self.kpis["verify_corrected"] += fix_c
            self._push_event(
                row=row,
                category="verify",
                kind="verify_summary",
                severity="ok" if fix_c == 0 else "warn",
                title=f"R{self.round_num} 摆阵闭环回核完成：{ok_c}/{tot} 一致",
                detail=f"纠正 {fix_c} · 空位清理 {vsm.group('clr')} · 占格恢复 {vsm.group('rst')} · 待复核 {vsm.group('pend')}",
                metrics={"total": tot, "ok": ok_c, "fix": fix_c},
            )
            return

        # 18. 自动穿装 / 实机穿装
        aem = AUTO_EQUIP_RE.search(msg)
        if aem:
            eq_nm = aem.group("eq").strip()
            op_nm = aem.group("op").strip()
            col, row_i = int(aem.group("col")), int(aem.group("row"))
            tag = (aem.group("tag") or "").strip()
            dedup_key = (self.round_num, eq_nm, col, row_i)
            if dedup_key not in self._seen_equips_round:
                self._seen_equips_round.add(dedup_key)
                if (col, row_i) in self.board:
                    if eq_nm not in self.board[(col, row_i)]["equips"]:
                        self.board[(col, row_i)]["equips"].append(eq_nm)
                self.kpis["total_equips"] += 1
                self._round_bucket(self.round_num)["equips"] += 1
                self._push_event(
                    row=row,
                    category="equip",
                    kind="auto_equip",
                    severity="ok",
                    is_highlight=True,
                    title=f"自动穿装：{eq_nm} → {op_nm}@({col},{row_i})",
                    detail=f"装备格 #{aem.group('slot')}" + (f" · 类型 [{tag}]" if tag else ""),
                    focus_cells=[{"col": col, "row": row_i, "style": "equip"}],
                )
            return

        lem = LIVE_EQUIP_RE.search(msg)
        if lem:
            eq_nm = lem.group("eq").strip()
            op_nm = lem.group("op").strip()
            col, row_i = int(lem.group("col")), int(lem.group("row"))
            dedup_key = (self.round_num, eq_nm, col, row_i)
            if dedup_key not in self._seen_equips_round:
                self._seen_equips_round.add(dedup_key)
                if (col, row_i) in self.board:
                    if eq_nm not in self.board[(col, row_i)]["equips"]:
                        self.board[(col, row_i)]["equips"].append(eq_nm)
                self.kpis["total_equips"] += 1
                self._round_bucket(self.round_num)["equips"] += 1
                self._push_event(
                    row=row,
                    category="equip",
                    kind="live_equip",
                    severity="ok",
                    is_highlight=True,
                    title=f"实机穿装：{eq_nm} → {op_nm}@({col},{row_i})",
                    detail="AI 主动穿戴核心装备",
                    focus_cells=[{"col": col, "row": row_i, "style": "equip"}],
                )
            return

        # 19. 伊桑即买即卖
        esm = ETHAN_SELL_RE.search(msg)
        if esm:
            sl = int(esm.group("slot"))
            self.bench.pop(sl, None)
            self._push_event(
                row=row,
                category="decision",
                kind="ethan_cycle",
                severity="ok",
                is_highlight=True,
                title=f"伊桑即买即卖：抽取「{esm.group('cov')}」体系卡",
                detail=f"立即售出整备位 #{sl}「{esm.group('name')}」触发体系回流",
                focus_bench_slot=sl,
            )
            return

        # 20. 部署总耗时
        dl = DEPLOY_LATENCY_RE.search(msg)
        if dl:
            self._push_event(
                row=row,
                category="deploy",
                kind="deploy_latency",
                severity="info",
                title=f"R{self.round_num} 部署与回核总耗时 {dl.group('total')}s",
                detail=f"其中 OCR {dl.group('ocr')}s（{dl.group('calls')} 次调用）",
                metrics={"total_s": float(dl.group("total")), "ocr_s": float(dl.group("ocr")), "ocr_calls": int(dl.group("calls"))},
            )
            return

        # 21. 续局重建
        rbm = RESUME_REBUILD_RE.search(msg)
        if rbm:
            self.round_num = int(rbm.group("round"))
            self.max_round = max(self.max_round, self.round_num)
            if rbm.group("map").startswith("m"):
                self.map_id = rbm.group("map")
                self.map_locked = True
            self._push_event(
                row=row,
                category="vision",
                kind="resume_rebuild",
                severity="ok",
                is_highlight=True,
                title=f"中途续局重建：R{self.round_num} · 场上 {rbm.group('cnt')} 人",
                detail=msg,
            )
            return

        # 22. 托管恢复 / 安全暂停 / 对局结算
        if "[托管恢复]" in msg:
            self.kpis["total_recoveries"] += 1
            self._round_bucket(self.round_num)["recoveries"] += 1
            self._push_event(
                row=row,
                category="safety",
                kind="auto_recovery",
                severity="warn",
                is_highlight=("取消记账" in msg or "继续战斗" in msg),
                title="托管自愈恢复",
                detail=msg.replace("[托管恢复]", "").strip(),
            )
            return

        if "[安全暂停]" in msg:
            self.kpis["total_safety_pauses"] += 1
            self._push_event(
                row=row,
                category="safety",
                kind="safety_pause",
                severity="error",
                is_highlight=True,
                title="触发安全暂停 · 等待人工复核",
                detail=msg.replace("[已中断]", "").replace("[安全暂停]", "").strip(),
            )
            return

        setm = SETTLEMENT_RE.search(msg)
        if setm:
            self.outcome = setm.group("outcome").strip()
            r_end = _to_int_or_none(setm.group("round"))
            if r_end is not None:
                self.round_num = r_end
                self.max_round = max(self.max_round, r_end)
            self._push_event(
                row=row,
                category="system",
                kind="settlement",
                severity="highlight",
                is_highlight=True,
                title=f"对局结算：{self.outcome}（终局 R{self.round_num}）",
                detail=msg,
            )
            return


def parse_live_log_text(
    text: str,
    catalog: LiveCatalog,
    *,
    source_id: str = "uploaded",
    source_name: str = "导入日志",
) -> dict[str, Any]:
    """将完整实机日志文本切分并解析为结构化对局会话列表。"""
    rows = _parse_raw_lines(text)
    if not rows:
        return {"source_id": source_id, "source_name": source_name, "sessions": [], "total_lines": 0}

    sessions: list[dict[str, Any]] = []
    for task_rows in _segment_rows(rows) or [rows]:
        inherited_ctx = {}
        for seg_rows in _split_matches(task_rows):
            sid = f"{source_id}::s{len(sessions) + 1:03d}"
            rec = _SessionReconstructor(catalog, sid, source_id, source_name, inherited_context=inherited_ctx)
            sess = rec.process_rows(seg_rows)
            if sess and (sess["events"] or sess["raw_lines"]):
                sessions.append(sess)
            # 同一任务只沿用设备与引擎信息，不继承棋盘、统计、策略或时间戳。
            inherited_ctx = {key: getattr(rec, key) for key in (
                "mode", "device_channel", "device_name", "device_addr", "ai_label", "engine_label", "avoid_covenants",
            )}

    return {
        "source_id": source_id,
        "source_name": source_name,
        "sessions": sessions,
        "total_lines": len(rows),
    }
