"""实机日志数据源发现、热缓存、实时尾随（Live Tail）、用户上传解析与安全白名单图像读取。"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import mimetypes
from pathlib import Path
import threading
from typing import Any

from .catalog import LiveCatalog
from .parser import parse_live_log_text
from .trace_loader import load_trace_bundle, normalize_memory_snapshot

MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB 上限
MAX_UPLOADED_SOURCES = 12


def _summarize_session(sess: dict[str, Any]) -> dict[str, Any]:
    kpis = sess.get("kpis") or {}
    return {
        "session_id": sess["session_id"],
        "source_id": sess["source_id"],
        "source_name": sess["source_name"],
        "title": sess["title"],
        "is_featured": bool(sess.get("is_featured", False)),
        "has_frames": bool(sess.get("has_frames", False)),
        "frame_count": int(sess.get("frame_count", 0) or 0),
        "start_ts": sess.get("start_ts", ""),
        "end_ts": sess.get("end_ts", ""),
        "map_id": sess.get("map_id", ""),
        "map_name": sess.get("map_name", ""),
        "strategy_id": sess.get("strategy_id", ""),
        "strategy_name": sess.get("strategy_name", ""),
        "ai_label": sess.get("ai_label", ""),
        "max_round": int(kpis.get("max_round", 0) or 0),
        "total_steps": int(kpis.get("total_steps", 0) or 0),
        "total_deploys": int(kpis.get("total_deploys", 0) or 0),
        "total_elites": int(kpis.get("total_elites", 0) or 0),
        "total_equips": int(kpis.get("total_equips", 0) or 0),
        "verify_accuracy_pct": kpis.get("verify_accuracy_pct"),
        "avg_infer_ms": kpis.get("avg_infer_ms"),
        "avg_ocr_s": kpis.get("avg_ocr_s"),
        "total_recoveries": int(kpis.get("total_recoveries", 0) or 0),
        "duration_s": float(kpis.get("duration_s", 0.0) or 0.0),
        "event_count": len(sess.get("events") or []),
        "outcome": kpis.get("outcome", ""),
    }


class SourceManager:
    """统一管理本地调试目录、Trace 截图包、实时尾随与内存上传数据源。"""

    def __init__(self, repo_root: Path, catalog: LiveCatalog) -> None:
        self.repo_root = repo_root.resolve()
        self.debug_dir = self.repo_root / "stronghold_maa" / "debug"
        self.live_log_path = self.debug_dir / "agent_live.log"
        self.live_mem_path = self.debug_dir / "ai_memory_state.json"
        self.live_png_path = self.debug_dir / "last_self_check.png"
        self.catalog = catalog

        self._lock = threading.RLock()
        self._file_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._trace_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._uploaded: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._frame_registry: dict[str, Path] = {}

    def _load_log_file_cached(self, path: Path, source_id: str, source_name: str) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            st = path.stat()
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_size)
        cached = self._file_cache.get(source_id)
        if cached and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]
        text = path.read_text(encoding="utf-8", errors="replace")
        parsed = parse_live_log_text(text, self.catalog, source_id=source_id, source_name=source_name)
        self._file_cache[source_id] = (sig[0], sig[1], parsed)
        return parsed

    def _load_trace_cached(self, qa_dir: Path) -> dict[str, Any] | None:
        hist = qa_dir / "trace" / "history.jsonl"
        if not hist.is_file():
            return None
        try:
            st = hist.stat()
        except OSError:
            return None
        key = qa_dir.name
        cached = self._trace_cache.get(key)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        sess = load_trace_bundle(qa_dir, self.catalog, self._frame_registry)
        if sess is None:
            return None
        self._trace_cache[key] = (st.st_mtime_ns, st.st_size, sess)
        return sess

    def _collect_all_sessions(self) -> list[dict[str, Any]]:
        sessions: list[dict[str, Any]] = []
        # 1. 主实机日志 agent_live.log
        live_parsed = self._load_log_file_cached(self.live_log_path, "live_log", "stronghold_maa/debug/agent_live.log")
        if live_parsed:
            sessions.extend(live_parsed["sessions"])

        # 2. QA Trace 实机截图轨迹目录
        if self.debug_dir.is_dir():
            for child in sorted(self.debug_dir.iterdir(), reverse=True):
                if not child.is_dir() or not child.name.startswith("QA_"):
                    continue
                trace_sess = self._load_trace_cached(child)
                if trace_sess:
                    sessions.append(trace_sess)
                else:
                    # 无 trace 目录时兼容读取 QA 目录下的 agent_live_*.log
                    for lf in sorted(child.glob("agent_live*.log")):
                        sid = f"qa::{child.name}::{lf.stem}"
                        parsed = self._load_log_file_cached(lf, sid, f"{child.name}/{lf.name}")
                        if parsed:
                            sessions.extend(parsed["sessions"])

        # 3. 内存上传 / 粘贴的日志会话
        for parsed in self._uploaded.values():
            sessions.extend(parsed["sessions"])

        # 注册最新实机自检截图（若有）
        if self.live_png_path.is_file():
            self._frame_registry["live::last_self_check.png"] = self.live_png_path.resolve()

        return sessions

    def list_sessions(self) -> dict[str, Any]:
        """列出全部可演示会话并按演示精彩度排序，挑选默认首选对局。"""
        with self._lock:
            all_sessions = self._collect_all_sessions()
            summaries = [_summarize_session(s) for s in all_sessions]

        # 排序规则：精彩对局优先 -> 最高回合数与步数优先 -> 最新时间优先
        summaries.sort(
            key=lambda s: (
                0 if s["source_id"].startswith("upload::") else 1,
                0 if s["is_featured"] else 1,
                -s["max_round"],
                -s["total_steps"],
                -(1 if s["has_frames"] else 0),
                s["start_ts"],
            )
        )

        # 首选默认对局：优先挑主日志里完整度最高（带完整 AI 推理耗时和最高回合）的对局
        default_sid = ""
        for s in summaries:
            if s["source_id"] == "live_log" and s["max_round"] >= 10 and s["avg_infer_ms"] is not None:
                default_sid = s["session_id"]
                break
        if not default_sid and summaries:
            default_sid = summaries[0]["session_id"]

        return {
            "default_session_id": default_sid,
            "sessions": summaries,
            "counts": {
                "total": len(summaries),
                "featured": sum(1 for s in summaries if s["is_featured"]),
                "with_frames": sum(1 for s in summaries if s["has_frames"]),
                "uploaded": sum(1 for s in summaries if s["source_id"].startswith("upload::")),
            },
        }

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """按 session_id 获取完整可回放会话。"""
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            for s in self._collect_all_sessions():
                if s["session_id"] == sid:
                    return s
        return None

    def ingest_upload(self, filename: str, content: str) -> dict[str, Any]:
        """接收浏览器拖拽上传或粘贴的日志 / JSON 快照并立即解析。"""
        raw_bytes = content.encode("utf-8", errors="replace")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("日志文件超过 16 MB 限制，请截取单场或单日日志后再导入。")
        safe_name = Path(str(filename or "pasted.log")).name[:80] or "pasted.log"
        digest = hashlib.sha1(raw_bytes[:65536] + safe_name.encode("utf-8")).hexdigest()[:10]
        source_id = f"upload::{digest}"

        # 判断是否为单个 ai_memory_state.json 快照
        stripped = content.lstrip()
        if stripped.startswith("{") and '"board"' in content[:2000] and '"match"' in content[:2000]:
            snap = normalize_memory_snapshot(content, self.catalog)
            if snap is not None:
                sess = {
                    "session_id": f"{source_id}::snap",
                    "source_id": source_id,
                    "source_name": safe_name,
                    "title": f"导入记忆快照 · {safe_name} · {snap['map_id'].upper()} R{snap['round']}",
                    "is_featured": True,
                    "has_frames": False,
                    "start_ts": snap.get("updated_at") or "",
                    "end_ts": snap.get("updated_at") or "",
                    "line_start": 1,
                    "line_end": 1,
                    "mode": "snapshot",
                    "device_channel": "file",
                    "device_name": "",
                    "device_addr": "",
                    "ai_label": snap.get("engine") or "记忆快照",
                    "engine_label": snap.get("engine") or "",
                    "map_id": snap.get("map_id") or "",
                    "map_name": snap.get("map_name") or "",
                    "strategy_id": snap.get("strategy_id") or "",
                    "strategy_name": snap.get("strategy_name") or "",
                    "kpis": {
                        "max_round": int(snap.get("round") or 1),
                        "total_steps": 1,
                        "total_buys": 0,
                        "total_refreshes": 0,
                        "total_upgrades": 0,
                        "total_deploys": len(snap.get("board") or []),
                        "total_swaps": 0,
                        "total_elites": sum(1 for u in snap.get("board") or [] if u.get("elite")),
                        "total_equips": sum(len(u.get("equips") or []) for u in snap.get("board") or []),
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
                        "outcome": "静态记忆快照",
                        "highlight_count": 1,
                    },
                    "decision_series": [],
                    "round_summary": [],
                    "events": [
                        {
                            "idx": 0,
                            "ts": snap.get("updated_at") or "",
                            "elapsed_s": 0.0,
                            "round": int(snap.get("round") or 1),
                            "category": "vision",
                            "kind": "memory_snapshot",
                            "severity": "ok",
                            "is_highlight": True,
                            "title": f"实机记忆快照 · R{snap.get('round')} {snap.get('phase')}",
                            "detail": f"场上 {len(snap['board'])} 人 · 资金 {snap.get('money')} 金 · {snap.get('level')} 本",
                            "line_start": 1,
                            "line_end": 1,
                            "metrics": {"money": snap.get("money"), "level": snap.get("level"), "hp": snap.get("hp")},
                            "focus_cells": [],
                            "focus_shop_slot": None,
                            "focus_bench_slot": None,
                            "state": snap,
                        }
                    ],
                    "raw_lines": [{"line_no": 1, "ts": snap.get("updated_at") or "", "level": "info", "msg": f"导入快照 {safe_name}"}],
                }
                parsed = {"source_id": source_id, "source_name": safe_name, "sessions": [sess], "total_lines": 1}
            else:
                parsed = parse_live_log_text(content, self.catalog, source_id=source_id, source_name=safe_name)
        else:
            parsed = parse_live_log_text(content, self.catalog, source_id=source_id, source_name=safe_name)

        if not parsed["sessions"]:
            raise ValueError("未能从导入内容中识别出有效的实机日志行，请确认内容来自 StrongholdMAA 运行日志。")

        with self._lock:
            self._uploaded[source_id] = parsed
            self._uploaded.move_to_end(source_id)
            while len(self._uploaded) > MAX_UPLOADED_SOURCES:
                self._uploaded.popitem(last=False)

        return {
            "source_id": source_id,
            "source_name": safe_name,
            "sessions": [_summarize_session(s) for s in parsed["sessions"]],
        }

    def get_live_status(self) -> dict[str, Any]:
        """返回实机实时跟随所需状态（最新会话元信息、当前 ai_memory_state.json 与自检截图时间戳）。"""
        with self._lock:
            live_parsed = self._load_log_file_cached(self.live_log_path, "live_log", "stronghold_maa/debug/agent_live.log")
            latest_sess = live_parsed["sessions"][-1] if live_parsed and live_parsed["sessions"] else None

            live_mem = None
            mem_mtime_ms = 0
            if self.live_mem_path.is_file():
                try:
                    mem_mtime_ms = int(self.live_mem_path.stat().st_mtime * 1000)
                    live_mem = normalize_memory_snapshot(self.live_mem_path.read_text(encoding="utf-8", errors="replace"), self.catalog)
                except OSError:
                    live_mem = None

            live_frame_key = None
            frame_mtime_ms = 0
            if self.live_png_path.is_file():
                try:
                    frame_mtime_ms = int(self.live_png_path.stat().st_mtime * 1000)
                    self._frame_registry["live::last_self_check.png"] = self.live_png_path.resolve()
                    live_frame_key = "live::last_self_check.png"
                except OSError:
                    live_frame_key = None

            log_mtime_ms = 0
            log_size = 0
            if self.live_log_path.is_file():
                try:
                    st = self.live_log_path.stat()
                    log_mtime_ms = int(st.st_mtime * 1000)
                    log_size = st.st_size
                except OSError:
                    pass

            return {
                "has_live_log": self.live_log_path.is_file(),
                "log_mtime_ms": log_mtime_ms,
                "log_size": log_size,
                "latest_session_id": latest_sess["session_id"] if latest_sess else "",
                "latest_session_title": latest_sess["title"] if latest_sess else "",
                "latest_event_count": len(latest_sess["events"]) if latest_sess else 0,
                "live_memory": live_mem,
                "mem_mtime_ms": mem_mtime_ms,
                "live_frame_key": live_frame_key,
                "frame_mtime_ms": frame_mtime_ms,
            }

    def read_frame(self, frame_key: str) -> tuple[bytes, str] | None:
        """严格按白名单字典读取实机截图帧字节流。"""
        key = str(frame_key or "").strip()
        if not key:
            return None
        with self._lock:
            target = self._frame_registry.get(key)
        if target is None or not target.is_file():
            return None
        try:
            raw = target.read_bytes()
        except OSError:
            return None
        mime, _ = mimetypes.guess_type(target.name)
        return raw, mime or "image/png"
