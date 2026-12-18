#!/usr/bin/env python3
"""Stronghold Hub 标准 MCP Server (JSON-RPC 2.0 over stdio · MCP 2024-11-05)。

让 Claude Code / Codex / Antigravity / Cursor 等任意 MCP 客户端直接接管《明日方舟》卫戍协议实机对局，
并原生提供攻略 RAG 检索、AlphaArk 神经站位打分对比与难例帧离线回归归档工具。

用法示例：
  python stronghold_maa/mcp_server.py --url http://127.0.0.1:8765
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MAA_ROOT = Path(__file__).resolve().parent
_HUB_ROOT = _MAA_ROOT.parent
_RL_ROOT = _HUB_ROOT / "stronghold_rl_ai"
for _p in (_HUB_ROOT, _MAA_ROOT, _RL_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agent.guide_rag import query_guide
from agent.lineup_eval import evaluate_lineup_plans
from agent.regression_archive import archive_hard_case, list_regression_cases
from agent.relay_brain import read_relay_state, submit_relay_plan

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "stronghold-hub", "version": "1.0.0"}

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "stronghold_get_state",
        "description": "读取当前卫戍协议实机休整期的接力状态（waiting_plan / executing / idle）、完整局面、合法动作列表与 AlphaArk Top-3 参考。",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "stronghold_wait_turn",
        "description": "阻塞等待下一条新的 waiting_plan 休整期决策请求（自动跳过已处理的 after_request_id），到点直接返回完整局面 JSON。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "after_request_id": {"type": "string", "description": "上次已提交的 request_id，避免重复拿到旧请求"},
                "timeout_sec": {"type": "number", "description": "最长等待秒数（默认 120）", "default": 120},
                "poll_interval": {"type": "number", "description": "轮询间隔秒数（默认 0.4）", "default": 0.4},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "stronghold_submit_plan",
        "description": "向正在等待的实机休整期下发多步宏动作队列（买卡/升本/刷新/卖卡/穿装/结束）与布阵引擎/自定义落位。",
        "inputSchema": {
            "type": "object",
            "required": ["request_id", "plan"],
            "properties": {
                "request_id": {"type": "string", "description": "从 stronghold_get_state / wait_turn 获取的 request_id"},
                "strategy_note": {"type": "string", "description": "本回合一句简短战术思路，显示在作战台日志与状态卡"},
                "plan": {
                    "type": "array",
                    "description": "有序宏动作列表，如 [{\"action\": 5, \"reason\": \"买卡达\"}, {\"action\": 22, \"reason\": \"结束休整\"}]",
                    "items": {
                        "type": "object",
                        "required": ["action"],
                        "properties": {
                            "action": {"type": "integer"},
                            "reason": {"type": "string"},
                        },
                    },
                },
                "placement_engine": {
                    "type": "string",
                    "enum": ["alpha_ark", "tactical", "custom"],
                    "default": "alpha_ark",
                },
                "placements": {
                    "type": "array",
                    "description": "可选：自定义锁定格位，其余干员由 placement_engine 自动补位",
                    "items": {
                        "type": "object",
                        "required": ["name", "col", "row"],
                        "properties": {
                            "name": {"type": "string"},
                            "col": {"type": "integer"},
                            "row": {"type": "integer"},
                            "facing": {"type": "string", "enum": ["right", "left", "up", "down"], "default": "right"},
                        },
                    },
                },
                "auto_fallback": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "stronghold_query_guide",
        "description": "检索本地 2.8.01 单人规程攻略库、盟约阈值、干员池、装备效果与变形同构体转职表，并结合当前回合与阵容做体检。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词（如 莱塔尼亚 / 变形同构体 / 维式重锤 / 谢拉格 / 医疗）"},
                "round_num": {"type": "integer", "description": "可选：当前回合 1..15，输出对应升本与经济节奏建议"},
                "board_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可选：当前场上干员名列表，输出盟约统计与缺奶/缺阻挡预警",
                },
                "faction": {"type": "string", "description": "可选：聚焦查询的阵营名"},
                "top_k": {"type": "integer", "default": 5},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "stronghold_evaluate_lineup",
        "description": "校验多套候选站位在指定地图的合法性，并用 AlphaArk placement-scorer-v0.1.0 神经网络与基线方案横向打分对比（~15ms）。",
        "inputSchema": {
            "type": "object",
            "required": ["map_id"],
            "properties": {
                "map_id": {"type": "string", "description": "地图 ID，如 m01 / m04 / m06"},
                "round_num": {"type": "integer", "default": 6},
                "hp": {"type": "integer", "default": 25},
                "level": {"type": "integer", "default": 3},
                "strategy_id": {"type": "string", "default": "band_amedic"},
                "units": {
                    "type": "array",
                    "description": "上场干员列表（字符串或 {name, elite} 对象）",
                    "items": {},
                },
                "plans": {
                    "type": "array",
                    "description": "候选站位方案列表 [{label, placements: [{name, col, row, facing}]}]",
                    "items": {"type": "object"},
                },
                "include_alpha_ark_baseline": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "stronghold_archive_regression",
        "description": "将当前最新实机截图与 OCR 观测/预期脱敏归档到 tests/regression_cases/（或 debug/hard_cases/），供离线单元测试复现修复。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tag": {"type": "string", "description": "短标签（如 money_digit_7 / ursus_round_4）", "default": "ocr_case"},
                "note": {"type": "string", "description": "问题描述与上下文"},
                "observed": {"type": "object", "description": "程序当时读到的 OCR/状态字段"},
                "expected": {"type": "object", "description": "人工确认的正确值"},
                "permanent": {"type": "boolean", "description": "true 写入 tests/regression_cases/，false 写入 debug/hard_cases/", "default": True},
                "list_only": {"type": "boolean", "description": "仅列出已有回归样本而不新建", "default": False},
            },
            "additionalProperties": False,
        },
    },
]


@dataclass
class McpContext:
    root: Path = _MAA_ROOT
    web_url: str = ""

    def _http_get(self, path: str, timeout: float = 5.0) -> dict[str, Any] | None:
        if not self.web_url:
            return None
        try:
            url = f"{self.web_url.rstrip('/')}{path}"
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def _http_post(self, path: str, body: dict[str, Any], timeout: float = 8.0) -> dict[str, Any] | None:
        if not self.web_url:
            return None
        try:
            url = f"{self.web_url.rstrip('/')}{path}"
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def get_state(self) -> dict[str, Any]:
        via_http = self._http_get("/api/relay/state")
        if via_http is not None:
            return via_http
        return read_relay_state(self.root)

    def submit_plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        via_http = self._http_post("/api/relay/plan", payload)
        if via_http is not None:
            return via_http
        return submit_relay_plan(payload, self.root)


def dispatch_tool(name: str, args: dict[str, Any] | None, ctx: McpContext) -> dict[str, Any]:
    a = dict(args or {})
    if name == "stronghold_get_state":
        return ctx.get_state()

    if name == "stronghold_wait_turn":
        after_id = str(a.get("after_request_id") or "").strip()
        timeout_sec = max(0.5, min(600.0, float(a.get("timeout_sec", 120.0))))
        poll_interval = max(0.05, min(5.0, float(a.get("poll_interval", 0.4))))
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            st = ctx.get_state()
            req_id = str(st.get("request_id") or "")
            if st.get("status") == "waiting_plan" and req_id and req_id != after_id:
                return st
            time.sleep(poll_interval)
        return {"ok": False, "timeout": True, "error": f"等待新休整回合超时 ({timeout_sec:.1f}s)"}

    if name == "stronghold_submit_plan":
        return ctx.submit_plan(a)

    if name == "stronghold_query_guide":
        return query_guide(
            str(a.get("query") or ""),
            round_num=int(a["round_num"]) if a.get("round_num") is not None else None,
            board_names=list(a.get("board_names") or []) or None,
            faction=str(a.get("faction") or "") or None,
            top_k=int(a.get("top_k", 5)),
        )

    if name == "stronghold_evaluate_lineup":
        return evaluate_lineup_plans(a)

    if name == "stronghold_archive_regression":
        perm = bool(a.get("permanent", True))
        if a.get("list_only"):
            return {"ok": True, "cases": list_regression_cases(root=ctx.root, permanent=perm)}
        return archive_hard_case(
            root=ctx.root,
            tag=str(a.get("tag") or "ocr_case"),
            observed=a.get("observed") if isinstance(a.get("observed"), dict) else None,
            expected=a.get("expected") if isinstance(a.get("expected"), dict) else None,
            note=str(a.get("note") or ""),
            permanent=perm,
        )

    raise KeyError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any], ctx: McpContext) -> dict[str, Any] | None:
    """处理单条 MCP JSON-RPC 2.0 消息；通知类消息返回 None。"""
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or (method.startswith("notifications/") and req_id is None):
        return None

    def ok_resp(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err_resp(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return ok_resp(
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        )
    if method == "ping":
        return ok_resp({})
    if method == "tools/list":
        return ok_resp({"tools": TOOLS_SPEC})
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        try:
            data = dispatch_tool(tname, targs, ctx)
            return ok_resp(
                {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                    "structuredContent": data,
                    "isError": not bool(data.get("ok", True)),
                }
            )
        except KeyError as exc:
            return err_resp(-32601, str(exc))
        except Exception as exc:
            return ok_resp(
                {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                }
            )

    if req_id is None:
        return None
    return err_resp(-32601, f"Method not found: {method}")


def run_stdio_server(ctx: McpContext) -> None:
    """标准 newline-delimited JSON-RPC 2.0 stdio 循环。"""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_message(msg, ctx)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stronghold Hub MCP stdio server")
    parser.add_argument("--url", default=os.environ.get("STRONGHOLD_WEB_URL", ""), help="可选：正在运行的 Web 作战台地址，如 http://127.0.0.1:8765")
    parser.add_argument("--root", default=str(_MAA_ROOT), help="stronghold_maa 根目录")
    args = parser.parse_args(argv)
    ctx = McpContext(root=Path(args.root), web_url=str(args.url or "").strip())
    run_stdio_server(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
