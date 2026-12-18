"""覆盖从 ArkHarness 吸纳的四大核心能力的回归测试：
1. 本地攻略 RAG 检索与局面体检 (agent/guide_rag.py)
2. 候选阵容合法性校验 + AlphaArk placement-scorer 神经网络打分对比 (agent/lineup_eval.py)
3. 实机难例帧脱敏归档与环形缓存管理 (agent/regression_archive.py)
4. 标准 MCP stdio Server (JSON-RPC 2.0) 与 Web HTTP 新增接口端到端验证 (mcp_server.py, web_ui.py)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib import request

import numpy as np

_MAA_ROOT = Path(__file__).resolve().parents[1]
_HUB_ROOT = _MAA_ROOT.parent
if str(_HUB_ROOT) not in sys.path:
    sys.path.insert(0, str(_HUB_ROOT))
if str(_MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAA_ROOT))

import web_ui
from agent.guide_rag import query_guide
from agent.lineup_eval import evaluate_lineup_plans
from agent.regression_archive import archive_hard_case, list_regression_cases
from mcp_server import McpContext, handle_jsonrpc_message


class AbsorbedFeaturesTests(unittest.TestCase):
    def test_guide_rag_queries_strategy_job_change_and_board_diag(self) -> None:
        r1 = query_guide("变形同构体 维式重锤", top_k=4)
        self.assertTrue(r1["ok"])
        self.assertTrue(r1["matches"])
        joined1 = "\n".join(m["title"] + " " + m["snippet"] for m in r1["matches"])
        self.assertIn("维多利亚", joined1)

        r2 = query_guide(
            "莱塔尼亚 奥术",
            round_num=8,
            board_names=["霜叶", "卡达", "摆渡人"],
            top_k=4,
        )
        self.assertTrue(r2["ok"])
        self.assertIn("R8", r2["round_advice"])
        self.assertIsNotNone(r2["board_diagnostics"])
        self.assertTrue(any("医疗" in w for w in r2["board_diagnostics"]["warnings"]))
        self.assertIn("莱塔尼亚", r2["brief_text"])

    def test_lineup_evaluator_scores_candidates_and_catches_illegal_cells(self) -> None:
        # m06 沙漠（沼泽）：挑选合法格与非法格各构造一套候选方案 + AlphaArk 基线对比
        from stronghold_rl_ai.env import StrongholdRLEnv

        env = StrongholdRLEnv()
        m = env.catalog.maps["m06"]
        melee_cells = sorted((c, r) for (c, r), t in m.tiles.items() if not t.is_high and not t.is_sealed_ground)
        high_cells = sorted((c, r) for (c, r), t in m.tiles.items() if t.is_high)
        self.assertGreaterEqual(len(melee_cells), 2)
        self.assertGreaterEqual(len(high_cells), 1)

        valid_plan = {
            "label": "manual_valid",
            "placements": [
                {"name": "摆渡人", "col": melee_cells[0][0], "row": melee_cells[0][1], "facing": "right"},
                {"name": "霜叶", "col": melee_cells[1][0], "row": melee_cells[1][1], "facing": "right"},
                {"name": "卡达", "col": high_cells[0][0], "row": high_cells[0][1], "facing": "right"},
            ],
        }
        invalid_plan = {
            "label": "manual_illegal",
            "placements": [
                # 近战干员放高台 + 越界坐标
                {"name": "摆渡人", "col": high_cells[0][0], "row": high_cells[0][1], "facing": "right"},
                {"name": "霜叶", "col": 99, "row": 99, "facing": "right"},
                {"name": "卡达", "col": high_cells[0][0], "row": high_cells[0][1], "facing": "right"},
            ],
        }
        res = evaluate_lineup_plans(
            {
                "map_id": "m06",
                "round_num": 8,
                "units": [
                    {"name": "摆渡人", "elite": True},
                    {"name": "霜叶", "elite": False},
                    {"name": "卡达", "elite": False},
                ],
                "plans": [invalid_plan, valid_plan],
                "include_alpha_ark_baseline": True,
            }
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["scorer_enabled"])
        self.assertEqual(len(res["ranked_plans"]), 3)
        # 合法方案必须排在非法方案前面
        self.assertTrue(res["ranked_plans"][0]["valid"])
        self.assertIsInstance(res["ranked_plans"][0]["neural_score"], float)
        self.assertFalse(res["ranked_plans"][-1]["valid"])
        self.assertEqual(res["ranked_plans"][-1]["label"], "manual_illegal")
        self.assertTrue(res["ranked_plans"][-1]["errors"])
        # R8 无医疗应给出提醒
        self.assertTrue(any("医疗" in w for w in res["roster_summary"]["warnings"]))

    def test_regression_archive_permanent_and_ring_buffer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = np.zeros((40, 80, 3), dtype=np.uint8)
            img[:, :, 1] = 180

            r_perm = archive_hard_case(
                root=root,
                image=img,
                tag="money_digit_7",
                observed={"money": None},
                expected={"money": 7},
                note="R7 买卡后余额7漏读",
                permanent=True,
            )
            self.assertTrue(r_perm["ok"])
            self.assertTrue(r_perm["has_frame"])
            self.assertTrue((root / r_perm["relative_dir"] / "frame.png").is_file())
            self.assertTrue((root / r_perm["relative_dir"] / "case.json").is_file())

            cases = list_regression_cases(root=root, permanent=True)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0]["expected"]["money"], 7)

            # 环形缓存 max_cases=2
            for idx in range(3):
                archive_hard_case(
                    root=root,
                    image=img,
                    tag=f"pause_{idx}",
                    note=f"auto_{idx}",
                    permanent=False,
                    max_cases=2,
                )
            temp_cases = list_regression_cases(root=root, permanent=False)
            self.assertEqual(len(temp_cases), 2)

    def test_mcp_server_protocol_and_stdio_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = McpContext(root=Path(tmp))

            init_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, ctx)
            self.assertEqual(init_r["result"]["serverInfo"]["name"], "stronghold-hub")

            self.assertIsNone(
                handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}, ctx)
            )

            list_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, ctx)
            names = {t["name"] for t in list_r["result"]["tools"]}
            self.assertEqual(
                names,
                {
                    "stronghold_get_state",
                    "stronghold_wait_turn",
                    "stronghold_submit_plan",
                    "stronghold_query_guide",
                    "stronghold_evaluate_lineup",
                    "stronghold_archive_regression",
                },
            )

            guide_r = handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "stronghold_query_guide", "arguments": {"query": "谢拉格", "round_num": 6}},
                },
                ctx,
            )
            self.assertFalse(guide_r["result"]["isError"])
            self.assertTrue(guide_r["result"]["structuredContent"]["ok"])

            # 测试 submit_plan 正确调用 submit_relay_plan(payload, root)
            plan_r = handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "stronghold_submit_plan",
                        "arguments": {
                            "request_id": "r2-q1-test",
                            "strategy_note": "MCP 下发测试",
                            "plan": [{"action": 22, "reason": "结束"}],
                        },
                    },
                },
                ctx,
            )
            self.assertFalse(plan_r["result"]["isError"])
            self.assertEqual(plan_r["result"]["structuredContent"]["queued_steps"], 1)

            # 真实子进程 stdio 协议冒烟验证
            lines = "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 11,
                            "method": "tools/call",
                            "params": {
                                "name": "stronghold_query_guide",
                                "arguments": {"query": "莱塔尼亚", "top_k": 2},
                            },
                        }
                    ),
                ]
            ) + "\n"
            proc = subprocess.run(
                [sys.executable, str(_MAA_ROOT / "mcp_server.py"), "--root", tmp],
                input=lines,
                text=True,
                capture_output=True,
                timeout=15,
                check=True,
            )
            out_msgs = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
            self.assertEqual([m["id"] for m in out_msgs], [10, 11])
            self.assertTrue(out_msgs[1]["result"]["structuredContent"]["ok"])

    def test_web_ui_new_absorbed_http_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            srv = web_ui.create_server("127.0.0.1", 0)
            srv.controller.root_dir = tmp_root
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"

                def post_json(path: str, body: dict) -> dict:
                    req = request.Request(
                        f"{base}{path}",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    return json.loads(request.urlopen(req, timeout=10).read().decode("utf-8"))

                g = post_json("/api/guide/query", {"query": "萨尔贡", "round_num": 5})
                self.assertTrue(g["ok"])
                self.assertIn("R5", g["round_advice"])

                ev = post_json(
                    "/api/lineup/evaluate",
                    {"map_id": "m01", "round_num": 4, "units": ["霜叶", "卡达", "摆渡人"]},
                )
                self.assertTrue(ev["ok"])
                self.assertTrue(ev["ranked_plans"])

                ar = post_json(
                    "/api/regression/archive",
                    {"tag": "http_test", "note": "api test", "observed": {"money": 7}, "permanent": True},
                )
                self.assertTrue(ar["ok"])

                lst = json.loads(request.urlopen(f"{base}/api/regression/cases?permanent=1", timeout=5).read().decode("utf-8"))
                self.assertTrue(lst["ok"])
                self.assertEqual(len(lst["cases"]), 1)
                self.assertEqual(lst["cases"][0]["tag"], "http_test")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
