"""AlphaArk / Cloud LLM / Hybrid 大脑与 Web UI 端到端集成测试。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib import request

import numpy as np

os.environ["STRONGHOLD_TEST_NO_DEVICES"] = "1"

_MAA_ROOT = Path(__file__).resolve().parent.parent
_HUB_ROOT = _MAA_ROOT.parent
_RL_ROOT = _HUB_ROOT / "stronghold_rl_ai"
for _p in (str(_MAA_ROOT), str(_RL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.llm_brain import LlmConfig, LlmStrongholdBrain  # noqa: E402
from agent.onnx_brain import OnnxStrongholdBrain  # noqa: E402
from combat_sim import can_place_unit_on_tile  # noqa: E402
from env import ACT_BUY_START, ACT_END_BALANCED, ACT_REFRESH, ShopCard, UnitInst  # noqa: E402
import web_ui  # noqa: E402


class AlphaArkAndLlmBrainTests(unittest.TestCase):
    def _setup_rest_env(self, brain: OnnxStrongholdBrain) -> None:
        brain.begin_rest_turn(1)
        brain.env.money = 6
        brain.env.level = 1
        brain.env.upgrade_cost = 4
        brain.env.map_data = brain.env.catalog.maps["m06"]
        op0 = brain.env.catalog.operators["陨星"]
        op1 = brain.env.catalog.operators["卡达"]
        op2 = brain.env.catalog.operators["慕斯"]
        brain.env.shop = [
            ShopCard(slot=0, kind="operator", name=op0.name, tier=op0.tier, price=2, bought=False, op_spec=op0),
            ShopCard(slot=1, kind="operator", name=op1.name, tier=op1.tier, price=2, bought=False, op_spec=op1),
            ShopCard(slot=2, kind="operator", name=op2.name, tier=op2.tier, price=2, bought=False, op_spec=op2),
            ShopCard(slot=3, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=4, kind="operator", name="", tier=1, price=99, bought=True),
            ShopCard(slot=5, kind="operator", name="", tier=1, price=99, bought=True),
        ]

    def test_alpha_ark_econ_strategy_placement_and_fork(self) -> None:
        brain = OnnxStrongholdBrain(brain_mode="alpha_ark")
        self.assertIn("AlphaArk", brain.active_engine_name)
        self.assertTrue(brain.uses_alpha_ark_placement())

        # 开局优先锁定「复奏」(band_bonus)
        strat, score = brain.predict_opening_strategy(["band_amiya", "band_bonus", "band_pith"])
        self.assertEqual(strat, "band_bonus")
        self.assertGreater(score, 0.0)

        self._setup_rest_env(brain)
        # 演练预览 fork 不应深拷贝 PyTorch 模型
        forked = brain.fork_for_preview()
        self.assertIs(forked._alpha_econ, brain._alpha_econ)
        self.assertIs(forked._alpha_placer, brain._alpha_placer)

        act, val = brain.predict_action()
        mask = brain.env.action_mask()
        self.assertTrue(bool(mask[act]))
        self.assertIn("AlphaArk econ-v0.3.0", brain.last_decision.get("reason", ""))

        # 加入 3 名干员检验站位合法性
        for nm in ("陨星", "卡达", "慕斯"):
            brain.env.board.append(UnitInst(spec=brain.env.catalog.operators[nm]))
        placed = brain.plan_board_deployment()
        self.assertEqual(len(placed), 3)
        self.assertIn("AlphaArk placement-v0.1.0", brain.last_lookahead_note)
        seen_cells = set()
        for pu in placed:
            tile = brain.env.map_data.tiles[(pu.col, pu.row)]
            self.assertTrue(can_place_unit_on_tile(pu.unit, tile))
            self.assertNotIn((pu.col, pu.row), seen_cells)
            seen_cells.add((pu.col, pu.row))

    def test_llm_macro_queue_replan_and_fallback(self) -> None:
        calls: list[str] = []

        def fake_caller(cfg: LlmConfig, sys_p: str, user_p: str) -> tuple[str, float]:
            calls.append(user_p)
            resp = json.dumps({
                "strategy_note": "先买陨星和卡达，再结束休整",
                "plan": [
                    {"action": ACT_BUY_START + 0, "reason": "买陨星"},
                    {"action": ACT_BUY_START + 1, "reason": "买卡达"},
                    {"action": ACT_END_BALANCED, "reason": "结束"},
                ],
            }, ensure_ascii=False)
            return resp, 12.5

        brain = OnnxStrongholdBrain(brain_mode="llm")
        brain._llm_brain = LlmStrongholdBrain(LlmConfig(model="mock-llm"), caller=fake_caller)
        self._setup_rest_env(brain)

        # 第 1 步调用 API，返回 3 步宏计划
        a1, _ = brain.predict_action()
        self.assertEqual(a1, ACT_BUY_START + 0)
        self.assertEqual(len(calls), 1)
        brain.apply_shadow_action(a1)

        # 第 2、3 步命中宏队列，0 次新 API 调用！
        a2, _ = brain.predict_action()
        self.assertEqual(a2, ACT_BUY_START + 1)
        self.assertEqual(len(calls), 1)
        brain.apply_shadow_action(a2)

        a3, _ = brain.predict_action()
        self.assertEqual(a3, ACT_END_BALANCED)
        self.assertEqual(len(calls), 1)
        self.assertEqual(brain._llm_brain.total_queue_hits, 2)

        # 异常兜底测试：API 报错时无缝回退至规则引擎，不崩溃
        def broken_caller(cfg: LlmConfig, sys_p: str, user_p: str) -> tuple[str, float]:
            raise RuntimeError("simulated network timeout")

        brain._llm_brain = LlmStrongholdBrain(LlmConfig(model="broken"), caller=broken_caller)
        self._setup_rest_env(brain)
        fb_act, _ = brain.predict_action()
        self.assertTrue(bool(brain.env.action_mask()[fb_act]))
        self.assertIn("回退", brain.last_decision.get("reason", ""))

    def test_hybrid_brain_combines_llm_econ_and_alpha_ark_placement(self) -> None:
        def fake_caller(cfg: LlmConfig, sys_p: str, user_p: str) -> tuple[str, float]:
            return json.dumps({
                "strategy_note": "混合模式：LLM拿核心卡，AlphaArk摆阵",
                "plan": [{"action": ACT_BUY_START + 2, "reason": "买前排慕斯"}],
            }), 8.0

        brain = OnnxStrongholdBrain(brain_mode="hybrid")
        brain._llm_brain = LlmStrongholdBrain(LlmConfig(model="hybrid-mock"), caller=fake_caller)
        self.assertTrue(brain.uses_alpha_ark_placement())
        self._setup_rest_env(brain)

        act, _ = brain.predict_action()
        self.assertEqual(act, ACT_BUY_START + 2)
        brain.apply_shadow_action(act)
        brain.env.board.append(UnitInst(spec=brain.env.catalog.operators["陨星"]))
        placed = brain.plan_board_deployment()
        self.assertGreaterEqual(len(placed), 1)
        self.assertIn("AlphaArk placement-v0.1.0", brain.last_lookahead_note)

    def test_web_ui_endpoints_and_html_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "llm_config.json"
            # 临时把默认配置路径指向 tmp，避免污染用户本机配置
            import agent.llm_brain as lb
            orig_path = lb.DEFAULT_CONFIG_PATH
            lb.DEFAULT_CONFIG_PATH = cfg_file
            srv = web_ui.create_server("127.0.0.1", 0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                meta = json.loads(request.urlopen(f"{base}/api/meta", timeout=5).read().decode("utf-8"))
                brain_ids = [b["id"] for b in meta["brain_modes"]]
                for need in ("alpha_ark", "hybrid", "llm", "onnx", "rule", "astra", "nana"):
                    self.assertIn(need, brain_ids)

                # POST 保存配置 + GET 核对脱敏
                payload = json.dumps({
                    "provider": "openai",
                    "base_url": "https://api.deepseek.com/v1",
                    "model": "deepseek-chat",
                    "api_key": "sk-test-secret-123456",
                }).encode("utf-8")
                req = request.Request(f"{base}/api/llm-config", data=payload, headers={"Content-Type": "application/json"}, method="POST")
                saved = json.loads(request.urlopen(req, timeout=5).read().decode("utf-8"))
                self.assertTrue(saved["ok"])
                self.assertTrue(saved["config"]["has_api_key"])
                self.assertNotIn("sk-test-secret-123456", json.dumps(saved))

                html = request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
                self.assertIn('value="alpha_ark"', html)
                self.assertIn('value="hybrid"', html)
                self.assertIn('value="llm"', html)
                self.assertIn('id="llmConfigCard"', html)
            finally:
                srv.shutdown()
                srv.server_close()
                lb.DEFAULT_CONFIG_PATH = orig_path

    def test_monotonic_level_and_zero_upgrade_cost_guard(self) -> None:
        from agent.vision import LiveScreenState

        brain = OnnxStrongholdBrain(brain_mode="alpha_ark")
        brain.begin_rest_turn(10)
        s1 = LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=10, money=11, level=3, upgrade_cost=9)
        brain.sync_live_state(s1)
        self.assertEqual(brain.env.level, 3)
        self.assertEqual(brain.env.upgrade_cost, 9)

        # 模拟乌萨斯主题把 III 误读成 II 且升本费误读为 0
        s2 = LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=10, money=8, level=2, upgrade_cost=0)
        brain.sync_live_state(s2)
        self.assertEqual(brain.env.level, 3)
        self.assertEqual(brain.env.upgrade_cost, 9)

    def test_relay_brain_http_roundtrip_and_custom_placement(self) -> None:
        from agent.relay_brain import RelayStrongholdBrain

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            srv = web_ui.create_server("127.0.0.1", 0)
            srv.controller.root_dir = tmp_root
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                brain = OnnxStrongholdBrain(brain_mode="relay")
                brain._relay_brain = RelayStrongholdBrain(root=tmp_root, timeout_sec=5.0, poll_interval=0.05)
                self._setup_rest_env(brain)

                # 演练预览分叉不阻塞
                forked = brain.fork_for_preview()
                f_act, _ = forked.predict_action()
                self.assertTrue(bool(forked.env.action_mask()[f_act]))

                # 在后台线程里运行实机决策等待，在主线程通过 HTTP GET / POST 下发 2 步宏决策 + 自定义落位
                result_holder: dict[str, object] = {}

                def run_decide() -> None:
                    result_holder["step1"] = brain.predict_action()

                worker = threading.Thread(target=run_decide, daemon=True)
                worker.start()

                # 轮询 GET /api/relay/state 拿到 waiting_plan
                rel_state = None
                for _ in range(60):
                    st = json.loads(request.urlopen(f"{base}/api/relay/state", timeout=3).read().decode("utf-8"))
                    if st.get("status") == "waiting_plan":
                        rel_state = st
                        break
                    import time
                    time.sleep(0.05)
                self.assertIsNotNone(rel_state)
                self.assertTrue(rel_state["legal_actions"])
                self.assertIsNotNone(rel_state["alpha_ark_hint"])

                plan_body = json.dumps({
                    "request_id": rel_state["request_id"],
                    "strategy_note": "先买陨星和卡达，陨星锁(1,2)朝右",
                    "plan": [
                        {"action": ACT_BUY_START + 0, "reason": "买陨星"},
                        {"action": ACT_BUY_START + 1, "reason": "买卡达"},
                        {"action": ACT_END_BALANCED, "reason": "结束"},
                    ],
                    "placement_engine": "alpha_ark",
                    "placements": [{"name": "陨星", "col": 1, "row": 2, "facing": "right"}],
                }).encode("utf-8")
                req = request.Request(
                    f"{base}/api/relay/plan",
                    data=plan_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                resp = json.loads(request.urlopen(req, timeout=3).read().decode("utf-8"))
                self.assertTrue(resp["ok"])
                self.assertEqual(resp["queued_steps"], 3)

                worker.join(timeout=5.0)
                self.assertFalse(worker.is_alive())
                a1, _ = result_holder["step1"]  # type: ignore[misc]
                self.assertEqual(a1, ACT_BUY_START + 0)
                brain.apply_shadow_action(a1)

                # 第 2、3 步 0ms 命中本地宏队列，不再阻塞
                a2, _ = brain.predict_action()
                self.assertEqual(a2, ACT_BUY_START + 1)
                brain.apply_shadow_action(a2)

                a3, _ = brain.predict_action()
                self.assertEqual(a3, ACT_END_BALANCED)
                self.assertEqual(brain._relay_brain.total_queue_hits, 2)

                # 验证自定义落位固定陨星在 (1, 2, right)，其余（卡达、慕斯）由 AlphaArk 补摆
                brain.env.board.append(UnitInst(spec=brain.env.catalog.operators["慕斯"]))
                placed = brain.plan_board_deployment()
                by_nm = {p.unit.name: p for p in placed}
                self.assertEqual((by_nm["陨星"].col, by_nm["陨星"].row, by_nm["陨星"].facing), (1, 2, "right"))
                self.assertIn("慕斯", by_nm)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_relay_queue_survives_bought_card_clearance_and_clears_on_new_card(self) -> None:
        from agent.relay_brain import RelayStrongholdBrain
        from agent.vision import LiveScreenState, ShopSlotReading

        with tempfile.TemporaryDirectory() as tmp:
            brain = OnnxStrongholdBrain(brain_mode="relay")
            brain._relay_brain = RelayStrongholdBrain(root=Path(tmp), timeout_sec=1.0, poll_interval=0.05)
            self._setup_rest_env(brain)

            # 预置 3 步队列：买 #0 -> 买 #1 -> 结束
            brain._relay_brain._last_phase_key, brain._relay_brain._last_shop_cards = brain._relay_brain._shop_sig(brain.env)
            brain._relay_brain._queue = [
                (ACT_BUY_START + 0, "买陨星"),
                (ACT_BUY_START + 1, "买卡达"),
                (ACT_END_BALANCED, "结束"),
            ]

            a1, _ = brain.predict_action()
            self.assertEqual(a1, ACT_BUY_START + 0)
            brain.apply_shadow_action(a1)

            # 模拟实机下一帧 sync_live_state：已买槽位 #0 从商店消失（name=""），只剩 #1 卡达
            cur_round = int(brain.env.round_num)
            st_after = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                shop_expanded=True,
                round_num=cur_round,
                money=4,
                level=1,
                upgrade_cost=4,
                shop_cards={
                    1: ShopSlotReading(slot=1, name="卡达", price=2, kind="operator"),
                },
            )
            brain.sync_live_state(st_after)
            self.assertEqual(brain.env.shop[0].name, "")
            self.assertEqual(brain.env.shop[1].name, "卡达")

            # 队列必须保留（子集缩减不清空），0ms 直接弹出 #1 和结束，且未触发任何重问
            a2, _ = brain.predict_action()
            self.assertEqual(a2, ACT_BUY_START + 1)
            brain.apply_shadow_action(a2)
            a3, _ = brain.predict_action()
            self.assertEqual(a3, ACT_END_BALANCED)
            self.assertEqual(brain._relay_brain.total_queue_hits, 3)
            self.assertEqual(brain._relay_brain.total_relays, 0)

            # 若商店刷新出新卡（非子集），队列必须清空
            brain._relay_brain._queue = [(ACT_END_BALANCED, "旧计划")]
            st_refreshed = LiveScreenState(
                width=1280,
                height=720,
                is_rest_phase=True,
                shop_expanded=True,
                round_num=cur_round,
                money=4,
                level=1,
                upgrade_cost=4,
                shop_cards={
                    2: ShopSlotReading(slot=2, name="霜叶", price=2, kind="operator"),
                },
            )
            brain.sync_live_state(st_refreshed)
            phase_key, cards_set = brain._relay_brain._shop_sig(brain.env)
            self.assertFalse(cards_set.issubset(brain._relay_brain._last_shop_cards))

    def test_purchase_observe_visual_triple_proof_when_money_ocr_none(self) -> None:
        from types import SimpleNamespace
        import numpy as np
        from agent.main import _ShopPurchase
        from agent.vision import ShopSlotReading

        def make_attempt(debit_val):
            owner = SimpleNamespace(
                _purchase_debit=lambda *a, **kw: debit_val,
                vision=SimpleNamespace(
                    has_detail_panel=lambda frame: False,
                    purchase_card_vacated=lambda before, frame, card: True,
                ),
            )
            att = object.__new__(_ShopPurchase)
            att.owner = owner
            att.context = None
            att.vision = owner.vision
            att.card = ShopSlotReading(slot=5, name="吉星", price=3, kind="operator")
            att.balance = 10
            att.price = 3
            att.paid = True
            att.k = 1.0
            att.label = "卡位#5「吉星」"
            att.operator = True
            att.visible = True
            att.live = True
            att.before_slots = {0, 1}
            att.may_merge = False
            att._slots = lambda frame: {0, 1, 9}
            att._changed = lambda frame: True
            att._selected = lambda frame: None
            att.before = np.zeros((10, 10, 3), dtype=np.uint8)
            return att

        frame = np.ones((10, 10, 3), dtype=np.uint8) * 50
        # debit=None 时第 1 帧仍等待二次确认，第 2 帧在原卡消失+卡面变化+唯一新增槽三证齐全下放行
        att_none = make_attempt(None)
        self.assertFalse(att_none._observe(frame, attempt=1).confirmed)
        r2 = att_none._observe(frame, attempt=2)
        self.assertTrue(r2.confirmed)
        self.assertEqual(r2.new_slot, 9)

        # debit=False（明确未扣款）时绝不放行
        att_false = make_attempt(False)
        self.assertFalse(att_false._observe(frame, attempt=2).confirmed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
