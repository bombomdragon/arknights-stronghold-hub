"""
奈奈纯规则全接管引擎（NanaFullRulePolicy）单元测试与零作弊静态审计。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_WORKSPACE = _PKG_DIR.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for p in (_WORKSPACE, _RL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from env import StrongholdRLEnv  # noqa: E402
from nana_placement.full_rule_agent import NanaFullRulePolicy  # noqa: E402


class TestNanaFullRulePolicy(unittest.TestCase):
    def test_ast_zero_cheating_and_isolation_audit(self) -> None:
        """静态 AST 审计：零 ML 导入、零第三方脚本耦合、零隐藏状态作弊。"""
        src_path = _PKG_DIR / "full_rule_agent.py"
        code = src_path.read_text(encoding="utf-8")
        tree = ast.parse(code, filename=str(src_path))

        forbidden_imports = {
            "torch", "onnx", "onnxruntime", "tensorflow", "sklearn",
            "astra_rules", "astra_placement", "teacher", "rule_policy", "model",
            "random",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertNotIn(top, forbidden_imports, f"禁止导入: {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                self.assertNotIn(top, forbidden_imports, f"禁止导入: {node.module}")

        forbidden_attrs = {
            "current_spawns",
            "rng",
            "_equipment_rng",
            "_pool_rng",
            "simulate_wave_combat",
            "search_lookahead_placement",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_attrs, f"禁止访问隐藏/作弊属性: {node.attr}")
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_attrs, f"禁止引用隐藏/作弊符号: {node.id}")

    def test_determinism_and_full_episode_legality(self) -> None:
        """确定性校验 + 完整单局跑通（纯胜负 Raw 与 Guarded 双模式合法无报错）。"""
        data_dir = _RL_DIR / "data"
        traces: list[list[int]] = []
        for _ in range(2):
            env = StrongholdRLEnv(
                data_dir=data_dir,
                seed=90000,
                difficulty_mode="mode_single_20",
                enable_tile_placement=True,
                pure_outcome_reward=True,
            )
            env.reset(seed=90000)
            policy = NanaFullRulePolicy(placement_variant="fast")
            acts: list[int] = []
            steps = 0
            while not env.done and steps < 2000:
                mask = env.action_mask()
                act = policy.select_action(env)
                self.assertTrue(0 <= act < len(mask) and bool(mask[act]), f"非法动作 {act}")
                acts.append(act)
                env.step(act)
                steps += 1
            self.assertTrue(env.done, "对局未在 2000 步内正常结束")
            traces.append(acts)
        self.assertEqual(traces[0], traces[1], "纯规则引擎必须是 100% 确定性的")

    def test_focus_faction_honored_when_unbanned(self) -> None:
        """显式指定专精阵营且未被 Ban 时，目标阵营应锁定为该阵营。"""
        data_dir = _RL_DIR / "data"
        env = StrongholdRLEnv(
            data_dir=data_dir,
            seed=90001,
            difficulty_mode="mode_single_20",
            enable_tile_placement=True,
        )
        env.reset(seed=90001)
        open_fac = next(c for c in env.catalog.core_covenants if c not in env.banned_core)
        policy = NanaFullRulePolicy(placement_variant="fast", focus_faction=open_fac)
        if env.in_strategy_pick:
            env.step(policy.select_action(env))
        self.assertEqual(policy._resolve_target_faction(env), open_fac)


if __name__ == "__main__":
    unittest.main(verbosity=2)
