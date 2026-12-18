"""
===============================================================================
奈奈纯规则摆位引擎独立适配层（nana_placement/adapter.py）
===============================================================================

严格隔离：不修改 stronghold_rl_ai 或 stronghold_maa 任何源码，通过组合/子类化方式
提供三种即插即用的集成入口：
  1. NanaPlacer：通用面向对象门面，同时支持 V7/V8 逐格选位与全自由 (col, row, facing) 摆位；
  2. NanaRulePolicy：继承自 StrongholdRulePolicy，仅替换 _pick_v7_placement_tile，
     零侵入升级纯规则机器人的战前摆位；
  3. extract_public_ctx_from_env：仅提取 100% 实机公开可见的摆位上下文，严格零作弊。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    for cand in (here.parent / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
        if (cand / "combat_sim.py").is_file() and (cand / "env.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return


_ensure_imports()

from combat_sim import (  # noqa: E402
    BOARD_COLS,
    CombatUnitSpec,
    MapData,
    PlacedUnit,
    WavePreview,
)
from env import ACT_PLACE_START, StrongholdRLEnv  # noqa: E402
from placer import PRESETS, plan_wave_full, plan_wave_tiles_for_env  # noqa: E402
from rule_policy import StrongholdRulePolicy  # noqa: E402


def extract_public_ctx_from_env(env: StrongholdRLEnv) -> dict[str, Any]:
    """仅提取 100% 公开可见信息（回合、血量、等级、分队、激活盟约与层数、己方售价），绝不读取隐藏刷怪表或 RNG。"""
    counts = env._covenant_counts()
    active_map = dict(env._active_covenants(counts))
    sell_vals: dict[str, int] = {}
    for bu in env.board:
        sell_vals[bu.spec.name] = max(sell_vals.get(bu.spec.name, 0), int(bu.sell_value()))
    return {
        "round_num": int(env.round_num),
        "hp": int(env.hp),
        "level": int(env.level),
        "strategy_id": str(env.strategy_id or ""),
        "active_map": active_map,
        "layers": {k: int(v) for k, v in env.layers.items() if v > 0},
        "sell_vals": sell_vals,
        "difficulty_mode": str(getattr(env, "difficulty_mode", "mode_single_20")),
    }


class NanaPlacer:
    """
    奈奈纯规则摆位统一调用门面。

    - variant: 预设名称（"default" | "fast" | "deep" 等，见 placer.PRESETS）
    - 用法 A（V7/V8 模拟器逐格动作）：
        placer = NanaPlacer(variant="default")
        if env.in_placement_phase:
            action = placer.select_env_tile_action(env, mask)
    - 用法 B（战斗仿真 / 实机 MAA 含朝向与锁格）：
        placed_units = placer.plan_board_layout(
            map_data, units, preview, public_ctx=ctx, locked_board=locked
        )
    """

    def __init__(self, variant: str = "default") -> None:
        if variant not in PRESETS:
            raise ValueError(f"未知摆位预设: {variant}，可选: {sorted(PRESETS.keys())}")
        self.variant = variant
        self._wave_sig: tuple[int, int, int] = (-1, -1, -1)
        self._wave_plan: dict[int, tuple[int, int]] = {}

    def reset(self) -> None:
        """新对局开始时清空波次缓存。"""
        self._wave_sig = (-1, -1, -1)
        self._wave_plan = {}

    def select_env_tile_action(
        self,
        env: StrongholdRLEnv,
        mask: np.ndarray,
        *,
        guard_enabled: bool | None = None,
    ) -> int:
        """在 env.in_placement_phase 阶段返回单个合法摆位动作 ID (28..55)。"""
        step_idx = len(env._placed_this_wave)
        sig = (id(env), int(env.round_num), len(env._pending_place_units))
        if step_idx == 0 or self._wave_sig != sig:
            use_guard = (not bool(env.pure_outcome_reward)) if guard_enabled is None else bool(guard_enabled)
            self._wave_plan = plan_wave_tiles_for_env(
                map_data=env.map_data,
                units=list(env._pending_place_units),
                preview=env.current_preview,
                public_ctx=extract_public_ctx_from_env(env),
                variant=self.variant,
                strict_tile_only=True,
                guard_enabled=use_guard,
            )
            self._wave_sig = sig

        if step_idx in self._wave_plan:
            col, row = self._wave_plan[step_idx]
            act = ACT_PLACE_START + row * BOARD_COLS + col
            if 0 <= act < len(mask) and bool(mask[act]):
                return int(act)

        valid = np.flatnonzero(mask)
        if len(valid) == 0:
            raise RuntimeError("动作掩码中无任何合法摆位动作")
        return int(valid[0])

    def plan_board_layout(
        self,
        map_data: MapData,
        units: list[CombatUnitSpec],
        preview: WavePreview,
        *,
        public_ctx: dict[str, Any] | None = None,
        locked_board: dict[tuple[int, int], str] | None = None,
        locked_facings: dict[tuple[int, int], str] | None = None,
    ) -> tuple[PlacedUnit, ...]:
        """直接输出包含 (col, row, facing) 的完整布阵方案（支持实机 MAA locked_board 锁格与已有朝向保留）。"""
        return plan_wave_full(
            map_data=map_data,
            units=units,
            preview=preview,
            public_ctx=public_ctx,
            locked_board=locked_board,
            locked_facings=locked_facings,
            variant=self.variant,
        )


class NanaRulePolicy(StrongholdRulePolicy):
    """
    零侵入纯规则策略包装器：
      - 休整期经济决策 100% 沿用 StrongholdRulePolicy；
      - 仅在战前逐格摆位阶段替换为 NanaPlacer。
    """

    def __init__(self, *args: Any, placement_variant: str = "default", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._nana_placer = NanaPlacer(variant=placement_variant)

    def reset_episode_state(self) -> None:
        super().reset_episode_state()
        self._nana_placer.reset()

    def _pick_v7_placement_tile(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        return self._nana_placer.select_env_tile_action(env, mask)
