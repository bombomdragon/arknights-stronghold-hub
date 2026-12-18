"""gpt6.3Astra规则脚本 · 单人 +20 选阵、运营与逐格摆位。"""
from __future__ import annotations

import numpy as np

from astra_placement import DEFAULT_TRIALS, RulePlan, plan_placement
from env import ACT_END_BALANCED, ACT_PICK_STRAT_START, ACT_UPGRADE, StrongholdRLEnv
from rule_policy import StrongholdRulePolicy


# A standard match bans five of the ten factions. Six preferences suffice.
_FACTIONS = ("维多利亚", "谢拉格", "炎", "叙拉古", "乌萨斯", "伊比利亚")
_STRATEGIES = (
    "band_ioleta", "band_weakness", "band_amedic", "band_amiya", "band_siracusa",
    "band_pith", "band_smith", "band_sarkazb", "band_victoria", "band_bonus",
    "band_cannot", "band_kjerag", "band_mlynar", "band_lmlee", "band_sargon",
)


class AstraRulePolicy(StrongholdRulePolicy):
    """Use the existing legal shop actions, with a solo-specific upgrade tempo."""

    def __init__(self, *, trials: int = DEFAULT_TRIALS):
        super().__init__()
        self.trials = trials
        self.last_plan: RulePlan | None = None

    def reset_episode_state(self) -> None:
        super().reset_episode_state()
        self.last_plan = None

    @staticmethod
    def _solo_target(env: StrongholdRLEnv) -> str | None:
        # Never override a manual focus or guess a faction from an incomplete
        # live ban screen. The base policy can instead follow cards in hand.
        if env.difficulty_mode != "mode_single_20" or env.focus_faction or len(env.banned_core) != 5:
            return None
        return next((f for f in _FACTIONS if f not in env.banned_core), None)

    def _resolve_primary_faction(self, env: StrongholdRLEnv) -> str:
        target = self._solo_target(env)
        if not target:
            return super()._resolve_primary_faction(env)
        self._locked_faction = target
        return target

    def _pick_strategy(self, env: StrongholdRLEnv, mask: np.ndarray) -> int:
        target = self._solo_target(env)
        if not target:
            return super()._pick_strategy(env, mask)
        priority = {
            "维多利亚": ("band_amedic", "band_victoria", "band_weakness", "band_pith",
                       "band_ioleta", "band_siracusa", "band_sarkazb"),
            "谢拉格": ("band_kjerag", "band_amedic"),
            "叙拉古": ("band_amiya", "band_ioleta", "band_siracusa"),
        }.get(target, ()) + _STRATEGIES
        for sid in priority:
            if sid in env.strategy_candidates:
                action = ACT_PICK_STRAT_START + env.strategy_candidates.index(sid)
                if action < len(mask) and mask[action]:
                    return action
        return super()._pick_strategy(env, mask)

    def _plan_rest(self, env, mask, primary, reserve):
        # Unlock T2/T3/T4 in time for their operators to stack. Promotions
        # remain a way to draw T5 while spending on pairs at level four.
        deadlines = (2, 4, 7)
        if (self._solo_target(env) and 1 <= env.level <= len(deadlines)
                and env.round_num >= deadlines[env.level - 1] and mask[ACT_UPGRADE]
                and not env.equip_bag):
            return ACT_UPGRADE, f"提升调度等级，提前解锁{primary}的{env.level + 1}阶干员"
        return super()._plan_rest(env, mask, primary, reserve)

    def _should_upgrade_now(self, env, mask, primary, reserve, scored_buys):
        if self._solo_target(env) and env.level >= 4 and primary not in ("谢拉格", "伊比利亚"):
            return False
        return super()._should_upgrade_now(env, mask, primary, reserve, scored_buys)

    def _pick_posture(self, env, mask):
        if env.enable_tile_placement and self._solo_target(env) and mask[ACT_END_BALANCED]:
            # The following phase chooses each tile. No posture is committed here.
            return ACT_END_BALANCED
        return super()._pick_posture(env, mask)

    def _build_v7_joint_plan(self, env: StrongholdRLEnv) -> dict[int, tuple[int, int]]:
        self.last_plan = plan_placement(
            env.map_data, env._pending_place_units, env.current_preview, env.round_num,
            catalog=env.catalog.waves, combat_kwargs=env.build_combat_kwargs() if self.trials else {},
            hp=env.hp, trials=self.trials,
        )
        return {i: (p.col, p.row) for i, p in enumerate(self.last_plan.placed)}
