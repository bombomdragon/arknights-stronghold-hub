"""
===============================================================================
独立纯规则摆位基准评测与波次配对诊断框架（nana_placement/bench_harness.py）
===============================================================================

严格隔离设计：
  - 仅以只读方式导入 stronghold_rl_ai（combat_sim / env / model / checkpoint_config / rule_policy）；
  - 不修改任何现有训练、推理或 MAA 文件；
  - 提供两套完全公平、可复现的评测轴：
      1) [Axis A] 全对局同经济换摆位评测（Full-Episode Placement Swap）：
         休整期（选策/买卡/升本/刷店/卖人/穿装）100% 由同一已训练 ML 模型（或纯规则经济）执行，
         仅在 in_placement_phase（动作 28..55）替换不同摆位策略，支持 Guard 开启与 RAW 零护栏双模式！
      2) [Axis B] 同盘面精确配对波次评测（Paired-State Wave Benchmark）：
         从真实 ML 对局抽取完全相同的波次快照（map / units / spawns / combat_kwargs / preview / round /
         ml_cells / public_ctx），在完全相同的随机数种子下正面对比各摆位器（Tile-Only 与 Full Facing 双模式），
         彻底消除长局经济分叉噪声，并支持逐波失利归因分析！
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _resolve_rl_dir() -> Path:
    here = Path(__file__).resolve().parent
    cands = [
        here.parent / "stronghold_rl_ai",
        Path(r"D:\stronghold_rl_ai"),
    ]
    for c in cands:
        if (c / "combat_sim.py").is_file() and (c / "env.py").is_file():
            return c
    raise FileNotFoundError("未找到只读依赖目录 stronghold_rl_ai")


RL_DIR = _resolve_rl_dir()
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from checkpoint_config import evaluation_kwargs, load_model  # noqa: E402
from combat_sim import (  # noqa: E402
    BOARD_COLS,
    CombatUnitSpec,
    MapData,
    PlacedUnit,
    PlacementSummary,
    TacticalPlacer,
    WavePreview,
    can_place_unit_on_tile,
    load_maps,
    search_lookahead_placement,
    simulate_wave_combat,
)
from env import ACT_PLACE_START, StrongholdRLEnv  # noqa: E402
from rule_policy import StrongholdRulePolicy  # noqa: E402


# ---------------------------------------------------------------------------
# 公开状态提取器（绝不读取 env.current_spawns 或 env.rng！）
# ---------------------------------------------------------------------------
def extract_public_placement_ctx(env: StrongholdRLEnv) -> dict[str, Any]:
    """仅从 env 中提取实机 100% 公开可见的摆位上下文，严禁读取隐藏波次 spawns 或 rng。"""
    counts = env._covenant_counts()
    active_map = dict(env._active_covenants(counts))
    # 整备区是否持有高价值可卖/转职等公开信息（供旅骨身前位参考）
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


# ---------------------------------------------------------------------------
# 摆位器适配器集合
# ---------------------------------------------------------------------------
class TilePlacerAdapter:
    """统一接口：给定 env（处于 in_placement_phase），返回动作 ID (28..55)。"""

    name: str = "base"

    def reset_episode(self) -> None:
        pass

    def select_tile_action(self, env: StrongholdRLEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        raise NotImplementedError


class TacticalRecommendAdapter(TilePlacerAdapter):
    """原仓库 TacticalPlacer.recommend_cell_for_unit（旧版单步贪心基线）。"""

    def __init__(self, posture: str = "auto"):
        self.posture = posture
        self.name = f"tactical_{posture}"

    def select_tile_action(self, env: StrongholdRLEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        idx = len(env._placed_this_wave)
        if idx < len(env._pending_place_units):
            cur_u = env._pending_place_units[idx]
            pos = self.posture
            if pos == "auto":
                pos = "boss_push" if env.current_preview.is_boss else "blue_turtle"
            rec = TacticalPlacer.recommend_cell_for_unit(
                env.map_data,
                cur_u,
                env._placed_this_wave,
                posture=pos,
                has_flying=env.current_preview.has_flying,
                has_healer=any(u.is_healer for u in env._pending_place_units),
            )
            if rec is not None:
                act = ACT_PLACE_START + rec.row * BOARD_COLS + rec.col
                if act < len(mask) and mask[act]:
                    return act
        valid = np.flatnonzero(mask)
        return int(valid[0])


class OldRuleV7Adapter(TilePlacerAdapter):
    """原仓库 StrongholdRulePolicy._pick_v7_placement_tile（旧版 4 步启发式基线）。"""

    name = "old_rule_v7"

    def __init__(self):
        self._rp = StrongholdRulePolicy()

    def reset_episode(self) -> None:
        self._rp.reset_episode_state()

    def select_tile_action(self, env: StrongholdRLEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        return int(self._rp._pick_v7_placement_tile(env, mask))


class NanaRuleAdapter(TilePlacerAdapter):
    """奈奈新一代纯规则联合摆位引擎适配器（通过动态导入 placer.py）。"""

    def __init__(self, variant: str = "default"):
        self.variant = variant
        self.name = f"nana_{variant}"
        self._plan_sig: tuple[int, int, int] = (-1, -1, -1)
        self._plan_cells: dict[int, tuple[int, int]] = {}

    def reset_episode(self) -> None:
        self._plan_sig = (-1, -1, -1)
        self._plan_cells = {}

    def select_tile_action(self, env: StrongholdRLEnv, obs: np.ndarray, mask: np.ndarray) -> int:
        from placer import plan_wave_tiles_for_env  # noqa: E402

        step_idx = len(env._placed_this_wave)
        sig = (id(env), env.round_num, len(env._pending_place_units))
        if step_idx == 0 or self._plan_sig != sig:
            pub_ctx = extract_public_placement_ctx(env)
            self._plan_cells = plan_wave_tiles_for_env(
                map_data=env.map_data,
                units=list(env._pending_place_units),
                preview=env.current_preview,
                public_ctx=pub_ctx,
                variant=self.variant,
                strict_tile_only=True,
                guard_enabled=not bool(env.pure_outcome_reward),
            )
            self._plan_sig = sig

        if step_idx in self._plan_cells:
            c, r = self._plan_cells[step_idx]
            act = ACT_PLACE_START + r * BOARD_COLS + c
            if 0 <= act < len(mask) and bool(mask[act]):
                return act

        valid = np.flatnonzero(mask)
        return int(valid[0])


def build_placer_adapter(spec: str) -> TilePlacerAdapter | None:
    if spec == "ml":
        return None
    if spec == "old_rule_v7":
        return OldRuleV7Adapter()
    if spec.startswith("tactical_"):
        return TacticalRecommendAdapter(posture=spec[len("tactical_") :])
    if spec == "nana" or spec.startswith("nana_"):
        variant = "default" if spec == "nana" else spec[len("nana_") :]
        return NanaRuleAdapter(variant=variant)
    raise ValueError(f"未知摆位策略: {spec}")


# ---------------------------------------------------------------------------
# Axis A: 全对局同经济换摆位评测（支持 GPU 批量推理）
# ---------------------------------------------------------------------------
def eval_full_episodes(
    *,
    econ_source: str,
    placer_spec: str,
    seed_base: int,
    num_episodes: int,
    force_raw_placement: bool = False,
    difficulty_mode_override: str | None = None,
    r14_primary_override: bool | None = None,
    focus_faction_override: str | None = None,
    batch_envs: int = 24,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """
    在完全相同种子集上运行完整 15 回合对局：
      - econ_source: ML checkpoint 路径，或 "rule_policy"
      - placer_spec: "ml" | "old_rule_v7" | "tactical_auto" | "tactical_blue_turtle" | "nana" | "nana_<variant>"
      - force_raw_placement: True 时开启 pure_outcome_reward=True，关闭 env 的 Guard A/B/C/D 护栏，纯测原始选格实力！
    """
    t0 = time.perf_counter()
    data_dir = RL_DIR / "data"
    use_ml_econ = econ_source != "rule_policy"
    model = None
    device = None
    env_kwargs: dict[str, Any]

    if use_ml_econ:
        import torch

        device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
        ckpt = torch.load(econ_source, map_location=device, weights_only=False)
        meta = ckpt.get("meta") or {}
        eval_kw = evaluation_kwargs(ckpt)
        focus = focus_faction_override if focus_faction_override is not None else meta.get("focus_faction")
        excl = tuple(str(x) for x in (meta.get("exclude_factions") or ()) if str(x).strip())
        strats = tuple(str(x) for x in (meta.get("allowed_strategies") or ()) if str(x).strip())
        env_kwargs = dict(
            data_dir=data_dir,
            focus_faction=focus,
            exclude_factions=excl,
            allowed_strategies=strats or None,
            stage2_focus_weight=float(meta.get("stage2_focus_weight", 0.0) or 0.0),
            greedy_stack_mode=bool(meta.get("greedy_stack_mode", False)),
            enable_tile_placement=True,
            enable_v8_obs=bool(eval_kw["enable_v8_obs"]),
            force_strategy=meta.get("force_strategy") or None,
            force_strategy_prob=float(meta.get("force_strategy_prob", 0.0) or 0.0),
            upgrade_elite_gate=bool(meta.get("upgrade_elite_gate", False)),
            pure_outcome_reward=True if force_raw_placement else bool(meta.get("pure_outcome_reward", False)),
            stack_boss_reward=bool(eval_kw.get("stack_boss_reward", False)),
            smooth_boss_reward=bool(eval_kw.get("smooth_boss_reward", False)),
            difficulty_mode=difficulty_mode_override or str(eval_kw.get("difficulty_mode", "mode_single_20")),
            negative_hp_penalty=bool(eval_kw.get("negative_hp_penalty", False)),
            r14_primary_clear=r14_primary_override if r14_primary_override is not None else bool(eval_kw.get("r14_primary_clear", True)),
            boss_hp_scale=1.0,
        )
        model = load_model(ckpt, device)
        model.eval()
    else:
        env_kwargs = dict(
            data_dir=data_dir,
            focus_faction=focus_faction_override,
            enable_tile_placement=True,
            enable_v8_obs=False,
            pure_outcome_reward=bool(force_raw_placement),
            difficulty_mode=difficulty_mode_override or "mode_single_20",
            r14_primary_clear=True if r14_primary_override is None else bool(r14_primary_override),
            boss_hp_scale=1.0,
        )

    batch_n = max(1, min(int(batch_envs), int(num_episodes))) if use_ml_econ else 1
    envs = [StrongholdRLEnv(**env_kwargs) for _ in range(batch_n)]
    adapters = [build_placer_adapter(placer_spec) for _ in range(batch_n)]
    econ_rules = [None if use_ml_econ else StrongholdRulePolicy() for _ in range(batch_n)]

    obs_dim = envs[0].obs_dim
    num_actions = envs[0].num_actions
    cur_obs = np.zeros((batch_n, obs_dim), dtype=np.float32)
    cur_mask = np.zeros((batch_n, num_actions), dtype=np.bool_)
    active = np.ones(batch_n, dtype=np.bool_)
    ep_seeds = [0] * batch_n
    ep_wave_holds = [0] * batch_n
    ep_waves_total = [0] * batch_n
    ep_place_ms = [0.0] * batch_n
    ep_place_waves = [0] * batch_n
    last_rounds = [0] * batch_n

    next_ep = 0
    for i in range(batch_n):
        s = seed_base + next_ep
        next_ep += 1
        ep_seeds[i] = s
        if adapters[i] is not None:
            adapters[i].reset_episode()
        if econ_rules[i] is not None:
            econ_rules[i].reset_episode_state()
        o, info = envs[i].reset(seed=s)
        cur_obs[i] = o
        cur_mask[i] = info["action_mask"]
        last_rounds[i] = envs[i].round_num

    records: list[dict[str, Any]] = []

    if use_ml_econ:
        import torch

        amp_ok = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
        with torch.no_grad():
            while bool(active.any()):
                # 拆分为需要 ML 推理的槽位和由规则摆位器接管的槽位
                ml_slots: list[int] = []
                rule_actions: dict[int, int] = {}
                for slot_i in np.flatnonzero(active):
                    si = int(slot_i)
                    env = envs[si]
                    if env.in_placement_phase and adapters[si] is not None:
                        tp0 = time.perf_counter()
                        rule_actions[si] = adapters[si].select_tile_action(env, cur_obs[si], cur_mask[si])
                        ep_place_ms[si] += (time.perf_counter() - tp0) * 1000.0
                        if len(env._placed_this_wave) == 0:
                            ep_place_waves[si] += 1
                    else:
                        ml_slots.append(si)

                acts_map: dict[int, int] = dict(rule_actions)
                if ml_slots:
                    idx_arr = np.asarray(ml_slots, dtype=np.int64)
                    obs_t = torch.from_numpy(cur_obs[idx_arr]).to(device)
                    mask_t = torch.from_numpy(cur_mask[idx_arr]).to(device)
                    if amp_ok:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, _ = model(obs_t, mask_t)
                    else:
                        logits, _ = model(obs_t, mask_t)
                    ml_acts = torch.argmax(logits, dim=-1).cpu().numpy()
                    for k, si in enumerate(ml_slots):
                        acts_map[si] = int(ml_acts[k])

                for si, act in acts_map.items():
                    env = envs[si]
                    was_placing = env.in_placement_phase
                    o, _r, done, _, info = env.step(act)
                    if was_placing and not env.in_placement_phase:
                        ep_waves_total[si] += 1
                        if env.last_combat is not None and env.last_combat.leaks == 0:
                            ep_wave_holds[si] += 1
                    if done:
                        records.append({
                            "seed": ep_seeds[si],
                            "map_id": env.map_data.map_id,
                            "cleared": bool(info.get("cleared", False)),
                            "r14_cleared": bool(info.get("r14_boss_cleared", False)),
                            "r15_cleared": bool(info.get("r15_boss_cleared", False)),
                            "r14_boss_dmg": float(info.get("r14_boss_dmg_ratio", 0.0)),
                            "r15_boss_dmg": float(info.get("r15_boss_dmg_ratio", 0.0)),
                            "round": int(env.round_num),
                            "hp": int(env.hp),
                            "hp_damage_taken": int(info.get("hp_damage_taken", 0)),
                            "leaks": int(info.get("leaks", 0)),
                            "level": int(env.level),
                            "ranged_deaths": int(env.total_ranged_deaths),
                            "core_layers": int(info.get("core_layers", 0)),
                            "wave_holds": ep_wave_holds[si],
                            "waves_total": ep_waves_total[si],
                            "place_ms": ep_place_ms[si],
                            "place_waves": ep_place_waves[si],
                        })
                        ep_wave_holds[si] = 0
                        ep_waves_total[si] = 0
                        ep_place_ms[si] = 0.0
                        ep_place_waves[si] = 0
                        if next_ep < num_episodes:
                            s = seed_base + next_ep
                            next_ep += 1
                            ep_seeds[si] = s
                            if adapters[si] is not None:
                                adapters[si].reset_episode()
                            o_new, info_new = env.reset(seed=s)
                            cur_obs[si] = o_new
                            cur_mask[si] = info_new["action_mask"]
                        else:
                            active[si] = False
                    else:
                        cur_obs[si] = o
                        cur_mask[si] = info["action_mask"]
    else:
        env = envs[0]
        econ_rp = econ_rules[0]
        adp = adapters[0]
        for ep_i in range(num_episodes):
            s = seed_base + ep_i
            econ_rp.reset_episode_state()
            if adp is not None:
                adp.reset_episode()
            o, info = env.reset(seed=s)
            done = False
            wh, wt, pms, pw = 0, 0, 0.0, 0
            while not done:
                mask = info["action_mask"]
                was_placing = env.in_placement_phase
                if was_placing and adp is not None:
                    tp0 = time.perf_counter()
                    act = adp.select_tile_action(env, o, mask)
                    pms += (time.perf_counter() - tp0) * 1000.0
                    if len(env._placed_this_wave) == 0:
                        pw += 1
                else:
                    act = econ_rp.select_action(env)
                o, _r, done, _, info = env.step(act)
                if was_placing and not env.in_placement_phase:
                    wt += 1
                    if env.last_combat is not None and env.last_combat.leaks == 0:
                        wh += 1
            records.append({
                "seed": s,
                "map_id": env.map_data.map_id,
                "cleared": bool(info.get("cleared", False)),
                "r14_cleared": bool(info.get("r14_boss_cleared", False)),
                "r15_cleared": bool(info.get("r15_boss_cleared", False)),
                "r14_boss_dmg": float(info.get("r14_boss_dmg_ratio", 0.0)),
                "r15_boss_dmg": float(info.get("r15_boss_dmg_ratio", 0.0)),
                "round": int(env.round_num),
                "hp": int(env.hp),
                "hp_damage_taken": int(info.get("hp_damage_taken", 0)),
                "leaks": int(info.get("leaks", 0)),
                "level": int(env.level),
                "ranged_deaths": int(env.total_ranged_deaths),
                "core_layers": int(info.get("core_layers", 0)),
                "wave_holds": wh,
                "waves_total": wt,
                "place_ms": pms,
                "place_waves": pw,
            })

    n = max(1, len(records))
    r14_rows = [r["r14_boss_dmg"] for r in records if r["round"] >= 14 or r["r14_boss_dmg"] > 0]
    total_waves = sum(r["waves_total"] for r in records)
    total_holds = sum(r["wave_holds"] for r in records)
    total_pms = sum(r["place_ms"] for r in records)
    total_pw = sum(r["place_waves"] for r in records)
    per_map: dict[str, dict[str, float]] = {}
    for r in records:
        pm = per_map.setdefault(r["map_id"], {"n": 0, "r14": 0, "r15": 0, "rd": 0.0, "wh": 0, "wt": 0})
        pm["n"] += 1
        pm["r14"] += int(r["r14_cleared"])
        pm["r15"] += int(r["r15_cleared"])
        pm["rd"] += r["ranged_deaths"]
        pm["wh"] += r["wave_holds"]
        pm["wt"] += r["waves_total"]

    return {
        "econ_source": Path(econ_source).parent.parent.name if use_ml_econ else "rule_policy",
        "placer": placer_spec,
        "raw_placement": bool(force_raw_placement),
        "seed_base": seed_base,
        "episodes": len(records),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "clear_rate": sum(r["cleared"] for r in records) / n,
        "r14_clear_rate": sum(r["r14_cleared"] for r in records) / n,
        "r15_clear_rate": sum(r["r15_cleared"] for r in records) / n,
        "r14_boss_dmg_avg": float(np.mean(r14_rows)) if r14_rows else 0.0,
        "avg_round": float(np.mean([r["round"] for r in records])),
        "avg_hp": float(np.mean([r["hp"] for r in records])),
        "avg_level": float(np.mean([r["level"] for r in records])),
        "avg_ranged_deaths": float(np.mean([r["ranged_deaths"] for r in records])),
        "avg_core_layers": float(np.mean([r["core_layers"] for r in records])),
        "wave_hold_rate": total_holds / max(1, total_waves),
        "ms_per_wave": total_pms / max(1, total_pw),
        "per_map": {
            mid: {
                "n": int(v["n"]),
                "r14_rate": round(v["r14"] / max(1, v["n"]), 4),
                "r15_rate": round(v["r15"] / max(1, v["n"]), 4),
                "wave_hold_rate": round(v["wh"] / max(1, v["wt"]), 4),
                "avg_rd": round(v["rd"] / max(1, v["n"]), 2),
            }
            for mid, v in sorted(per_map.items())
        },
        "episode_records": records,
    }


# ---------------------------------------------------------------------------
# Axis B: 真实对局波次快照采集 + 零经济分叉精确配对战斗评测
# ---------------------------------------------------------------------------
def collect_wave_snapshots(
    *,
    ckpt_paths: list[str],
    seed_base: int,
    episodes_per_ckpt: int,
    out_path: Path,
    min_round: int = 1,
    device_str: str = "cuda",
) -> int:
    """
    运行真实 ML 模型，逐波冻结并保存完整战斗快照：
      - map_id, round_num, units, spawns, combat_kwargs, preview, public_ctx
      - ml_cells_raw (ML 原始选格，未经 Guard 改写)
      - ml_cells_guarded (经 env Guard 后的实际格)
      - ml_placed_raw / ml_placed_guarded
      - combat_rng_seed (固定种子确保 100% 同方差配对！)
    """
    import torch

    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    data_dir = RL_DIR / "data"
    snapshots: list[dict[str, Any]] = []

    for ck_idx, ck_path in enumerate(ckpt_paths):
        ckpt = torch.load(ck_path, map_location=device, weights_only=False)
        meta = ckpt.get("meta") or {}
        eval_kw = evaluation_kwargs(ckpt)
        model = load_model(ckpt, device)
        model.eval()
        tag = Path(ck_path).parent.parent.name
        env = StrongholdRLEnv(
            data_dir=data_dir,
            focus_faction=meta.get("focus_faction"),
            exclude_factions=tuple(str(x) for x in (meta.get("exclude_factions") or ()) if str(x).strip()),
            allowed_strategies=tuple(str(x) for x in (meta.get("allowed_strategies") or ()) if str(x).strip()) or None,
            stage2_focus_weight=float(meta.get("stage2_focus_weight", 0.0) or 0.0),
            greedy_stack_mode=bool(meta.get("greedy_stack_mode", False)),
            enable_tile_placement=True,
            enable_v8_obs=bool(eval_kw["enable_v8_obs"]),
            force_strategy=meta.get("force_strategy") or None,
            force_strategy_prob=float(meta.get("force_strategy_prob", 0.0) or 0.0),
            upgrade_elite_gate=bool(meta.get("upgrade_elite_gate", False)),
            pure_outcome_reward=bool(meta.get("pure_outcome_reward", False)),
            difficulty_mode=str(eval_kw.get("difficulty_mode", "mode_single_20")),
            r14_primary_clear=bool(eval_kw.get("r14_primary_clear", True)),
            boss_hp_scale=1.0,
        )
        amp_ok = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())

        with torch.no_grad():
            for ep in range(episodes_per_ckpt):
                ep_seed = seed_base + ep
                obs, info = env.reset(seed=ep_seed)
                done = False
                while not done:
                    mask = info["action_mask"]
                    if not env.in_placement_phase:
                        obs_t = torch.from_numpy(obs[None, :]).to(device)
                        mask_t = torch.from_numpy(mask[None, :]).to(device)
                        if amp_ok:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                logits, _ = model(obs_t, mask_t)
                        else:
                            logits, _ = model(obs_t, mask_t)
                        act = int(torch.argmax(logits[0]).item())
                        obs, _r, done, _, info = env.step(act)
                        continue

                    # 刚进入摆位阶段：记录该波快照并采集 ML 逐格选位（RAW 与 Guarded 双记录）
                    units = list(env._pending_place_units)
                    pub_ctx = extract_public_placement_ctx(env)
                    ckw = env.build_combat_kwargs()
                    spawns = tuple(env.current_spawns)
                    preview = env.current_preview
                    map_id = env.map_data.map_id
                    round_num = int(env.round_num)
                    raw_cells: list[tuple[int, int]] = []
                    guarded_cells: list[tuple[int, int]] = []
                    combat_seed = 700000 + ck_idx * 100000 + ep * 100 + round_num

                    # 同步推进 env 完成 ML 真实摆位
                    while env.in_placement_phase and not done:
                        obs_t = torch.from_numpy(obs[None, :]).to(device)
                        mask_t = torch.from_numpy(mask[None, :]).to(device)
                        if amp_ok:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                logits, _ = model(obs_t, mask_t)
                        else:
                            logits, _ = model(obs_t, mask_t)
                        act = int(torch.argmax(logits[0]).item())
                        row, col = divmod(max(0, act - ACT_PLACE_START), BOARD_COLS)
                        raw_cells.append((col, row))
                        prev_len = len(env._placed_this_wave)
                        obs, _r, done, _, info = env.step(act)
                        if env.in_placement_phase and len(env._placed_this_wave) > prev_len:
                            lp = env._placed_this_wave[-1]
                            guarded_cells.append((lp.col, lp.row))
                        elif (not env.in_placement_phase) and env.last_placement.placed:
                            guarded_cells = [(p.col, p.row) for p in env.last_placement.placed]

                    if round_num >= min_round and len(units) >= 2:
                        snapshots.append({
                            "source": tag,
                            "ep_seed": ep_seed,
                            "map_id": map_id,
                            "round_num": round_num,
                            "units": units,
                            "spawns": spawns,
                            "combat_kwargs": ckw,
                            "preview": preview,
                            "public_ctx": pub_ctx,
                            "ml_raw_cells": raw_cells,
                            "ml_guarded_cells": guarded_cells,
                            "combat_seed": combat_seed,
                        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(snapshots, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[collect] 已保存 {len(snapshots)} 个真实配对波次快照 -> {out_path}", flush=True)
    return len(snapshots)


def _eval_snapshot_chunk(args: tuple[list[dict[str, Any]], list[str], int]) -> list[dict[str, Any]]:
    snaps, methods, lookahead_trials = args
    maps = load_maps(RL_DIR / "data")
    # 延迟导入 placer（仅当请求 nana 方法时）
    has_nana = any(m.startswith("nana") for m in methods)
    plan_tiles_fn = None
    plan_full_fn = None
    if has_nana:
        from placer import plan_wave_full, plan_wave_tiles_for_env  # noqa: E402
        plan_tiles_fn = plan_wave_tiles_for_env
        plan_full_fn = plan_wave_full

    # 旧版 RulePolicy._build_v7_joint_plan 兼容模拟环境壳
    class _MiniEnv:
        def __init__(self, m: MapData, u: list[CombatUnitSpec], pv: WavePreview, rnum: int):
            self.map_data = m
            self._pending_place_units = u
            self.current_preview = pv
            self.round_num = rnum

    old_rp = StrongholdRulePolicy()

    def _cells_to_placed(
        m: MapData,
        units: list[CombatUnitSpec],
        cells: list[tuple[int, int]],
        pv: WavePreview,
        *,
        use_guard: bool,
    ) -> tuple[PlacedUnit, ...]:
        placed: list[PlacedUnit] = []
        has_h = any(u.is_healer for u in units)
        fb = "boss_push" if pv.is_boss else "blue_turtle"
        for i, u in enumerate(units):
            pu = None
            if i < len(cells):
                c, r = cells[i]
                if use_guard:
                    pu = TacticalPlacer.sanitize_and_place_unit(
                        m, u, c, r, placed, posture=fb, has_flying=pv.has_flying, has_healer=has_h
                    )
                else:
                    pu = TacticalPlacer.place_unit_at_cell(m, u, c, r, placed, has_flying=pv.has_flying)
            if pu is None:
                pu = TacticalPlacer.recommend_cell_for_unit(
                    m, u, placed, posture=fb, has_flying=pv.has_flying, has_healer=has_h
                )
            if pu is not None:
                placed.append(pu)
        return tuple(placed)

    out_rows: list[dict[str, Any]] = []
    for sn in snaps:
        m = maps[sn["map_id"]]
        units: list[CombatUnitSpec] = sn["units"]
        spawns = sn["spawns"]
        ckw = dict(sn["combat_kwargs"])
        ckw["rng_seed"] = int(sn["combat_seed"])
        pv: WavePreview = sn["preview"]
        pub_ctx: dict[str, Any] = sn["public_ctx"]
        row: dict[str, Any] = {
            "source": sn["source"],
            "ep_seed": sn["ep_seed"],
            "map_id": sn["map_id"],
            "round_num": sn["round_num"],
            "is_boss": bool(pv.is_boss),
            "has_flying": bool(pv.has_flying),
            "ranged_ratio": float(pv.ranged_ratio),
            "n_units": len(units),
            "active_cores": [k for k, v in pub_ctx.get("active_map", {}).items() if v >= 1],
            "metrics": {},
        }

        ml_seed_pl: PlacementSummary | None = None
        for meth in methods:
            tp0 = time.perf_counter()
            if meth == "ml_raw":
                pl_units = _cells_to_placed(m, units, sn["ml_raw_cells"], pv, use_guard=False)
            elif meth == "ml_guarded":
                pl_units = _cells_to_placed(m, units, sn["ml_guarded_cells"], pv, use_guard=False)
                ml_seed_pl = TacticalPlacer.summarize_placements(m, pl_units)
            elif meth == "tactical_blue_turtle":
                pl_units = TacticalPlacer.place(m, units, posture="blue_turtle", has_flying=pv.has_flying).placed
            elif meth == "tactical_balanced":
                pl_units = TacticalPlacer.place(m, units, posture="balanced", has_flying=pv.has_flying).placed
            elif meth == "tactical_boss_push":
                pl_units = TacticalPlacer.place(m, units, posture="boss_push", has_flying=pv.has_flying).placed
            elif meth == "tactical_auto":
                pos = "boss_push" if pv.is_boss else "blue_turtle"
                pl_units = TacticalPlacer.place(m, units, posture=pos, has_flying=pv.has_flying).placed
            elif meth == "old_rule_v7":
                me = _MiniEnv(m, units, pv, sn["round_num"])
                plan_map = old_rp._build_v7_joint_plan(me)
                cells = [plan_map.get(i, (-1, -1)) for i in range(len(units))]
                pl_units = _cells_to_placed(m, units, cells, pv, use_guard=False)
            elif meth == "nana_tile" or meth.startswith("nana_tile:"):
                var = meth.split(":", 1)[1] if ":" in meth else "default"
                plan_map = plan_tiles_fn(
                    map_data=m, units=units, preview=pv, public_ctx=pub_ctx,
                    variant=var, strict_tile_only=True, guard_enabled=False,
                )
                cells = [plan_map.get(i, (-1, -1)) for i in range(len(units))]
                pl_units = _cells_to_placed(m, units, cells, pv, use_guard=False)
            elif meth == "nana_tile_guarded" or meth.startswith("nana_tile_guarded:"):
                var = meth.split(":", 1)[1] if ":" in meth else "default"
                plan_map = plan_tiles_fn(
                    map_data=m, units=units, preview=pv, public_ctx=pub_ctx,
                    variant=var, strict_tile_only=True, guard_enabled=True,
                )
                cells = [plan_map.get(i, (-1, -1)) for i in range(len(units))]
                pl_units = _cells_to_placed(m, units, cells, pv, use_guard=True)
            elif meth == "nana_full" or meth.startswith("nana_full:"):
                var = meth.split(":", 1)[1] if ":" in meth else "default"
                pl_units = plan_full_fn(
                    map_data=m, units=units, preview=pv, public_ctx=pub_ctx, variant=var,
                )
            elif meth == "oracle_lookahead":
                seed_p = ml_seed_pl or TacticalPlacer.summarize_placements(
                    m, _cells_to_placed(m, units, sn["ml_guarded_cells"], pv, use_guard=False)
                )
                best_p, _ = search_lookahead_placement(
                    m, units, spawns, seed_placement=seed_p, has_flying=pv.has_flying,
                    combat_kwargs=sn["combat_kwargs"], n_trials=lookahead_trials,
                    search_seed=sn["combat_seed"], combat_rng_seed=sn["combat_seed"],
                )
                pl_units = best_p.placed
            else:
                raise ValueError(f"未知配对评测方法: {meth}")

            elapsed_ms = (time.perf_counter() - tp0) * 1000.0
            res = simulate_wave_combat(m, pl_units, spawns, **ckw)
            boss_dmg = (
                max(0.0, min(1.0, 1.0 - float(res.boss_hp_remaining) / max(1.0, float(res.boss_hp_total))))
                if res.boss_total > 0
                else 0.0
            )
            boss_clr = int(res.boss_total > 0 and res.boss_leaks == 0 and res.boss_killed >= res.boss_total)
            witness_total = (
                sum(res.unit_freeze_witness)
                + sum(res.unit_stun_witness)
                + sum(res.unit_kill_witness)
                + sum(res.unit_elem_burst_witness)
                + sum(res.unit_ally_deploy_witness)
                + int(res.aegir_devour_layers)
            )
            row["metrics"][meth] = {
                "hold": int(res.leaks == 0),
                "leaks": int(res.leaks),
                "hp_dmg": int(res.hp_damage),
                "kill_ratio": round(float(res.killed) / max(1, res.total_enemies), 4),
                "ranged_deaths": int(res.ranged_deaths),
                "op_deaths": int(res.operator_deaths),
                "boss_clr": boss_clr,
                "boss_dmg": round(boss_dmg, 4),
                "witness": int(witness_total),
                "ms": round(elapsed_ms, 2),
                "cells": [(p.col, p.row, p.facing) for p in pl_units],
            }
        out_rows.append(row)
    return out_rows


def summarize_paired_rows(rows: list[dict[str, Any]], methods: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {"total_waves": len(rows), "methods": {}, "by_map": {}, "by_bucket": {}}
    buckets = {
        "all": lambda r: True,
        "R1_R9": lambda r: r["round_num"] <= 9,
        "R10_R13": lambda r: 10 <= r["round_num"] <= 13,
        "R14_boss": lambda r: r["round_num"] == 14,
        "R15_boss": lambda r: r["round_num"] == 15,
        "flying": lambda r: r["has_flying"],
        "ranged_hi": lambda r: r["ranged_ratio"] >= 0.30,
    }
    for bname, pred in buckets.items():
        sub = [r for r in rows if pred(r)]
        if not sub:
            continue
        b_res: dict[str, Any] = {"n": len(sub)}
        for m in methods:
            ms = [r["metrics"][m] for r in sub]
            b_res[m] = {
                "hold": round(100.0 * sum(x["hold"] for x in ms) / len(ms), 2),
                "hp_dmg": round(float(np.mean([x["hp_dmg"] for x in ms])), 3),
                "rd": round(float(np.mean([x["ranged_deaths"] for x in ms])), 3),
                "od": round(float(np.mean([x["op_deaths"] for x in ms])), 3),
                "boss_clr": round(100.0 * sum(x["boss_clr"] for x in ms) / len(ms), 2),
                "boss_dmg": round(100.0 * float(np.mean([x["boss_dmg"] for x in ms])), 2),
                "witness": round(float(np.mean([x["witness"] for x in ms])), 2),
                "ms": round(float(np.mean([x["ms"] for x in ms])), 2),
            }
        summary["by_bucket"][bname] = b_res

    summary["methods"] = {m: summary["by_bucket"]["all"][m] for m in methods}

    for mid in sorted({r["map_id"] for r in rows}):
        sub = [r for r in rows if r["map_id"] == mid]
        m_res: dict[str, Any] = {"n": len(sub)}
        for m in methods:
            ms = [r["metrics"][m] for r in sub]
            m_res[m] = {
                "hold": round(100.0 * sum(x["hold"] for x in ms) / len(ms), 2),
                "hp_dmg": round(float(np.mean([x["hp_dmg"] for x in ms])), 3),
                "rd": round(float(np.mean([x["ranged_deaths"] for x in ms])), 3),
            }
        summary["by_map"][mid] = m_res
    return summary


def run_paired_benchmark(
    *,
    snapshot_path: Path,
    methods: list[str],
    workers: int = 10,
    lookahead_trials: int = 20,
    save_json: Path | None = None,
    save_rows_pkl: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with snapshot_path.open("rb") as f:
        snaps: list[dict[str, Any]] = pickle.load(f)

    n = len(snaps)
    w = max(1, min(int(workers), n))
    chunks = [snaps[i::w] for i in range(w)]
    rows: list[dict[str, Any]] = []
    if w == 1:
        rows = _eval_snapshot_chunk((snaps, methods, lookahead_trials))
    else:
        with cf.ProcessPoolExecutor(max_workers=w) as ex:
            for part in ex.map(_eval_snapshot_chunk, [(c, methods, lookahead_trials) for c in chunks]):
                rows.extend(part)

    summary = summarize_paired_rows(rows, methods)
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if save_rows_pkl is not None:
        save_rows_pkl.parent.mkdir(parents=True, exist_ok=True)
        with save_rows_pkl.open("wb") as f:
            pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)
    return summary


def print_paired_table(summary: dict[str, Any], methods: list[str]) -> None:
    print(f"\n=== 配对波次评测汇总（共 {summary['total_waves']} 波 | 耗时 {summary.get('elapsed_sec', 0):.1f}s）===")
    for bname, bdata in summary["by_bucket"].items():
        print(f"\n[{bname}] (n={bdata['n']})")
        print(f"  {'方法':<22s} | {'0漏守住':>7s} | {'均掉血':>6s} | {'均远死':>6s} | {'均总死':>6s} | {'Boss杀':>7s} | {'Boss削血':>8s} | {'叠层目击':>7s} | {'耗时ms':>6s}")
        for m in methods:
            x = bdata[m]
            print(
                f"  {m:<22s} | {x['hold']:6.2f}% | {x['hp_dmg']:6.3f} | {x['rd']:6.3f} | "
                f"{x['od']:6.3f} | {x['boss_clr']:6.2f}% | {x['boss_dmg']:7.2f}% | {x['witness']:7.2f} | {x['ms']:6.2f}"
            )
    print("\n[分地图 0漏守住率 / 均掉血]")
    hdr = f"  {'map':<5s} {'n':>4s} | " + " | ".join(f"{m[:14]:>14s}" for m in methods)
    print(hdr)
    for mid, mdata in summary["by_map"].items():
        vals = " | ".join(f"{mdata[m]['hold']:5.1f}%/{mdata[m]['hp_dmg']:4.2f}" for m in methods)
        print(f"  {mid:<5s} {mdata['n']:4d} | {vals}")


def main() -> int:
    ap = argparse.ArgumentParser(description="奈奈纯规则摆位独立基准评测框架")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="从 ML 模型真实对局中采集配对波次快照")
    p_col.add_argument("--ckpts", nargs="+", required=True)
    p_col.add_argument("--seed-base", type=int, default=90000)
    p_col.add_argument("--episodes", type=int, default=100)
    p_col.add_argument("--min-round", type=int, default=1)
    p_col.add_argument("--out", required=True)

    p_pair = sub.add_parser("paired", help="在冻结波次快照上正面配对评测多个摆位器")
    p_pair.add_argument("--snapshots", required=True)
    p_pair.add_argument("--methods", nargs="+", required=True)
    p_pair.add_argument("--workers", type=int, default=10)
    p_pair.add_argument("--lookahead-trials", type=int, default=20)
    p_pair.add_argument("--out-json", default=None)
    p_pair.add_argument("--out-rows", default=None)

    p_ep = sub.add_parser("episodes", help="全对局同经济换摆位评测")
    p_ep.add_argument("--econ", required=True, help="checkpoint 路径或 rule_policy")
    p_ep.add_argument("--placers", nargs="+", required=True)
    p_ep.add_argument("--seed-base", type=int, default=90000)
    p_ep.add_argument("--episodes", type=int, default=100)
    p_ep.add_argument("--raw", action="store_true", help="关闭 env Guard A/B/C/D 护栏，纯测原始选格")
    p_ep.add_argument("--batch-envs", type=int, default=24)
    p_ep.add_argument("--difficulty", default=None)
    p_ep.add_argument("--out-json", default=None)

    args = ap.parse_args()
    if args.cmd == "collect":
        collect_wave_snapshots(
            ckpt_paths=args.ckpts,
            seed_base=args.seed_base,
            episodes_per_ckpt=args.episodes,
            out_path=Path(args.out),
            min_round=args.min_round,
        )
        return 0

    if args.cmd == "paired":
        summary = run_paired_benchmark(
            snapshot_path=Path(args.snapshots),
            methods=args.methods,
            workers=args.workers,
            lookahead_trials=args.lookahead_trials,
            save_json=Path(args.out_json) if args.out_json else None,
            save_rows_pkl=Path(args.out_rows) if args.out_rows else None,
        )
        print_paired_table(summary, args.methods)
        return 0

    if args.cmd == "episodes":
        all_res: list[dict[str, Any]] = []
        print(
            f"\n=== 全对局同经济换摆位评测（econ={args.econ} | seeds={args.seed_base}..{args.seed_base + args.episodes - 1} "
            f"| raw={args.raw}）==="
        )
        print(f"  {'摆位器':<18s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'ms/波':>6s} | {'耗时':>5s}")
        for pl in args.placers:
            res = eval_full_episodes(
                econ_source=args.econ,
                placer_spec=pl,
                seed_base=args.seed_base,
                num_episodes=args.episodes,
                force_raw_placement=bool(args.raw),
                difficulty_mode_override=args.difficulty,
                batch_envs=args.batch_envs,
            )
            all_res.append({k: v for k, v in res.items() if k != "episode_records"})
            print(
                f"  {pl:<18s} | {100*res['clear_rate']:6.1f}% | {100*res['r15_clear_rate']:6.1f}% | "
                f"{100*res['r14_boss_dmg_avg']:6.1f}% | {100*res['wave_hold_rate']:6.2f}% | "
                f"{res['avg_round']:5.2f} | {res['avg_hp']:5.1f} | {res['avg_ranged_deaths']:6.2f} | "
                f"{res['avg_core_layers']:6.1f} | {res['ms_per_wave']:6.2f} | {res['elapsed_sec']:4.1f}s"
            )
        if args.out_json:
            p_out = Path(args.out_json)
            p_out.parent.mkdir(parents=True, exist_ok=True)
            p_out.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
