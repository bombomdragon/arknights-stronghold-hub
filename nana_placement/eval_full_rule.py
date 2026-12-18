"""
奈奈纯规则全接管脚本（NanaFullRulePolicy）多进程评测与深度诊断脚本。
支持在开发集 (fixed100: 90000..90099 / dev2: 95000..95099) 迭代调优，
以及在官方 200 局公平裁判 (fixed100 + unseen100: 202600..202699) 上验收。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent
_WORKSPACE = _PKG_DIR.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for p in (_WORKSPACE, _RL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _resolve_rl_dir() -> Path:
    for cand in (_WORKSPACE / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
        if (cand / "env.py").is_file():
            return cand
    raise FileNotFoundError("未找到 stronghold_rl_ai/env.py")


def _run_one_episode(args: tuple[int, str, bool, str, str | None]) -> dict[str, Any]:
    seed, variant, raw_mode, policy_kind, rl_dir_str = args
    rl_dir = Path(rl_dir_str)
    if str(rl_dir) not in sys.path:
        sys.path.insert(0, str(rl_dir))
    if str(_WORKSPACE) not in sys.path:
        sys.path.insert(0, str(_WORKSPACE))

    from env import StrongholdRLEnv

    env = StrongholdRLEnv(
        data_dir=rl_dir / "data",
        seed=seed,
        difficulty_mode="mode_single_20",
        enable_tile_placement=True,
        pure_outcome_reward=raw_mode,
    )
    env.reset(seed=seed)

    if policy_kind == "nana":
        if str(_PKG_DIR) not in sys.path:
            sys.path.insert(0, str(_PKG_DIR))
        try:
            from nana_placement.full_rule_agent import NanaFullRulePolicy
        except ImportError:
            from full_rule_agent import NanaFullRulePolicy  # type: ignore[no-redef]
        pol: Any = NanaFullRulePolicy(placement_variant=variant)
    elif policy_kind == "old_rule":
        from rule_policy import StrongholdRulePolicy
        pol = StrongholdRulePolicy()
    else:
        raise ValueError(f"Unknown policy_kind: {policy_kind}")

    t0 = time.perf_counter()
    steps = 0
    last_info: dict[str, Any] = {}
    while not env.done and steps < 2500:
        act = pol.select_action(env)
        _, _, done, _, last_info = env.step(act)
        steps += 1

    elapsed = time.perf_counter() - t0
    bc_end = env._covenant_counts(env.board)
    act_end = dict(env._active_covenants(bc_end))
    top_core = max(env.catalog.core_covenants, key=lambda c: (bc_end.get(c, 0), env.layers.get(c, 0)))
    target_used = getattr(pol, "_locked_faction", None) or top_core
    cleared_r14 = bool(last_info.get("real_r14_cleared", False))
    cleared_r15 = bool(last_info.get("r15_boss_cleared", False) and (not last_info.get("died_by_r14", False)) and env.hp > 0)
    cleared_rounds = 15 if cleared_r15 else (14 if cleared_r14 else max(0, int(env.round_num) - (0 if env.hp > 0 else 1)))

    return {
        "seed": seed,
        "cleared_r14": cleared_r14,
        "cleared_r15": cleared_r15,
        "cleared_rounds": cleared_rounds,
        "end_round": int(env.round_num),
        "end_hp": int(env.hp),
        "level": int(env.level),
        "strategy": str(env.strategy_id),
        "target_faction": str(target_used),
        "top_core": str(top_core),
        "has_6core": bool(act_end.get(top_core, 0) >= 2),
        "core_layers": int(env.layers.get(top_core, 0)),
        "elites": int(sum(1 for u in env.board if u.elite)),
        "equips": int(sum(len(u.equips) for u in env.board)),
        "deploy_cap": int(env.deploy_cap),
        "r14_boss_dmg": float(last_info.get("r14_boss_dmg_ratio", 0.0) or 0.0),
        "r15_boss_dmg": float(last_info.get("r15_boss_dmg_ratio", 0.0) or 0.0),
        "ethan_flips": int(last_info.get("ethan_flips", 0) or 0),
        "steps": steps,
        "elapsed_s": round(elapsed, 3),
    }


def summarize_results(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(rows)
    r14 = sum(1 for r in rows if r["cleared_r14"])
    r15 = sum(1 for r in rows if r["cleared_r15"])
    avg_rd = sum(r["cleared_rounds"] for r in rows) / n
    avg_lv = sum(r["level"] for r in rows) / n
    avg_lay = sum(r["core_layers"] for r in rows) / n
    avg_el = sum(r["elites"] for r in rows) / n
    avg_eq = sum(r["equips"] for r in rows) / n
    has6_pct = 100.0 * sum(1 for r in rows if r["has_6core"]) / n
    avg_t = sum(r["elapsed_s"] for r in rows) / n

    print(f"\n==================== {label} (N={n}) ====================")
    print(
        f"  R14 Clear: {r14}/{n} ({100.0 * r14 / n:.1f}%) | "
        f"R15 Clear: {r15}/{n} ({100.0 * r15 / n:.1f}%) | "
        f"AvgClearedRd: {avg_rd:.2f}"
    )
    print(
        f"  AvgLv: {avg_lv:.2f} | 6-Core%: {has6_pct:.1f}% | "
        f"CoreLayers: {avg_lay:.1f} | Elites: {avg_el:.2f} | "
        f"Equips: {avg_eq:.2f} | Time/Ep: {avg_t:.2f}s"
    )

    # 阵营明细
    by_fac: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_fac[r["target_faction"]].append(r)
    print("  [By Faction]")
    for fac, grp in sorted(by_fac.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        w14 = sum(1 for x in grp if x["cleared_r14"])
        w15 = sum(1 for x in grp if x["cleared_r15"])
        lay = sum(x["core_layers"] for x in grp) / len(grp)
        lv = sum(x["level"] for x in grp) / len(grp)
        h6 = 100.0 * sum(1 for x in grp if x["has_6core"]) / len(grp)
        print(
            f"    {fac:6s}: {len(grp):3d}g | R14={w14:2d} ({100*w14/len(grp):5.1f}%) | "
            f"R15={w15:2d} ({100*w15/len(grp):5.1f}%) | Lv={lv:.1f} 6C={h6:4.0f}% Lay={lay:5.1f}"
        )

    # 策略明细
    by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_st[r["strategy"]].append(r)
    print("  [By Strategy]")
    for st_id, grp in sorted(by_st.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        w14 = sum(1 for x in grp if x["cleared_r14"])
        w15 = sum(1 for x in grp if x["cleared_r15"])
        print(
            f"    {st_id:15s}: {len(grp):3d}g | R14={w14:2d} ({100*w14/len(grp):5.1f}%) | R15={w15:2d} ({100*w15/len(grp):5.1f}%)"
        )

    # 死亡回合分布
    deaths = Counter(r["end_round"] for r in rows if not r["cleared_r14"])
    if deaths:
        d_str = ", ".join(f"R{rd}:{cnt}" for rd, cnt in sorted(deaths.items()))
        print(f"  [Death Rounds (non-R14 clear)]: {d_str}")

    # 赢局 vs R14失败 vs 提前暴毙 对比诊断
    wins = [r for r in rows if r["cleared_r14"]]
    l14 = [r for r in rows if (not r["cleared_r14"]) and r["end_round"] >= 14]
    learly = [r for r in rows if (not r["cleared_r14"]) and r["end_round"] < 14]
    def _avg_line(grp: list[dict[str, Any]], tag: str) -> str:
        if not grp:
            return f"    {tag:14s}: 0g"
        return (
            f"    {tag:14s}: {len(grp):3d}g | Lv={sum(x['level'] for x in grp)/len(grp):.2f} "
            f"6C={100*sum(x['has_6core'] for x in grp)/len(grp):4.0f}% "
            f"Lay={sum(x['core_layers'] for x in grp)/len(grp):5.1f} "
            f"El={sum(x['elites'] for x in grp)/len(grp):.2f} "
            f"Eq={sum(x['equips'] for x in grp)/len(grp):4.1f} "
            f"Eth={sum(x['ethan_flips'] for x in grp)/len(grp):.2f} "
            f"Dmg14={sum(x['r14_boss_dmg'] for x in grp)/len(grp):.2f}"
        )
    print("  [Win vs Fail Breakdown]")
    print(_avg_line(wins, "WIN_R14"))
    print(_avg_line(l14, "FAIL_AT_R14+"))
    print(_avg_line(learly, "DIE_BEFORE_R14"))

    return {
        "label": label,
        "n": n,
        "r14_clear": r14,
        "r14_rate": round(100.0 * r14 / n, 2),
        "r15_clear": r15,
        "r15_rate": round(100.0 * r15 / n, 2),
        "avg_cleared_rounds": round(avg_rd, 3),
        "avg_level": round(avg_lv, 3),
        "has_6core_pct": round(has6_pct, 2),
        "avg_core_layers": round(avg_lay, 2),
        "avg_elites": round(avg_el, 2),
        "avg_equips": round(avg_eq, 2),
        "death_rounds": dict(sorted(deaths.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-start", type=int, default=90000)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--variant", type=str, default="fast", choices=["default", "fast"])
    ap.add_argument("--raw", action="store_true", help="pure_outcome_reward=True (无护栏纯胜负)")
    ap.add_argument("--policy", type=str, default="nana", choices=["nana", "old_rule"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    rl_dir = _resolve_rl_dir()
    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    tasks = [(s, args.variant, args.raw, args.policy, str(rl_dir)) for s in seeds]

    t0 = time.perf_counter()
    if args.workers <= 1 or len(tasks) <= 2:
        rows = [_run_one_episode(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
            rows = list(ex.map(_run_one_episode, tasks))
    wall = time.perf_counter() - t0

    mode_tag = "RAW" if args.raw else "GUARDED"
    label = f"{args.policy}({args.variant}) [{mode_tag}] seeds={args.seed_start}..{args.seed_start + args.episodes - 1}"
    summary = summarize_results(rows, label)
    summary["wall_s"] = round(wall, 2)
    print(f"  Total Wall Time: {wall:.2f}s (workers={args.workers})")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"summary": summary, "episodes": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Saved -> {out_p}")


if __name__ == "__main__":
    main()
