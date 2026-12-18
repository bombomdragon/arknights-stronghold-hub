"""在开发集 (90000..90400) 上测定 V5 四本五精锐引擎在各核心阵营的真实实力天梯（每阵营 30 局未 Ban 开发种子）。"""
from __future__ import annotations

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_PKG = Path(__file__).resolve().parent
_WS = _PKG.parent
for p in (_WS, _PKG, _WS / "stronghold_rl_ai"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _run_one(args: tuple[int, str, str]) -> dict[str, Any]:
    seed, fac, rl_dir_str = args
    rl_dir = Path(rl_dir_str)
    for p in (_WS, _PKG, rl_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from env import StrongholdRLEnv
    from full_rule_agent import NanaFullRulePolicy

    env = StrongholdRLEnv(
        data_dir=rl_dir / "data",
        seed=seed,
        difficulty_mode="mode_single_20",
        enable_tile_placement=True,
        pure_outcome_reward=False,
        focus_faction=fac,
    )
    env.reset(seed=seed)
    pol = NanaFullRulePolicy(placement_variant="fast", focus_faction=fac)
    info: dict[str, Any] = {}
    while not env.done:
        _, _, _, _, info = env.step(pol.select_action(env))
    bc = env._covenant_counts(env.board)
    am = dict(env._active_covenants(bc))
    return {
        "fac": fac,
        "r14": bool(info.get("real_r14_cleared", False)),
        "r15": bool(info.get("r15_boss_cleared", False) and not info.get("died_by_r14", False) and env.hp > 0),
        "lv": env.level,
        "el": sum(1 for u in env.board if u.elite),
        "eq": sum(len(u.equips) for u in env.board),
        "lay": env.layers.get(fac, 0),
        "c6": am.get(fac, 0) >= 2,
        "dmg14": float(info.get("r14_boss_dmg_ratio", 0.0) or 0.0),
    }


def main() -> None:
    from env import StrongholdRLEnv
    rl_dir = _WS / "stronghold_rl_ai"
    e0 = StrongholdRLEnv(data_dir=rl_dir / "data", seed=90000)
    factions = list(e0.catalog.core_covenants)
    tasks: list[tuple[int, str, str]] = []
    for fac in factions:
        cnt = 0
        for s in range(90000, 90500):
            e0.reset(seed=s)
            if fac not in e0.banned_core:
                tasks.append((s, fac, str(rl_dir)))
                cnt += 1
                if cnt >= 30:
                    break
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_run_one, tasks))
    by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_f[r["fac"]].append(r)
    print("\n=== V5 Per-Faction True Power Ladder (30 unbanned dev seeds each) ===")
    for fac, grp in sorted(by_f.items(), key=lambda kv: (-sum(x["r14"] for x in kv[1]), -sum(x["r15"] for x in kv[1]))):
        w14 = sum(x["r14"] for x in grp)
        w15 = sum(x["r15"] for x in grp)
        print(
            f"  {fac:6s}: R14={w14:2d}/{len(grp)} ({100*w14/len(grp):5.1f}%) | "
            f"R15={w15:2d}/{len(grp)} ({100*w15/len(grp):5.1f}%) | "
            f"Lv={sum(x['lv'] for x in grp)/len(grp):.2f} El={sum(x['el'] for x in grp)/len(grp):.2f} "
            f"Eq={sum(x['eq'] for x in grp)/len(grp):4.1f} Lay={sum(x['lay'] for x in grp)/len(grp):5.1f} "
            f"6C={100*sum(x['c6'] for x in grp)/len(grp):3.0f}% Dmg14={sum(x['dmg14'] for x in grp)/len(grp):.2f}"
        )


if __name__ == "__main__":
    main()
