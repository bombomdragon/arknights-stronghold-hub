"""剖析 v3_fixed100_g.json 中各阵营败局的精确阵容、装备与策略细节（仅用于开发集 90000..90099）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_WS = _PKG.parent
for p in (_WS, _PKG, _WS / "stronghold_rl_ai"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from env import StrongholdRLEnv
from full_rule_agent import NanaFullRulePolicy


def main() -> None:
    eps = json.loads((_PKG / "results" / "v3_fixed100_g.json").read_text(encoding="utf-8"))["episodes"]
    data_dir = _WS / "stronghold_rl_ai" / "data"

    for fac in ("维多利亚", "叙拉古", "谢拉格", "萨尔贡", "乌萨斯", "炎"):
        fl = [x for x in eps if x["target_faction"] == fac and not x["cleared_r14"]]
        wl = [x for x in eps if x["target_faction"] == fac and x["cleared_r14"]]
        if not fl:
            continue
        print(f"\n=== {fac}: WIN={len(wl)} / FAIL={len(fl)} ({100*len(wl)/(len(wl)+len(fl)):.1f}%) ===")
        if wl:
            print("  WIN avg :", {k: round(sum(x[k] for x in wl) / len(wl), 2) for k in ("level", "core_layers", "elites", "equips", "ethan_flips")})
        print("  FAIL avg:", {k: round(sum(x[k] for x in fl) / len(fl), 2) for k in ("end_round", "level", "core_layers", "elites", "equips", "r14_boss_dmg", "ethan_flips")})
        for x in fl[:6]:
            s = x["seed"]
            e = StrongholdRLEnv(data_dir=data_dir, seed=s, difficulty_mode="mode_single_20", enable_tile_placement=True)
            e.reset(seed=s)
            p = NanaFullRulePolicy(placement_variant="fast")
            while not e.done:
                e.step(p.select_action(e))
            b_str = ",".join(u.spec.name + ("*" if u.elite else "") + f"[{len(u.equips)}]" for u in e.board)
            bc = e._covenant_counts(e.board)
            am = dict(e._active_covenants(bc))
            act_str = ",".join(f"{k}{v}" for k, v in sorted(am.items()))
            print(
                f"    s={s} st={x['strategy']:13s} R={x['end_round']:2d} hp={x['end_hp']:2d} lv={x['level']} "
                f"lay={x['core_layers']:3d} el={x['elites']} eq={x['equips']:2d} d14={x['r14_boss_dmg']:.2f} | "
                f"{act_str} | {b_str}"
            )


if __name__ == "__main__":
    main()
