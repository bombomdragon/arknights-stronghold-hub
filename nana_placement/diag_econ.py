"""本地快速剖析 2.8.01 全 10 阵营干员池、叠层机、装备表，并诊断旧版 StrongholdRulePolicy+NanaPlacer 在 fixed100 的失利根因。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RL_DIR = ROOT / "stronghold_rl_ai"
NANA_DIR = ROOT / "nana_placement"
for p in (str(RL_DIR), str(NANA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from env import GameCatalog, StrongholdRLEnv, STRAT_META  # noqa: E402
from adapter import NanaRulePolicy  # noqa: E402


def dump_catalog_summary() -> None:
    cat = GameCatalog.load(RL_DIR / "data", difficulty_mode="mode_single_20")
    print("=== 1. 各核心阵营卡池分布（仅商店可抽） ===")
    shop_ops = [o for t in range(1, 7) for o in cat.ops_by_tier[t]]
    for fc in cat.core_covenants:
        f_ops = [o for o in shop_ops if fc in o.core_covenants]
        by_t = Counter(o.tier for o in f_ops)
        healers = [o.name for o in f_ops if o.is_healer]
        defenders = [o.name for o in f_ops if o.profession == "重装"]
        aa = [o.name for o in f_ops if o.anti_air]
        stackers = [(o.name, o.tier, [(r[0], r[2]) for r in o.n_stack_rules]) for o in f_ops if o.n_stack_rules]
        print(f"\n[{fc}] 共 {len(f_ops)} 人 | 分阶: {dict(sorted(by_t.items()))}")
        print(f"  全名单: {[(o.tier, o.name, o.profession, o.additional_covenants) for o in sorted(f_ops, key=lambda x: (x.tier, -x.normal_power))]}")
        print(f"  医疗({len(healers)}): {healers} | 重装({len(defenders)}): {defenders} | 对空({len(aa)}): {len(aa)}")
        print(f"  叠层手: {stackers[:8]}")

    print("\n=== 2. 调和干员与特殊理财干员 ===")
    harm = [o for o in shop_ops if "调和" in o.all_covenants]
    print("  调和:", [(o.tier, o.name, o.core_covenants, o.additional_covenants) for o in harm])
    print("  回合基础收入:", dict(sorted(cat.round_income.items())))

    print("\n=== 3. 强力装备按阶汇总 ===")
    for t in range(1, 7):
        eqs = cat.shop_eq_by_tier.get(t, [])
        print(f"  T{t} ({len(eqs)}): {[(e.name, e.price, round(e.offensive_score(),2), round(e.defensive_score(),2)) for e in eqs]}")


def diag_old_rule_on_dev(n_eps: int = 40) -> None:
    print(f"\n=== 4. 诊断旧版 StrongholdRulePolicy + NanaPlacer(fast) 前 {n_eps} 局 (fixed90000) ===")
    env = StrongholdRLEnv(
        data_dir=RL_DIR / "data",
        enable_tile_placement=True,
        enable_v8_obs=False,
        difficulty_mode="mode_single_20",
        r14_primary_clear=True,
        boss_hp_scale=1.0,
    )
    pol = NanaRulePolicy(placement_variant="fast")
    recs = []
    for i in range(n_eps):
        pol.reset_episode_state()
        _obs, info = env.reset(seed=90000 + i)
        done = False
        while not done:
            act = pol.select_action(env)
            _obs, _r, done, _, info = env.step(act)
        counts = env._covenant_counts(env.board)
        act_c = dict(env._active_covenants(counts))
        top_core = max(((c, counts.get(c, 0)) for c in env.catalog.core_covenants), key=lambda x: x[1])
        recs.append({
            "seed": 90000 + i,
            "cleared": bool(info.get("cleared")),
            "r14_dmg": float(info.get("r14_boss_dmg_ratio", 0.0)),
            "round": env.round_num,
            "hp": env.hp,
            "level": env.level,
            "elites": sum(1 for u in env.board if u.elite),
            "equips": sum(len(u.equips) for u in env.board),
            "elite_eq": sum(1 for u in env.board for e in u.equips if e.elite),
            "top_core": top_core,
            "six_core": any(v >= 2 for k, v in act_c.items() if k in env.catalog.core_covenants),
            "layers": int(info.get("core_layers", 0)),
            "strat": env.strategy_id,
            "wasted": env.total_gold_wasted,
            "rd": env.total_ranged_deaths,
        })
    wins = [r for r in recs if r["cleared"]]
    losses = [r for r in recs if not r["cleared"]]
    died_early = [r for r in losses if r["round"] < 14]
    lost_r14 = [r for r in losses if r["round"] >= 14]
    print(f"  总通关: {len(wins)}/{len(recs)} ({100*len(wins)/len(recs):.1f}%) | 早死(<R14): {len(died_early)} | 败于R14 Boss: {len(lost_r14)}")
    for tag, grp in (("胜局", wins), ("败于R14", lost_r14), ("早死<R14", died_early)):
        if not grp:
            continue
        n = len(grp)
        print(
            f"  [{tag:7s} n={n:2d}] 均本={sum(r['level'] for r in grp)/n:.2f} | "
            f"6核率={100*sum(r['six_core'] for r in grp)/n:4.1f}% | "
            f"精锐={sum(r['elites'] for r in grp)/n:.2f} | "
            f"穿装={sum(r['equips'] for r in grp)/n:.2f}(精{sum(r['elite_eq'] for r in grp)/n:.2f}) | "
            f"核层={sum(r['layers'] for r in grp)/n:.1f} | "
            f"R14削血={100*sum(r['r14_dmg'] for r in grp)/n:.1f}% | "
            f"废金={sum(r['wasted'] for r in grp)/n:.1f} | 均回={sum(r['round'] for r in grp)/n:.1f}"
        )
    print("  胜局阵营:", Counter(r["top_core"][0] for r in wins).most_common(6))
    print("  败局阵营:", Counter(r["top_core"][0] for r in losses).most_common(6))
    print("  败局策略:", Counter(r["strat"] for r in losses).most_common(6))


if __name__ == "__main__":
    dump_catalog_summary()
    diag_old_rule_on_dev(40)
