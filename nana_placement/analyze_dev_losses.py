"""对开发集 1,445 波中 Nana V1 输给 ML 或 Oracle 的波次进行自动化物理归因诊断（绝不碰盲测集）。"""

from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_harness import RL_DIR  # noqa: E402
from combat_sim import load_maps, simulate_wave_combat, TacticalPlacer  # noqa: E402
from placer import _make_placed_unit, get_map_topology  # noqa: E402

RES = HERE / "results"


def _fmt_board_cells(cells: list[tuple[int, int, str]], units: list[Any], map_data: Any) -> str:
    parts = []
    for i, (c, r, f) in enumerate(cells):
        t = map_data.tiles.get((c, r))
        tag = "H" if (t and t.is_high) else ("S" if (t and t.is_sealed_ground) else "R")
        sp = f"[{t.special_terrain[:2]}]" if (t and t.special_terrain) else ""
        u = units[i] if i < len(units) else None
        nm = u.name if u else "?"
        role = "医" if (u and u.is_healer) else ("近" if (u and u.is_melee) else "远")
        parts.append(f"{nm}({role})@({c},{r},{f[0]}){tag}{sp}")
    return ", ".join(parts)


def main() -> int:
    maps = load_maps(RL_DIR / "data")
    with (RES / "dev_waves.pkl").open("rb") as f:
        snaps = pickle.load(f)
    with (RES / "v1_paired_dev_rows.pkl").open("rb") as f:
        rows = pickle.load(f)

    # 重建按 (source, ep_seed, round_num) 的映射（ProcessPoolExecutor chunk 交错合并，需按 key 对齐！）
    snap_by_key = {(s["source"], s["ep_seed"], s["round_num"]): s for s in snaps}

    # 1) 对比 nana_tile 输给 oracle_lookahead 的全部波次，归因分类
    lose_vs_oracle: list[tuple[dict[str, Any], dict[str, Any]]] = []
    lose_vs_ml: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for r in rows:
        key = (r["source"], r["ep_seed"], r["round_num"])
        sn = snap_by_key.get(key)
        if sn is None:
            continue
        nt = r["metrics"]["nana_tile"]
        nf = r["metrics"]["nana_full"]
        orc = r["metrics"]["oracle_lookahead"]
        ml = r["metrics"]["ml_raw"]
        if (orc["hold"] > nt["hold"]) or (orc["boss_clr"] > nt["boss_clr"]):
            lose_vs_oracle.append((r, sn))
        if (ml["hold"] > nt["hold"]) or (ml["boss_clr"] > nt["boss_clr"]):
            lose_vs_ml.append((r, sn))

    print(f"=== Nana_tile 输给 Oracle 波次总数: {len(lose_vs_oracle)} | 输给 ML_raw 波次总数: {len(lose_vs_ml)} ===")

    # 统计分布
    print("\n--- 输给 Oracle 波次按地图分布 ---")
    print(Counter(r["map_id"] for r, _ in lose_vs_oracle).most_common())
    print("--- 输给 Oracle 波次按来源(阵营)分布 ---")
    print(Counter(r["source"] for r, _ in lose_vs_oracle).most_common())
    print("--- 输给 Oracle 波次按回合段分布 ---")
    print(Counter(
        "R14_15" if r["round_num"] >= 14 else ("R10_13" if r["round_num"] >= 10 else "R1_9")
        for r, _ in lose_vs_oracle
    ).most_common())

    # 精确重跑战斗诊断失败物理原因
    reason_cnt: Counter[str] = Counter()
    dist_diff_list: list[float] = []
    nana_avg_dist_list: list[float] = []
    orc_avg_dist_list: list[float] = []
    detailed_cases: list[str] = []

    for r, sn in lose_vs_oracle:
        m = maps[sn["map_id"]]
        topo = get_map_topology(m)
        units = sn["units"]
        ckw = dict(sn["combat_kwargs"])
        ckw["rng_seed"] = int(sn["combat_seed"])

        nt_cells = r["metrics"]["nana_tile"]["cells"]
        or_cells = r["metrics"]["oracle_lookahead"]["cells"]
        pl_nt = tuple(_make_placed_unit(m, units[i], c, rr, f) for i, (c, rr, f) in enumerate(nt_cells) if i < len(units))
        pl_or = tuple(_make_placed_unit(m, units[i], c, rr, f) for i, (c, rr, f) in enumerate(or_cells) if i < len(units))
        res_nt = simulate_wave_combat(m, pl_nt, sn["spawns"], **ckw)
        res_or = simulate_wave_combat(m, pl_or, sn["spawns"], **ckw)

        # 物理归因标签
        tags: list[str] = []
        if res_nt.flying_leaks > res_or.flying_leaks:
            tags.append("flying_leak")
        if res_nt.ranged_deaths > res_or.ranged_deaths:
            tags.append("ranged_death")
        if res_nt.operator_deaths > res_or.operator_deaths:
            tags.append("more_op_deaths")
        if res_nt.boss_leaks > res_or.boss_leaks:
            tags.append("boss_leak")
        if res_nt.duration_sec >= 164.5 and res_or.duration_sec < 164.5:
            tags.append("timeout_165s")
        if any(s.enemy.invisible for s in sn["spawns"]):
            tags.append("has_invis")
        if res_nt.aegir_devour_count != res_or.aegir_devour_count:
            tags.append(f"aegir_devour({res_nt.aegir_devour_count}v{res_or.aegir_devour_count})")

        # 检查阻挡位置：Nana vs Oracle 的平均阻挡格 dist_to_blue 差值
        nt_b_dists = [m.tiles[(p.col, p.row)].dist_to_blue for p in pl_nt if p.unit.is_melee and not p.is_high and not p.is_sealed_ground and m.tiles[(p.col, p.row)].on_route]
        or_b_dists = [m.tiles[(p.col, p.row)].dist_to_blue for p in pl_or if p.unit.is_melee and not p.is_high and not p.is_sealed_ground and m.tiles[(p.col, p.row)].on_route]
        if nt_b_dists and or_b_dists:
            nd = sum(nt_b_dists) / len(nt_b_dists)
            od = sum(or_b_dists) / len(or_b_dists)
            nana_avg_dist_list.append(nd)
            orc_avg_dist_list.append(od)
            dist_diff_list.append(nd - od)
            if nd - od > 1.2:
                tags.append("nana_too_forward")
            elif od - nd > 1.2:
                tags.append("nana_too_back")

        # 检查上/下路漏怪来源
        up_sp = sum(1 for s in sn["spawns"] if s.gate == "upper" and not s.enemy.flying)
        lo_sp = sum(1 for s in sn["spawns"] if s.gate == "lower" and not s.enemy.flying)
        nt_u_blk = any((p.col, p.row) in topo.upper_set for p in pl_nt if p.unit.is_melee and not p.is_high and not p.is_sealed_ground)
        nt_l_blk = any((p.col, p.row) in topo.lower_set for p in pl_nt if p.unit.is_melee and not p.is_high and not p.is_sealed_ground)
        if up_sp > 0 and not nt_u_blk:
            tags.append("upper_unblocked")
        if lo_sp > 0 and not nt_l_blk:
            tags.append("lower_unblocked")

        # 检查有多少单位落在非阻挡格 / 封锁格
        nt_blk_tot = sum(p.unit.block for p in pl_nt if not p.is_high and not p.is_sealed_ground and m.tiles[(p.col, p.row)].on_route)
        or_blk_tot = sum(p.unit.block for p in pl_or if not p.is_high and not p.is_sealed_ground and m.tiles[(p.col, p.row)].on_route)
        if nt_blk_tot < or_blk_tot:
            tags.append(f"less_block({nt_blk_tot}v{or_blk_tot})")
        elif nt_blk_tot > or_blk_tot:
            tags.append(f"more_block({nt_blk_tot}v{or_blk_tot})")

        # 检查杀伤区火力覆盖对比
        if not tags:
            tags.append("dps_geometry_other")
        for tg in tags:
            reason_cnt[tg.split("(")[0]] += 1

        if len(detailed_cases) < 25 and (r["round_num"] >= 10 or r["source"].endswith("aegir") or r["map_id"] in ("m02", "m06", "m09", "m11")):
            detailed_cases.append(
                f"[{r['source']} s={r['ep_seed']} R{r['round_num']} {r['map_id']} boss={r['is_boss']} fly={r['has_flying']} rng={r['ranged_ratio']:.2f}]\n"
                f"  tags={tags}\n"
                f"  Nana : leaks={res_nt.leaks}(fly={res_nt.flying_leaks}) dmg={res_nt.hp_damage} rd={res_nt.ranged_deaths} od={res_nt.operator_deaths} t={res_nt.duration_sec:.1f}s | {_fmt_board_cells(nt_cells, units, m)}\n"
                f"  Oracl: leaks={res_or.leaks}(fly={res_or.flying_leaks}) dmg={res_or.hp_damage} rd={res_or.ranged_deaths} od={res_or.operator_deaths} t={res_or.duration_sec:.1f}s | {_fmt_board_cells(or_cells, units, m)}"
            )

    print("\n--- 物理失利归因频次 ---")
    for k, v in reason_cnt.most_common(20):
        print(f"  {k:<24s}: {v}")
    if dist_diff_list:
        print(
            f"\n--- 阻挡位置距蓝门均值对比: Nana={sum(nana_avg_dist_list)/len(nana_avg_dist_list):.2f} "
            f"vs Oracle={sum(orc_avg_dist_list)/len(orc_avg_dist_list):.2f} (diff={sum(dist_diff_list)/len(dist_diff_list):+.2f}) ---"
        )

    print("\n=== 典型失利波次明细（前 25 例）===")
    for c in detailed_cases:
        print(c)

    # 额外检查 34 个输给 ml_raw 的波次中，最常见特征
    print("\n=== Nana_tile 输给 ML_raw 的 34 波次分布 ===")
    print("  by map:", Counter(r["map_id"] for r, _ in lose_vs_ml).most_common())
    print("  by src:", Counter(r["source"] for r, _ in lose_vs_ml).most_common())
    print("  by rnd:", Counter(
        "R14_15" if r["round_num"] >= 14 else ("R10_13" if r["round_num"] >= 10 else "R1_9")
        for r, _ in lose_vs_ml
    ).most_common())
    for r, sn in lose_vs_ml[:12]:
        m = maps[sn["map_id"]]
        units = sn["units"]
        print(
            f"  [ML胜Nana] {r['source']} s={r['ep_seed']} R{r['round_num']} {r['map_id']} fly={r['has_flying']} rng={r['ranged_ratio']:.2f}\n"
            f"    Nana: hold={r['metrics']['nana_tile']['hold']} dmg={r['metrics']['nana_tile']['hp_dmg']} rd={r['metrics']['nana_tile']['ranged_deaths']} | {_fmt_board_cells(r['metrics']['nana_tile']['cells'], units, m)}\n"
            f"    ML  : hold={r['metrics']['ml_raw']['hold']} dmg={r['metrics']['ml_raw']['hp_dmg']} rd={r['metrics']['ml_raw']['ranged_deaths']} | {_fmt_board_cells(r['metrics']['ml_raw']['cells'], units, m)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
