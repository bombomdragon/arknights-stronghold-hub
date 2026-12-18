"""对比 V1 vs V3 开发集逐波胜负差异 + 补跑 V3 在 V8.4 冠军 fixed100 全对局结果。"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_harness import RL_DIR, eval_full_episodes  # noqa: E402

RES = HERE / "results"
V84_CHAMP = str(RL_DIR / "runs" / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")


def main() -> int:
    # 1) 精确比对 V1 vs V3 (nana_tile & nana_full) 逐波差异
    with (RES / "v1_paired_dev_rows.pkl").open("rb") as f:
        r_v1 = pickle.load(f)
    with (RES / "v3_ablation_dev_rows.pkl").open("rb") as f:
        r_v3 = pickle.load(f)

    # 按 (source, ep_seed, map_id, round_num) 对齐
    m_v1 = {(r["source"], r["ep_seed"], r["map_id"], r["round_num"]): r for r in r_v1}
    m_v3 = {(r["source"], r["ep_seed"], r["map_id"], r["round_num"]): r for r in r_v3}

    for k1, k3 in [
        ("nana_tile", "nana_tile:v3_base"),
        ("nana_tile", "nana_tile:v3_fly_shield"),
        ("nana_full", "nana_full:v3_base"),
        ("nana_full", "nana_full:v3_fly_shield"),
    ]:
        v1_only, v3_only = [], []
        b1_only, b3_only = [], []
        for key, a in m_v1.items():
            b = m_v3.get(key)
            if not b:
                continue
            ma = a["metrics"][k1]
            mb = b["metrics"][k3]
            if ma["hold"] > mb["hold"]:
                v1_only.append((a, ma, mb))
            elif mb["hold"] > ma["hold"]:
                v3_only.append((a, ma, mb))
            if a["is_boss"]:
                if ma["boss_clr"] > mb["boss_clr"]:
                    b1_only.append((a, ma, mb))
                elif mb["boss_clr"] > ma["boss_clr"]:
                    b3_only.append((a, ma, mb))
        print(f"\n=== {k1} (V1) vs {k3} (V3) ===", flush=True)
        print(f"  守住独胜: V1={len(v1_only)} vs V3={len(v3_only)} (净 {len(v3_only)-len(v1_only):+d})", flush=True)
        print(f"  Boss杀独胜: V1={len(b1_only)} vs V3={len(b3_only)} (净 {len(b3_only)-len(b1_only):+d})", flush=True)
        print("  V1 独胜分图:", Counter(x[0]["map_id"] for x in v1_only).most_common(6), flush=True)
        print("  V3 独胜分图:", Counter(x[0]["map_id"] for x in v3_only).most_common(6), flush=True)
        print("  V1 独胜分阵营:", Counter(x[0]["source"] for x in v1_only).most_common(6), flush=True)
        if b1_only:
            print("  V1 Boss独胜样例 (前6):", flush=True)
            for a, ma, mb in b1_only[:6]:
                print(
                    f"    {a['source']} seed={a['ep_seed']} {a['map_id']} R{a['round_num']} "
                    f"V1(dmg={ma['boss_dmg']:.2f},rd={ma['ranged_deaths']},cells={ma['cells'][:4]}) vs "
                    f"V3(dmg={mb['boss_dmg']:.2f},rd={mb['ranged_deaths']},cells={mb['cells'][:4]})",
                    flush=True,
                )
        if v1_only:
            print("  V1 守住独胜样例 (前8):", flush=True)
            for a, ma, mb in v1_only[:8]:
                print(
                    f"    {a['source']} seed={a['ep_seed']} {a['map_id']} R{a['round_num']} fly={a['has_flying']} rng={a['ranged_ratio']:.2f} "
                    f"V1(dmg={ma['hp_dmg']},rd={ma['ranged_deaths']}) vs V3(dmg={mb['hp_dmg']},rd={mb['ranged_deaths']}) "
                    f"V1={ma['cells'][:4]} | V3={mb['cells'][:4]}",
                    flush=True,
                )

    # 2) 补跑 V8.4 冠军 fixed100 全对局复核
    presets = ["v3_base", "v3_gentle_conc", "v3_fly_shield", "fast"]
    ep_results = []
    for raw_flag in (False, True):
        mode_tag = "RAW(零护栏)" if raw_flag else "GUARDED(默认护栏)"
        print(f"\n--- V8.4 冠军全对局 100 局 [{mode_tag}] ---", flush=True)
        print(f"  {'摆位器':<20s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'ms/波':>6s} | {'耗时':>5s}", flush=True)
        for p in presets:
            spec = f"nana_{p}"
            res = eval_full_episodes(
                econ_source=V84_CHAMP,
                placer_spec=spec,
                seed_base=90000,
                num_episodes=100,
                force_raw_placement=raw_flag,
                batch_envs=25,
            )
            ep_results.append({k: v for k, v in res.items() if k != "episode_records"})
            print(
                f"  {spec:<20s} | {100*res['clear_rate']:6.1f}% | {100*res['r15_clear_rate']:6.1f}% | "
                f"{100*res['r14_boss_dmg_avg']:6.1f}% | {100*res['wave_hold_rate']:6.2f}% | "
                f"{res['avg_round']:5.2f} | {res['avg_hp']:5.1f} | {res['avg_ranged_deaths']:6.2f} | "
                f"{res['avg_core_layers']:6.1f} | {res['ms_per_wave']:6.2f} | {res['elapsed_sec']:4.1f}s",
                flush=True,
            )
    (RES / "v3_episodes_dev.json").write_text(json.dumps(ep_results, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
