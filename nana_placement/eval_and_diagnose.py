"""评测 NanaPlacer V1 并深度诊断 ML vs 规则 在全对局与配对波次上的精准差异。"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_harness import (  # noqa: E402
    RL_DIR,
    eval_full_episodes,
    print_paired_table,
    run_paired_benchmark,
)
from combat_sim import load_maps  # noqa: E402

RUNS = RL_DIR / "runs"
RES = HERE / "results"
V84_CHAMP = str(RUNS / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--skip-oracle", action="store_true")
    args = ap.parse_args()
    tag = args.tag
    t0 = time.perf_counter()
    dev_snap = RES / "dev_waves.pkl"

    # 1) 配对波次对比（Nana vs ML vs OldRule vs Oracle）
    methods = [
        "ml_raw",
        "old_rule_v7",
        "nana_tile",
        "nana_tile_guarded",
        "nana_full",
        "nana_tile:fast",
    ]
    if not args.skip_oracle:
        methods.append("oracle_lookahead")
    print(f">>> [1/3] 1,445 波开发集配对评测 ({tag})...", flush=True)
    pair_sum = run_paired_benchmark(
        snapshot_path=dev_snap,
        methods=methods,
        workers=10,
        lookahead_trials=20,
        save_json=RES / f"{tag}_paired_dev.json",
        save_rows_pkl=RES / f"{tag}_paired_dev_rows.pkl",
    )
    print_paired_table(pair_sum, methods)

    with (RES / f"{tag}_paired_dev_rows.pkl").open("rb") as f:
        rows = pickle.load(f)
    with dev_snap.open("rb") as f:
        snaps = pickle.load(f)

    print(f"\n>>> [2/3] 分模型来源配对拆解 ({tag}):", flush=True)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)
    show_m = ["ml_raw", "old_rule_v7", "nana_tile", "nana_full"] + (["oracle_lookahead"] if not args.skip_oracle else [])
    print(f"  {'source':<32s} {'n':>4s} | " + " | ".join(f"{m:>11s}" for m in show_m))
    for src, srows in sorted(by_src.items()):
        parts = []
        for m in show_m:
            h = 100.0 * sum(x["metrics"][m]["hold"] for x in srows) / len(srows)
            d = float(np.mean([x["metrics"][m]["hp_dmg"] for x in srows]))
            parts.append(f"{h:5.1f}%/{d:4.2f}")
        print(f"  {src:<32s} {len(srows):4d} | " + " | ".join(parts))

    v84_boss = [r for r in by_src.get("phase1_ban_oracle_dagger", []) if r["round_num"] >= 14]
    if v84_boss:
        print(f"\n  [V8.4 通才 R14-R15 Boss 波专项] (n={len(v84_boss)})")
        for m in methods:
            ms = [r["metrics"][m] for r in v84_boss]
            print(
                f"    {m:<20s} | hold={100*sum(x['hold'] for x in ms)/len(ms):5.1f}% | "
                f"boss_kill={100*sum(x['boss_clr'] for x in ms)/len(ms):5.1f}% | "
                f"boss_dmg={100*np.mean([x['boss_dmg'] for x in ms]):5.1f}% | "
                f"rd={np.mean([x['ranged_deaths'] for x in ms]):4.2f} | "
                f"witness={np.mean([x['witness'] for x in ms]):5.1f} | ms={np.mean([x['ms'] for x in ms]):5.2f}"
            )

    nana_lose_ml = [
        r for r in rows
        if (r["metrics"]["ml_raw"]["boss_clr"] > r["metrics"]["nana_tile"]["boss_clr"])
        or (r["metrics"]["ml_raw"]["hold"] > r["metrics"]["nana_tile"]["hold"])
    ]
    nana_beat_ml = [
        r for r in rows
        if (r["metrics"]["nana_tile"]["boss_clr"] > r["metrics"]["ml_raw"]["boss_clr"])
        or (r["metrics"]["nana_tile"]["hold"] > r["metrics"]["ml_raw"]["hold"])
    ]
    print(f"\n  [胜负波次统计] nana_tile 净胜 ml_raw: +{len(nana_beat_ml)} 胜 / -{len(nana_lose_ml)} 负 (净 +{len(nana_beat_ml)-len(nana_lose_ml)} 波)")
    nana_f_lose_ml = [
        r for r in rows
        if (r["metrics"]["ml_raw"]["boss_clr"] > r["metrics"]["nana_full"]["boss_clr"])
        or (r["metrics"]["ml_raw"]["hold"] > r["metrics"]["nana_full"]["hold"])
    ]
    nana_f_beat_ml = [
        r for r in rows
        if (r["metrics"]["nana_full"]["boss_clr"] > r["metrics"]["ml_raw"]["boss_clr"])
        or (r["metrics"]["nana_full"]["hold"] > r["metrics"]["ml_raw"]["hold"])
    ]
    print(f"  [胜负波次统计] nana_full 净胜 ml_raw: +{len(nana_f_beat_ml)} 胜 / -{len(nana_f_lose_ml)} 负 (净 +{len(nana_f_beat_ml)-len(nana_f_lose_ml)} 波)")

    # 3) 全对局同经济换摆位评测：V8.4 冠军 fixed100 (Guarded 与 RAW 双测)
    print(f"\n>>> [3/3] V8.4 冠军 fixed100 (90000..90099) 同经济换摆位对比 ({tag} vs ML)...", flush=True)
    ep_out: dict[str, Any] = {}
    for raw_flag in (False, True):
        print(f"\n--- V8.4 冠军 fixed100 | raw_placement={raw_flag} ---", flush=True)
        print(f"  {'摆位器':<18s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'ms/波':>6s} | {'耗时':>5s}")
        recs_by_pl: dict[str, list[dict[str, Any]]] = {}
        for pl in ("ml", "nana", "nana_fast"):
            r = eval_full_episodes(
                econ_source=V84_CHAMP,
                placer_spec=pl,
                seed_base=90000,
                num_episodes=100,
                force_raw_placement=raw_flag,
                batch_envs=25,
            )
            recs_by_pl[pl] = r["episode_records"]
            ep_out[f"raw{int(raw_flag)}_{pl}"] = {k: v for k, v in r.items() if k != "episode_records"}
            print(
                f"  {pl:<18s} | {100*r['clear_rate']:6.1f}% | {100*r['r15_clear_rate']:6.1f}% | "
                f"{100*r['r14_boss_dmg_avg']:6.1f}% | {100*r['wave_hold_rate']:6.2f}% | "
                f"{r['avg_round']:5.2f} | {r['avg_hp']:5.1f} | {r['avg_ranged_deaths']:6.2f} | "
                f"{r['avg_core_layers']:6.1f} | {r['ms_per_wave']:6.2f} | {r['elapsed_sec']:4.1f}s",
                flush=True,
            )
        ml_by_s = {x["seed"]: x for x in recs_by_pl["ml"]}
        na_by_s = {x["seed"]: x for x in recs_by_pl["nana"]}
        ml_only = [s for s in ml_by_s if ml_by_s[s]["cleared"] and not na_by_s[s]["cleared"]]
        na_only = [s for s in ml_by_s if na_by_s[s]["cleared"] and not ml_by_s[s]["cleared"]]
        print(f"  [逐种子差值 raw={raw_flag}] Nana独胜={len(na_only)} 局 | ML独胜={len(ml_only)} 局 | 净差={len(na_only)-len(ml_only):+d} 局")
        for s in ml_only[:6]:
            m_r, n_r = ml_by_s[s], na_by_s[s]
            print(
                f"    ML独胜 seed={s} map={m_r['map_id']}: ML(R{m_r['round']} hp={m_r['hp']} lay={m_r['core_layers']} lv={m_r['level']} dmg={m_r['r14_boss_dmg']:.2f}) "
                f"vs Nana(R{n_r['round']} hp={n_r['hp']} lay={n_r['core_layers']} lv={n_r['level']} dmg={n_r['r14_boss_dmg']:.2f})"
            )

    (RES / f"{tag}_episodes_dev.json").write_text(json.dumps(ep_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] {tag} 评测完成，耗时 {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
