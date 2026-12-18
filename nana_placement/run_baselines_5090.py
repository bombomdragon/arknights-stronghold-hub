"""在 5090 上采集配对波次数据集（开发集 + 严格隔离盲测集）并测出 ML / 旧规则精准基线。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_harness import (  # noqa: E402
    RL_DIR,
    collect_wave_snapshots,
    eval_full_episodes,
    print_paired_table,
    run_paired_benchmark,
)

RUNS = RL_DIR / "runs"
RES = HERE / "results"

V84_CHAMP = str(RUNS / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")
V84_COCHAMP = str(RUNS / "v84_push_limit" / "stage2_V84_A_oracle_clean_ppo" / "checkpoints" / "best.pt")
V84_EXIT = str(RUNS / "v84_push_limit" / "stage2_V84_B_oracle_exit_place" / "checkpoints" / "best.pt")
V83_CHAMP = str(RUNS / "v83_push45" / "stage2_V83_D_g02_level_equip" / "checkpoints" / "best.pt")

SOLO_SPECS = [
    str(RUNS / f"v8_v311_solo20_nolock_{f}" / "checkpoints" / "best.pt")
    for f in ("victoria", "siracusa", "yan", "kjerag", "ursus", "iberia", "sargon", "aegir", "leithanien")
]


def main() -> int:
    t0 = time.perf_counter()
    RES.mkdir(parents=True, exist_ok=True)

    # 1) 采集开发集配对波次（用于分析与迭代）：V8.4 冠军 40 局 + 9 大专精各 8 局
    dev_snap = RES / "dev_waves.pkl"
    if not dev_snap.is_file():
        print("\n>>> [1/4] 采集开发集配对波次快照 (V8.4 冠军 40 局 + 9 专精各 8 局)...", flush=True)
        n1 = collect_wave_snapshots(
            ckpt_paths=[V84_CHAMP],
            seed_base=90000,
            episodes_per_ckpt=40,
            out_path=RES / "_dev_gen.pkl",
        )
        n2 = collect_wave_snapshots(
            ckpt_paths=SOLO_SPECS,
            seed_base=91000,
            episodes_per_ckpt=8,
            out_path=RES / "_dev_spec.pkl",
        )
        import pickle
        with (RES / "_dev_gen.pkl").open("rb") as f1, (RES / "_dev_spec.pkl").open("rb") as f2:
            merged = pickle.load(f1) + pickle.load(f2)
        with dev_snap.open("wb") as fo:
            pickle.dump(merged, fo, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"    开发集总波次: {len(merged)} ({n1} 通才 + {n2} 专精)", flush=True)

    # 2) 采集严格盲测配对波次（仅用于最终验收，开发期绝不窥视！）：V8.4 冠军 80 盲测局 + 9 专精各 10 盲测局
    blind_snap = RES / "blind_waves.pkl"
    if not blind_snap.is_file():
        print("\n>>> [2/4] 采集严格隔离盲测集波次快照 (202600 盲测种子)...", flush=True)
        collect_wave_snapshots(
            ckpt_paths=[V84_CHAMP],
            seed_base=202600,
            episodes_per_ckpt=80,
            out_path=RES / "_blind_gen.pkl",
        )
        collect_wave_snapshots(
            ckpt_paths=SOLO_SPECS,
            seed_base=203000,
            episodes_per_ckpt=10,
            out_path=RES / "_blind_spec.pkl",
        )
        import pickle
        with (RES / "_blind_gen.pkl").open("rb") as f1, (RES / "_blind_spec.pkl").open("rb") as f2:
            merged_b = pickle.load(f1) + pickle.load(f2)
        with blind_snap.open("wb") as fo:
            pickle.dump(merged_b, fo, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"    盲测集总波次: {len(merged_b)}", flush=True)

    # 3) 在开发集上测出所有基线摆位器（含作弊前瞻上界 oracle_lookahead 仅作诊断参考）
    print("\n>>> [3/4] 运行开发集配对波次基线评测...", flush=True)
    base_methods = [
        "ml_raw",
        "ml_guarded",
        "tactical_blue_turtle",
        "tactical_balanced",
        "tactical_auto",
        "old_rule_v7",
        "oracle_lookahead",
    ]
    pair_sum = run_paired_benchmark(
        snapshot_path=dev_snap,
        methods=base_methods,
        workers=10,
        lookahead_trials=20,
        save_json=RES / "baseline_paired_dev.json",
        save_rows_pkl=RES / "baseline_paired_dev_rows.pkl",
    )
    print_paired_table(pair_sum, base_methods)

    # 4) 在 V8.4 冠军（fixed100=90000）上测全对局同经济换摆位基线（Guarded 与 RAW 双测）
    print("\n>>> [4/4] 运行 V8.4 冠军 100 局同经济换摆位基线 (seeds 90000..90099)...", flush=True)
    ep_summary = []
    for raw_flag in (False, True):
        print(f"\n--- V8.4 冠军 fixed100 | raw_placement={raw_flag} ---", flush=True)
        print(f"  {'摆位器':<18s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'耗时':>5s}")
        for pl in ("ml", "tactical_auto", "old_rule_v7"):
            r = eval_full_episodes(
                econ_source=V84_CHAMP,
                placer_spec=pl,
                seed_base=90000,
                num_episodes=100,
                force_raw_placement=raw_flag,
                batch_envs=25,
            )
            ep_summary.append({k: v for k, v in r.items() if k != "episode_records"})
            print(
                f"  {pl:<18s} | {100*r['clear_rate']:6.1f}% | {100*r['r15_clear_rate']:6.1f}% | "
                f"{100*r['r14_boss_dmg_avg']:6.1f}% | {100*r['wave_hold_rate']:6.2f}% | "
                f"{r['avg_round']:5.2f} | {r['avg_hp']:5.1f} | {r['avg_ranged_deaths']:6.2f} | "
                f"{r['avg_core_layers']:6.1f} | {r['elapsed_sec']:4.1f}s",
                flush=True,
            )
    (RES / "baseline_episodes_dev.json").write_text(json.dumps(ep_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] 基线评测全部完成，总耗时 {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
