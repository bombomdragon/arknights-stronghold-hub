"""V4 最终定型开发集验证 + 单测套件全量核验（5090 开发集专用，绝不碰盲测集）。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_harness import (  # noqa: E402
    RL_DIR,
    eval_full_episodes,
    print_paired_table,
    run_paired_benchmark,
)

RES = HERE / "results"
V84_CHAMP = str(RL_DIR / "runs" / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")


def main() -> int:
    # 1) 运行完整自动化单测与零作弊审计
    print(">>> [1/3] 运行自动化单测与零作弊 AST 审计 (test_placer.py)...", flush=True)
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_placer.py")
    tr = unittest.TextTestRunner(verbosity=2).run(suite)
    if not tr.wasSuccessful():
        print("!!! 单元测试未通过，中止评测！", flush=True)
        return 1

    # 2) 开发集配对波次评测 (V4 4 档预设 × tile/full)
    print("\n>>> [2/3] V4 开发集配对波次验证（dev_waves.pkl, 1445 波, 12 核并行）...", flush=True)
    methods = [
        "nana_tile:v4_std",
        "nana_tile:v4_top3",
        "nana_tile:v4_clean",
        "nana_tile:fast",
        "nana_full:v4_std",
        "nana_full:v4_top3",
        "nana_full:v4_clean",
        "nana_full:fast",
    ]
    summary = run_paired_benchmark(
        snapshot_path=RES / "dev_waves.pkl",
        methods=methods,
        workers=12,
        save_json=RES / "v4_dev_paired.json",
        save_rows_pkl=RES / "v4_dev_paired_rows.pkl",
    )
    print_paired_table(summary, methods)

    # 3) 冠军全对局 100 局验证 (v4_std, v4_clean, fast)
    print("\n>>> [3/3] V4 在 V8.4 冠军 fixed100 全对局对比...", flush=True)
    ep_rows = []
    for raw_flag in (False, True):
        tag = "RAW(零护栏)" if raw_flag else "GUARDED(默认护栏)"
        print(f"\n--- V8.4 冠军 fixed100 [{tag}] ---", flush=True)
        print(f"  {'摆位器':<18s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'ms/波':>6s} | {'耗时':>5s}", flush=True)
        for p in ("v4_std", "v4_clean", "fast"):
            spec = f"nana_{p}"
            res = eval_full_episodes(
                econ_source=V84_CHAMP,
                placer_spec=spec,
                seed_base=90000,
                num_episodes=100,
                force_raw_placement=raw_flag,
                batch_envs=25,
            )
            ep_rows.append({k: v for k, v in res.items() if k != "episode_records"})
            print(
                f"  {spec:<18s} | {100*res['clear_rate']:6.1f}% | {100*res['r15_clear_rate']:6.1f}% | "
                f"{100*res['r14_boss_dmg_avg']:6.1f}% | {100*res['wave_hold_rate']:6.2f}% | "
                f"{res['avg_round']:5.2f} | {res['avg_hp']:5.1f} | {res['avg_ranged_deaths']:6.2f} | "
                f"{res['avg_core_layers']:6.1f} | {res['ms_per_wave']:6.2f} | {res['elapsed_sec']:4.1f}s",
                flush=True,
            )
    (RES / "v4_dev_episodes.json").write_text(json.dumps(ep_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
