"""
V3 6-路正交消融 + 速度评测 + V8.4 冠军全对局对比脚本（5090 开发集专用）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bench_harness import (  # noqa: E402
    eval_full_episodes,
    print_paired_table,
    run_paired_benchmark,
)

CHAMP_CKPT = r"D:\stronghold_rl_ai\checkpoints\v84_push_limit\phase1_ban_oracle_dagger\best.pt"
RES_DIR = HERE / "results"


def main() -> int:
    dev_snap = RES_DIR / "dev_waves.pkl"

    # 1) 6 路正交消融（Tile-Only）+ Full 模式（v3_base / v3_fly_shield / v3_deep / fast）
    methods = [
        "nana_tile:v3_base",
        "nana_tile:v3_gentle_conc",
        "nana_tile:v3_melee_safe",
        "nana_tile:v3_fly_shield",
        "nana_tile:v3_deep",
        "nana_tile:fast",
        "nana_full:v3_base",
        "nana_full:v3_fly_shield",
        "nana_full:v3_deep",
        "nana_full:fast",
    ]
    print(">>> [1/2] V3 6-路正交消融（dev_waves.pkl, 1445 波, 12 核并行）...", flush=True)
    summary = run_paired_benchmark(
        snapshot_path=dev_snap,
        methods=methods,
        workers=12,
        save_json=RES_DIR / "v3_ablation_dev.json",
        save_rows_pkl=RES_DIR / "v3_ablation_dev_rows.pkl",
    )
    print_paired_table(summary, methods)

    # 2) 按 tile 0漏守住率挑出前 3 个优胜 preset（外加 fast）在 V8.4 冠军 fixed100 上做完整对局复核
    tile_rank = sorted(
        ["v3_base", "v3_gentle_conc", "v3_melee_safe", "v3_fly_shield", "v3_deep"],
        key=lambda p: (
            summary["methods"][f"nana_tile:{p}"]["hold"],
            -summary["methods"][f"nana_tile:{p}"]["hp_dmg"],
            -summary["methods"][f"nana_tile:{p}"]["rd"],
        ),
        reverse=True,
    )
    top_presets = list(dict.fromkeys(tile_rank[:3] + ["fast"]))
    print(f"\n>>> [2/2] 优胜预设全对局复核（V8.4 冠军 fixed100, presets={top_presets}）...", flush=True)

    ep_results = []
    for raw_flag in (False, True):
        mode_tag = "RAW(零护栏)" if raw_flag else "GUARDED(默认护栏)"
        print(f"\n--- V8.4 冠军全对局 100 局 [{mode_tag}] ---", flush=True)
        print(f"  {'摆位器':<22s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'ms/波':>6s} | {'耗时':>5s}")
        for p in top_presets:
            spec = f"nana_{p}"
            res = eval_full_episodes(
                econ_source=CHAMP_CKPT,
                placer_spec=spec,
                seed_base=90000,
                num_episodes=100,
                force_raw_placement=raw_flag,
                batch_envs=25,
            )
            ep_results.append({k: v for k, v in res.items() if k != "episode_records"})
            print(
                f"  {spec:<22s} | {100*res['clear_rate']:6.1f}% | {100*res['r15_clear_rate']:6.1f}% | "
                f"{100*res['r14_boss_dmg_avg']:6.1f}% | {100*res['wave_hold_rate']:6.2f}% | "
                f"{res['avg_round']:5.2f} | {res['avg_hp']:5.1f} | {res['avg_ranged_deaths']:6.2f} | "
                f"{res['avg_core_layers']:6.1f} | {res['ms_per_wave']:6.2f} | {res['elapsed_sec']:4.1f}s",
                flush=True,
            )

    (RES_DIR / "v3_episodes_dev.json").write_text(
        json.dumps(ep_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n>>> V3 消融与全对局验证完成！", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
