"""
===============================================================================
严格隔离盲测终极验收脚本（nana_placement/run_final_blind_eval.py）
===============================================================================

在完全未曾参与开发/调参的严格盲测数据集上一次性完成全部权威验收：
  1. [Blind Axis B] 2,154 波真实盲测快照配对正面对比（blind_waves.pkl，零经济分叉）：
     ml_raw / ml_guarded / tactical_blue_turtle / tactical_auto / old_rule_v7 /
     nana_tile / nana_tile_guarded / nana_tile:fast / nana_full / oracle_lookahead(作弊上界参考)
     并输出按波次分桶、全 10 张官方地图与全部 10 个来源模型的细粒度战报。
  2. [Blind Axis A] 多模型全对局同经济换摆位盲测（202600..202699 盲测种子）：
     - V8.4 总冠军（phase1_ban_oracle_dagger）：100 盲测局（默认护栏 + RAW 零护栏）
     - V8.4 并列冠军（stage2_V84_A_oracle_clean_ppo）：100 盲测局（默认护栏 + RAW 零护栏）
     - V8.4 ExIt-Place 前瞻蒸馏摆位模型（stage2_V84_B_oracle_exit_place）：100 盲测局（默认护栏 + RAW 零护栏）
     - V8.3 冠军（stage2_V83_D_g02_level_equip）：100 盲测局
     - 纯规则经济（StrongholdRulePolicy）：100 盲测局（old_rule_v7 vs nana）
     - 5 大阵营专精（维多利亚/叙拉古/炎/谢拉格/阿戈尔）：各 50 盲测局
     - 联机深渊难度（mode_multi_abyss / w22 模型）：50 盲测局跨模式泛化验证
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import unittest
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

RUNS = RL_DIR / "runs"
RES = HERE / "results"

V84_CHAMP = str(RUNS / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")
V84_COCHAMP = str(RUNS / "v84_push_limit" / "stage2_V84_A_oracle_clean_ppo" / "checkpoints" / "best.pt")
V84_EXIT = str(RUNS / "v84_push_limit" / "stage2_V84_B_oracle_exit_place" / "checkpoints" / "best.pt")
V83_CHAMP = str(RUNS / "v83_push45" / "stage2_V83_D_g02_level_equip" / "checkpoints" / "best.pt")


def _print_source_breakdown(rows_pkl: Path, methods: list[str]) -> dict[str, Any]:
    with rows_pkl.open("rb") as f:
        rows = pickle.load(f)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_src.setdefault(r["source"], []).append(r)

    out: dict[str, Any] = {}
    print("\n[Blind Axis B — 分来源模型 0漏守住率 / Boss击杀率]", flush=True)
    key_m = [m for m in ("ml_raw", "ml_guarded", "old_rule_v7", "nana_tile", "nana_tile:fast", "nana_full", "oracle_lookahead") if m in methods]
    hdr = f"  {'来源模型':<34s} {'n':>4s} | " + " | ".join(f"{m[:13]:>13s}" for m in key_m)
    print(hdr, flush=True)
    for src, sub in sorted(by_src.items()):
        boss_sub = [r for r in sub if r["is_boss"]]
        s_dict: dict[str, Any] = {"n": len(sub), "n_boss": len(boss_sub)}
        cols = []
        for m in key_m:
            h = 100.0 * sum(r["metrics"][m]["hold"] for r in sub) / len(sub)
            bk = (100.0 * sum(r["metrics"][m]["boss_clr"] for r in boss_sub) / len(boss_sub)) if boss_sub else 0.0
            rd = float(np.mean([r["metrics"][m]["ranged_deaths"] for r in sub]))
            s_dict[m] = {"hold": round(h, 2), "boss_clr": round(bk, 2), "rd": round(rd, 3)}
            cols.append(f"{h:5.1f}%/{bk:5.1f}%")
        out[src] = s_dict
        print(f"  {src:<34s} {len(sub):4d} | " + " | ".join(cols), flush=True)
    return out


def _run_ep_block(
    label: str,
    econ: str,
    placers: list[str],
    *,
    seed_base: int,
    episodes: int,
    raw: bool,
    difficulty: str | None = None,
    batch_envs: int = 25,
) -> list[dict[str, Any]]:
    mode_s = "RAW" if raw else "GUARDED"
    print(f"\n--- [{label}] seeds={seed_base}..{seed_base + episodes - 1} ({episodes} 局) [{mode_s}] ---", flush=True)
    print(f"  {'摆位器':<16s} | {'正式通关':>7s} | {'R15通关':>7s} | {'R14削血':>7s} | {'波次守住':>7s} | {'均回':>5s} | {'均血':>5s} | {'均远死':>6s} | {'核层':>6s} | {'ms/波':>6s} | {'耗时':>5s}", flush=True)
    block_out: list[dict[str, Any]] = []
    rec_by_pl: dict[str, list[dict[str, Any]]] = {}
    for pl in placers:
        res = eval_full_episodes(
            econ_source=econ,
            placer_spec=pl,
            seed_base=seed_base,
            num_episodes=episodes,
            force_raw_placement=raw,
            difficulty_mode_override=difficulty,
            batch_envs=batch_envs,
        )
        rec_by_pl[pl] = res["episode_records"]
        row = {k: v for k, v in res.items() if k != "episode_records"}
        row["label"] = label
        block_out.append(row)
        print(
            f"  {pl:<16s} | {100*res['clear_rate']:6.1f}% | {100*res['r15_clear_rate']:6.1f}% | "
            f"{100*res['r14_boss_dmg_avg']:6.1f}% | {100*res['wave_hold_rate']:6.2f}% | "
            f"{res['avg_round']:5.2f} | {res['avg_hp']:5.1f} | {res['avg_ranged_deaths']:6.2f} | "
            f"{res['avg_core_layers']:6.1f} | {res['ms_per_wave']:6.2f} | {res['elapsed_sec']:4.1f}s",
            flush=True,
        )
    # 若同时含 ml 与 nana，打印配对独胜/独负统计
    base_k = "ml" if "ml" in rec_by_pl else ("old_rule_v7" if "old_rule_v7" in rec_by_pl else None)
    if base_k and "nana" in rec_by_pl:
        rb = {r["seed"]: r for r in rec_by_pl[base_k]}
        rn = {r["seed"]: r for r in rec_by_pl["nana"]}
        n_only = sum(1 for s in rb if rn[s]["cleared"] and not rb[s]["cleared"])
        b_only = sum(1 for s in rb if rb[s]["cleared"] and not rn[s]["cleared"])
        n15 = sum(1 for s in rb if rn[s]["r15_cleared"] and not rb[s]["r15_cleared"])
        b15 = sum(1 for s in rb if rb[s]["r15_cleared"] and not rn[s]["r15_cleared"])
        print(f"  [配对逐局] nana vs {base_k}: 正式通关 独胜 {n_only} vs 独负 {b_only} (净 {n_only - b_only:+d}) | R15 独胜 {n15} vs 独负 {b15} (净 {n15 - b15:+d})", flush=True)
    return block_out


def main() -> int:
    t0 = time.perf_counter()

    # 0) 最终单测 & 零作弊审计复核
    print(">>> [0/3] 运行终版单测与零作弊 AST 审计...", flush=True)
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_placer.py")
    tr = unittest.TextTestRunner(verbosity=1).run(suite)
    if not tr.wasSuccessful():
        return 1

    # 1) 严格盲测集 Axis B（2,154 波零经济分叉配对评测）
    blind_snap = RES / "blind_waves.pkl"
    methods = [
        "ml_raw",
        "ml_guarded",
        "tactical_blue_turtle",
        "tactical_auto",
        "old_rule_v7",
        "nana_tile",
        "nana_tile_guarded",
        "nana_tile:fast",
        "nana_full",
        "oracle_lookahead",
    ]
    print("\n>>> [1/3] 严格隔离盲测集配对波次评测（blind_waves.pkl, 2154 波, 12 核并行）...", flush=True)
    paired_sum = run_paired_benchmark(
        snapshot_path=blind_snap,
        methods=methods,
        workers=12,
        lookahead_trials=20,
        save_json=RES / "final_blind_paired.json",
        save_rows_pkl=RES / "final_blind_paired_rows.pkl",
    )
    print_paired_table(paired_sum, methods)
    src_breakdown = _print_source_breakdown(RES / "final_blind_paired_rows.pkl", methods)
    paired_sum["by_source"] = src_breakdown
    (RES / "final_blind_paired.json").write_text(json.dumps(paired_sum, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) 严格盲测集 Axis A（多模型全对局同经济换摆位评测）
    print("\n>>> [2/3] 严格隔离盲测集多模型全对局换摆位评测（202600 盲测种子）...", flush=True)
    all_ep: list[dict[str, Any]] = []
    ep_out = RES / "final_blind_episodes.json"

    def _save() -> None:
        ep_out.write_text(json.dumps(all_ep, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2a. V8.4 总冠军：官方 200 局完整裁判（fixed100 + unseen100，默认护栏 + RAW 零护栏）
    all_ep.extend(_run_ep_block("V8.4_GrandChamp_Fixed100", V84_CHAMP, ["ml", "old_rule_v7", "nana", "nana_fast"], seed_base=90000, episodes=100, raw=False))
    _save()
    all_ep.extend(_run_ep_block("V8.4_GrandChamp_Fixed100", V84_CHAMP, ["ml", "old_rule_v7", "nana", "nana_fast"], seed_base=90000, episodes=100, raw=True))
    _save()
    all_ep.extend(_run_ep_block("V8.4_GrandChamp_Blind100", V84_CHAMP, ["ml", "old_rule_v7", "nana", "nana_fast"], seed_base=202600, episodes=100, raw=False))
    _save()
    all_ep.extend(_run_ep_block("V8.4_GrandChamp_Blind100", V84_CHAMP, ["ml", "old_rule_v7", "nana", "nana_fast"], seed_base=202600, episodes=100, raw=True))
    _save()

    # 2b. V8.4 并列冠军（Stage2 A Clean PPO）：100 盲测局
    all_ep.extend(_run_ep_block("V8.4_CoChamp_Blind100", V84_COCHAMP, ["ml", "nana"], seed_base=202600, episodes=100, raw=False))
    _save()
    all_ep.extend(_run_ep_block("V8.4_CoChamp_Blind100", V84_COCHAMP, ["ml", "nana"], seed_base=202600, episodes=100, raw=True))
    _save()

    # 2c. V8.4 ExIt-Place（专门用前瞻蒸馏摆位训练的模型！）：100 盲测局
    all_ep.extend(_run_ep_block("V8.4_ExItPlace_Blind100", V84_EXIT, ["ml", "nana"], seed_base=202600, episodes=100, raw=False))
    _save()
    all_ep.extend(_run_ep_block("V8.4_ExItPlace_Blind100", V84_EXIT, ["ml", "nana"], seed_base=202600, episodes=100, raw=True))
    _save()

    # 2d. V8.3 冠军：100 盲测局
    all_ep.extend(_run_ep_block("V8.3_Champ_Blind100", V83_CHAMP, ["ml", "nana"], seed_base=202600, episodes=100, raw=False))
    _save()

    # 2e. 纯规则经济（StrongholdRulePolicy）：100 盲测局（old_rule_v7 vs nana）
    all_ep.extend(_run_ep_block("PureRuleEcon_Blind100", "rule_policy", ["old_rule_v7", "nana"], seed_base=202600, episodes=100, raw=False))
    _save()

    # 2f. 5 大阵营专精（维多利亚 / 叙拉古 / 炎 / 谢拉格 / 阿戈尔）：各 50 盲测局
    for f_slug in ("victoria", "siracusa", "yan", "kjerag", "aegir"):
        ck = RUNS / f"v8_v311_solo20_nolock_{f_slug}" / "checkpoints" / "best.pt"
        if ck.is_file():
            all_ep.extend(_run_ep_block(f"Solo20_{f_slug}_Blind50", str(ck), ["ml", "nana"], seed_base=202600, episodes=50, raw=False))
            _save()

    # 2g. 跨模式泛化验证：联机深渊（mode_multi_abyss, w22 模型）50 盲测局
    w22_cands = [
        RUNS / "v8_v311_w22_victoria" / "checkpoints" / "best.pt",
        RUNS / "v8_v311_w22_ursus" / "checkpoints" / "best.pt",
    ]
    w22_ck = next((p for p in w22_cands if p.is_file()), None)
    if w22_ck is None:
        gl = sorted(RUNS.glob("v8_v311_w22_*/checkpoints/best.pt"))
        w22_ck = gl[0] if gl else None
    if w22_ck is not None:
        all_ep.extend(
            _run_ep_block(
                f"CoopAbyss_{w22_ck.parent.parent.name}_Blind50",
                str(w22_ck),
                ["ml", "nana"],
                seed_base=202600,
                episodes=50,
                raw=False,
            )
        )
        _save()

    print(f"\n>>> [3/3] 全部严格盲测验收完成！总耗时 {time.perf_counter() - t0:.1f}s -> {ep_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
