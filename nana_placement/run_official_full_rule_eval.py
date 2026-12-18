"""
===============================================================================
官方 200 局公平裁判终极对比验收脚本（nana_placement/run_official_full_rule_eval.py）
===============================================================================
在 5090 上一次性公平跑完「官方 200 局裁判集」= fixed100 (90000..90099) + 严格未触碰盲测 unseen100 (202600..202699)：
  对比对象（全部在完全相同的 StrongholdRLEnv(mode_single_20, enable_tile_placement=True) 与完全相同种子上运行）：
    1. NanaFullRulePolicy(fast)    [GUARDED & RAW] — 100% 纯规则全接管（无 ML / 无作弊）
    2. NanaFullRulePolicy(default) [GUARDED & RAW] — 100% 纯规则全接管（高精度摆位版）
    3. StrongholdRulePolicy        [GUARDED]       — 原版纯规则基线
    4. V8.4 Grand Champion         [GUARDED & RAW] — phase1_ban_oracle_dagger (ML 原生)
    5. V8.4 Co-Champion            [GUARDED & RAW] — stage2_V84_A_oracle_clean_ppo (ML 原生)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_PKG = Path(__file__).resolve().parent
_WS = _PKG.parent
for p in (_PKG, _WS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_harness import RL_DIR  # noqa: E402
from eval_full_rule import _run_one_episode  # noqa: E402

RUNS = RL_DIR / "runs"
V84_CHAMP = str(RUNS / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")
V84_COCHAMP = str(RUNS / "v84_push_limit" / "stage2_V84_A_oracle_clean_ppo" / "checkpoints" / "best.pt")


def _eval_rule_set(policy_kind: str, variant: str, raw: bool, seeds: list[int], workers: int = 16) -> dict[str, Any]:
    tasks = [(s, variant, raw, policy_kind, str(RL_DIR)) for s in seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run_one_episode, tasks))
    wall = time.perf_counter() - t0
    n = len(rows)
    r14 = sum(1 for r in rows if r["cleared_r14"])
    r15 = sum(1 for r in rows if r["cleared_r15"])
    return {
        "n": n,
        "r14": r14,
        "r14_pct": round(100.0 * r14 / n, 2),
        "r15": r15,
        "r15_pct": round(100.0 * r15 / n, 2),
        "avg_lv": round(sum(r["level"] for r in rows) / n, 2),
        "has6_pct": round(100.0 * sum(1 for r in rows if r["has_6core"]) / n, 1),
        "avg_lay": round(sum(r["core_layers"] for r in rows) / n, 1),
        "avg_el": round(sum(r["elites"] for r in rows) / n, 2),
        "avg_eq": round(sum(r["equips"] for r in rows) / n, 2),
        "wall_s": round(wall, 2),
        "episodes": rows,
    }


def _eval_ml_set(ckpt_path: str, raw: bool, seeds: list[int], batch_size: int = 25) -> dict[str, Any]:
    import torch
    from checkpoint_config import evaluation_kwargs, load_model
    from env import StrongholdRLEnv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    eval_kw = evaluation_kwargs(ckpt)
    model = load_model(ckpt, device)
    model.eval()
    use_v8 = bool(eval_kw.get("enable_v8_obs", True))

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for start in range(0, len(seeds), batch_size):
        chunk = seeds[start : start + batch_size]
        envs = [
            StrongholdRLEnv(
                data_dir=RL_DIR / "data",
                seed=s,
                difficulty_mode="mode_single_20",
                enable_tile_placement=True,
                enable_v8_obs=use_v8,
                pure_outcome_reward=raw,
            )
            for s in chunk
        ]
        obs_list = [e.reset(seed=s)[0] for e, s in zip(envs, chunk)]
        last_infos: list[dict[str, Any]] = [{} for _ in chunk]
        active = [True] * len(chunk)
        with torch.no_grad():
            while any(active):
                idxs = [i for i, a in enumerate(active) if a]
                ob = torch.from_numpy(np.stack([obs_list[i] for i in idxs]).astype(np.float32)).to(device)
                mk = torch.from_numpy(np.stack([envs[i].action_mask() for i in idxs])).to(device)
                logits, _ = model(ob, mk)
                acts = torch.argmax(logits.masked_fill(~mk, -1e9), dim=-1).cpu().numpy()
                for k, i in enumerate(idxs):
                    o, _, done, _, info = envs[i].step(int(acts[k]))
                    obs_list[i] = o
                    last_infos[i] = info
                    if done:
                        active[i] = False
        for e, s, info in zip(envs, chunk, last_infos):
            bc = e._covenant_counts(e.board)
            am = dict(e._active_covenants(bc))
            top_c = max(e.catalog.core_covenants, key=lambda c: (bc.get(c, 0), e.layers.get(c, 0)))
            rows.append({
                "seed": s,
                "cleared_r14": bool(info.get("real_r14_cleared", False)),
                "cleared_r15": bool(info.get("r15_boss_cleared", False) and not info.get("died_by_r14", False) and e.hp > 0),
                "level": int(e.level),
                "has_6core": bool(am.get(top_c, 0) >= 2),
                "core_layers": int(e.layers.get(top_c, 0)),
                "elites": int(sum(1 for u in e.board if u.elite)),
                "equips": int(sum(len(u.equips) for u in e.board)),
                "target_faction": str(top_c),
                "strategy": str(e.strategy_id),
            })
    wall = time.perf_counter() - t0
    n = len(rows)
    r14 = sum(1 for r in rows if r["cleared_r14"])
    r15 = sum(1 for r in rows if r["cleared_r15"])
    return {
        "n": n,
        "r14": r14,
        "r14_pct": round(100.0 * r14 / n, 2),
        "r15": r15,
        "r15_pct": round(100.0 * r15 / n, 2),
        "avg_lv": round(sum(r["level"] for r in rows) / n, 2),
        "has6_pct": round(100.0 * sum(1 for r in rows if r["has_6core"]) / n, 1),
        "avg_lay": round(sum(r["core_layers"] for r in rows) / n, 1),
        "avg_el": round(sum(r["elites"] for r in rows) / n, 2),
        "avg_eq": round(sum(r["equips"] for r in rows) / n, 2),
        "wall_s": round(wall, 2),
        "episodes": rows,
    }


def _combine(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    rows = a["episodes"] + b["episodes"]
    n = len(rows)
    r14 = sum(1 for r in rows if r["cleared_r14"])
    r15 = sum(1 for r in rows if r["cleared_r15"])
    return {
        "n": n,
        "r14": r14,
        "r14_pct": round(100.0 * r14 / n, 2),
        "r15": r15,
        "r15_pct": round(100.0 * r15 / n, 2),
        "avg_lv": round(sum(r["level"] for r in rows) / n, 2),
        "has6_pct": round(100.0 * sum(1 for r in rows if r["has_6core"]) / n, 1),
        "avg_lay": round(sum(r["core_layers"] for r in rows) / n, 1),
        "avg_el": round(sum(r["elites"] for r in rows) / n, 2),
        "avg_eq": round(sum(r["equips"] for r in rows) / n, 2),
    }


def main() -> None:
    fixed100 = list(range(90000, 90100))
    unseen100 = list(range(202600, 202700))

    specs: list[tuple[str, str, Any]] = [
        ("NanaFullRule(fast) [G]", "rule", ("nana", "fast", False)),
        ("NanaFullRule(fast) [RAW]", "rule", ("nana", "fast", True)),
        ("NanaFullRule(default) [G]", "rule", ("nana", "default", False)),
        ("NanaFullRule(default) [RAW]", "rule", ("nana", "default", True)),
        ("OldRulePolicy [G]", "rule", ("old_rule", "fast", False)),
        ("V8.4 GrandChamp ML [G]", "ml", (V84_CHAMP, False)),
        ("V8.4 GrandChamp ML [RAW]", "ml", (V84_CHAMP, True)),
        ("V8.4 CoChamp ML [G]", "ml", (V84_COCHAMP, False)),
        ("V8.4 CoChamp ML [RAW]", "ml", (V84_COCHAMP, True)),
    ]

    summary_table: dict[str, Any] = {}
    print("\n================ OFFICIAL 200-EPISODE FAIR REFEREE (fixed100 + BLIND unseen100) ================", flush=True)
    hdr = f"{'Model / Policy':<28s} | {'fixed100 R14/R15':>17s} | {'BLIND100 R14/R15':>17s} | {'200-EP R14/R15':>17s} | {'Lv':>4s} {'6C%':>5s} {'Lay':>5s} {'El':>4s} {'Eq':>4s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for label, kind, cfg in specs:
        if kind == "rule":
            pk, var, raw = cfg
            f_res = _eval_rule_set(pk, var, raw, fixed100)
            u_res = _eval_rule_set(pk, var, raw, unseen100)
        else:
            ck, raw = cfg
            f_res = _eval_ml_set(ck, raw, fixed100)
            u_res = _eval_ml_set(ck, raw, unseen100)
        c_res = _combine(f_res, u_res)
        print(
            f"{label:<28s} | {f_res['r14_pct']:5.1f}% / {f_res['r15_pct']:5.1f}%  | "
            f"{u_res['r14_pct']:5.1f}% / {u_res['r15_pct']:5.1f}%  | "
            f"{c_res['r14_pct']:5.1f}% / {c_res['r15_pct']:5.1f}%  | "
            f"{c_res['avg_lv']:4.2f} {c_res['has6_pct']:4.0f}% {c_res['avg_lay']:5.1f} {c_res['avg_el']:4.2f} {c_res['avg_eq']:4.1f}",
            flush=True,
        )
        summary_table[label] = {
            "fixed100": {k: v for k, v in f_res.items() if k != "episodes"},
            "unseen100": {k: v for k, v in u_res.items() if k != "episodes"},
            "official200": c_res,
        }

    out_path = _PKG / "results" / "official_200ep_full_rule_final.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved official 200-ep report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
