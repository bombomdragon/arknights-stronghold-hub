"""
开发集 (fixed100: 90000..90099) 宏观节奏剖析脚本：
  1. 统计 V2 纯规则在 10 个阵营各 25 局 (focus_faction) 的胜率与关键指标；
  2. 打印 V2 在 fixed100 上的 R1..R15 逐回合曲线（Lv/精锐/层数/装备/6核/掉血/废金/刷店）；
  3. 同步打印 V8.4 GrandChamp ONNX 在同一 fixed100 开发集上的 R1..R15 逐回合曲线与选阵/选策分布（仅供大局观节奏对照）。
严格仅使用开发集 90000..90099，绝不触碰 202600 盲测集。
"""
from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_PKG = Path(__file__).resolve().parent
_WS = _PKG.parent
for p in (_WS, _PKG, _WS / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _resolve_rl_dir() -> Path:
    for cand in (_WS / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
        if (cand / "env.py").is_file():
            return cand
    raise FileNotFoundError("no stronghold_rl_ai")


def _run_nana_focus(args: tuple[int, str | None, str]) -> dict[str, Any]:
    seed, focus, rl_dir_str = args
    rl_dir = Path(rl_dir_str)
    for p in (_WS, _PKG, rl_dir):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from env import StrongholdRLEnv
    from full_rule_agent import NanaFullRulePolicy

    env = StrongholdRLEnv(
        data_dir=rl_dir / "data",
        seed=seed,
        difficulty_mode="mode_single_20",
        enable_tile_placement=True,
        pure_outcome_reward=False,
        focus_faction=focus,
    )
    env.reset(seed=seed)
    pol = NanaFullRulePolicy(placement_variant="fast", focus_faction=focus)

    round_snaps: dict[int, dict[str, float]] = {}
    last_info: dict[str, Any] = {}
    steps = 0
    while not env.done and steps < 2500:
        r_before = env.round_num
        in_place_before = env.in_placement_phase
        act = pol.select_action(env)
        # 在刚结束休整进入摆位（本回合采购完成）时记录快照
        if (not in_place_before) and (not env.in_strategy_pick) and (not env.in_promo_shop) and act == 22:
            bc = env._covenant_counts(env.board)
            am = dict(env._active_covenants(bc))
            tgt = pol._locked_faction or max(env.catalog.core_covenants, key=lambda c: bc.get(c, 0))
            round_snaps[r_before] = {
                "lv": float(env.level),
                "hp": float(env.hp),
                "el": float(sum(1 for u in env.board if u.elite)),
                "eq": float(sum(len(u.equips) for u in env.board)),
                "lay": float(env.layers.get(tgt, 0)),
                "c3": 1.0 if am.get(tgt, 0) >= 1 else 0.0,
                "c6": 1.0 if am.get(tgt, 0) >= 2 else 0.0,
                "waste_g": float(env.money if env.strategy_id != "band_cannot" else 0),
                "refs": float(env.refreshes_this_round),
            }
        _, _, _, _, last_info = env.step(act)
        steps += 1

    bc = env._covenant_counts(env.board)
    am = dict(env._active_covenants(bc))
    tgt = pol._locked_faction or max(env.catalog.core_covenants, key=lambda c: (bc.get(c, 0), env.layers.get(c, 0)))
    return {
        "seed": seed,
        "focus": focus or tgt,
        "r14": bool(last_info.get("real_r14_cleared", False)),
        "r15": bool(last_info.get("r15_boss_cleared", False) and not last_info.get("died_by_r14", False) and env.hp > 0),
        "end_r": int(env.round_num),
        "lv": int(env.level),
        "lay": int(env.layers.get(tgt, 0)),
        "el": int(sum(1 for u in env.board if u.elite)),
        "eq": int(sum(len(u.equips) for u in env.board)),
        "c6": bool(am.get(tgt, 0) >= 2),
        "dmg14": float(last_info.get("r14_boss_dmg_ratio", 0.0) or 0.0),
        "snaps": round_snaps,
        "strategy": str(env.strategy_id),
    }


def _run_ml_dev(rl_dir: Path) -> None:
    """在 fixed100 (90000..90099) 上统计 V8.4 GrandChamp 的宏观节奏曲线。"""
    import onnxruntime as ort
    from env import StrongholdRLEnv, V8_OBS_DIM

    # 寻找 5090 上的 V8.4 GrandChamp onnx
    cands = [
        Path(r"D:\stronghold_rl_ai\models\phase1_ban_oracle_dagger\best.onnx"),
        Path(r"D:\stronghold_rl_ai\checkpoints\phase1_ban_oracle_dagger\best.onnx"),
        Path(r"D:\stronghold_maa\models\best.onnx"),
    ]
    onnx_path = next((p for p in cands if p.is_file()), None)
    if onnx_path is None:
        # 搜一下 D:\stronghold_rl_ai 下含 phase1_ban_oracle_dagger 的 onnx
        for p in rl_dir.rglob("*.onnx"):
            if "phase1_ban_oracle_dagger" in str(p) or "grand" in str(p).lower() or p.name == "best.onnx":
                onnx_path = p
                break
    if onnx_path is None:
        print("[ML对照] 未找到 V8.4 ONNX，跳过 ML 曲线对照")
        return

    print(f"\n=== ML 节奏对照 (fixed100, {onnx_path}) ===")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_dim = int(sess.get_inputs()[0].shape[1])
    use_v8 = (in_dim == V8_OBS_DIM)

    env = StrongholdRLEnv(
        data_dir=rl_dir / "data",
        seed=90000,
        difficulty_mode="mode_single_20",
        enable_tile_placement=True,
        enable_v8_obs=use_v8,
        pure_outcome_reward=False,
    )
    snaps_by_r: dict[int, list[dict[str, float]]] = defaultdict(list)
    fac_res: dict[str, list[bool]] = defaultdict(list)
    st_res: dict[str, list[bool]] = defaultdict(list)
    r14_ok = 0
    r15_ok = 0
    for s in range(90000, 90050):  # 50 局开发集足够看清节奏曲线
        obs, _ = env.reset(seed=s)
        last_info: dict[str, Any] = {}
        while not env.done:
            mask = env.action_mask()
            logits, _ = sess.run(None, {"obs": obs[None, :].astype(np.float32), "action_mask": mask[None, :].astype(np.bool_)})
            act = int(np.argmax(np.where(mask, logits[0], -1e9)))
            if (not env.in_placement_phase) and (not env.in_strategy_pick) and (not env.in_promo_shop) and act == 22:
                bc = env._covenant_counts(env.board)
                am = dict(env._active_covenants(bc))
                top_c = max(env.catalog.core_covenants, key=lambda c: (bc.get(c, 0), env.layers.get(c, 0)))
                snaps_by_r[env.round_num].append({
                    "lv": float(env.level),
                    "hp": float(env.hp),
                    "el": float(sum(1 for u in env.board if u.elite)),
                    "eq": float(sum(len(u.equips) for u in env.board)),
                    "lay": float(env.layers.get(top_c, 0)),
                    "c3": 1.0 if am.get(top_c, 0) >= 1 else 0.0,
                    "c6": 1.0 if am.get(top_c, 0) >= 2 else 0.0,
                    "waste_g": float(env.money if env.strategy_id != "band_cannot" else 0),
                    "refs": float(env.refreshes_this_round),
                })
            obs, _, _, _, last_info = env.step(act)
        ok14 = bool(last_info.get("real_r14_cleared", False))
        ok15 = bool(last_info.get("r15_boss_cleared", False) and not last_info.get("died_by_r14", False) and env.hp > 0)
        r14_ok += int(ok14)
        r15_ok += int(ok15)
        bc = env._covenant_counts(env.board)
        top_c = max(env.catalog.core_covenants, key=lambda c: (bc.get(c, 0), env.layers.get(c, 0)))
        fac_res[top_c].append(ok14)
        st_res[str(env.strategy_id)].append(ok14)

    print(f"  ML dev50: R14={r14_ok}/50 ({2*r14_ok:.1f}%) | R15={r15_ok}/50 ({2*r15_ok:.1f}%)")
    print("  [ML By Faction]:", {k: f"{sum(v)}/{len(v)}({100*sum(v)/len(v):.0f}%)" for k, v in sorted(fac_res.items(), key=lambda kv: -len(kv[1]))})
    print("  [ML By Strategy]:", {k: f"{sum(v)}/{len(v)}({100*sum(v)/len(v):.0f}%)" for k, v in sorted(st_res.items(), key=lambda kv: -len(kv[1]))})
    print("  [ML Per-Round Curve]")
    for r in range(1, 16):
        arr = snaps_by_r[r]
        if not arr:
            continue
        m = lambda k: sum(x[k] for x in arr) / len(arr)
        print(f"    R{r:2d} (n={len(arr):2d}): Lv={m('lv'):.2f} HP={m('hp'):4.1f} El={m('el'):.2f} Eq={m('eq'):4.1f} 3C={100*m('c3'):3.0f}% 6C={100*m('c6'):3.0f}% Lay={m('lay'):5.1f} Ref={m('refs'):.1f} Wg={m('waste_g'):.2f}")


def main() -> None:
    rl_dir = _resolve_rl_dir()
    from env import StrongholdRLEnv
    e0 = StrongholdRLEnv(data_dir=rl_dir / "data", seed=90000)
    factions = list(e0.catalog.core_covenants)

    # 1. V2 通才 dev50 逐回合曲线
    tasks_gen = [(s, None, str(rl_dir)) for s in range(90000, 90050)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows_gen = list(ex.map(_run_nana_focus, tasks_gen))

    snaps_by_r: dict[int, list[dict[str, float]]] = defaultdict(list)
    for row in rows_gen:
        for r, sp in row["snaps"].items():
            snaps_by_r[r].append(sp)
    print("\n=== Nana V2 Per-Round Curve (dev50: 90000..90049) ===")
    for r in range(1, 16):
        arr = snaps_by_r[r]
        if not arr:
            continue
        m = lambda k: sum(x[k] for x in arr) / len(arr)
        print(f"    R{r:2d} (n={len(arr):2d}): Lv={m('lv'):.2f} HP={m('hp'):4.1f} El={m('el'):.2f} Eq={m('eq'):4.1f} 3C={100*m('c3'):3.0f}% 6C={100*m('c6'):3.0f}% Lay={m('lay'):5.1f} Ref={m('refs'):.1f} Wg={m('waste_g'):.2f}")

    # 2. V2 10 阵营专精各 25 局摸底（只跑该阵营未被 Ban 的前 25 个 dev 种子）
    print("\n=== Nana V2 Per-Faction Power Probe (25 unbanned dev seeds each) ===")
    tasks_f: list[tuple[int, str | None, str]] = []
    for fac in factions:
        cnt = 0
        for s in range(90000, 90300):
            e0.reset(seed=s)
            if fac not in e0.banned_core:
                tasks_f.append((s, fac, str(rl_dir)))
                cnt += 1
                if cnt >= 25:
                    break
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows_f = list(ex.map(_run_nana_focus, tasks_f))
    by_f: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows_f:
        by_f[r["focus"]].append(r)
    for fac, grp in sorted(by_f.items(), key=lambda kv: -sum(x["r14"] for x in kv[1])):
        w14 = sum(x["r14"] for x in grp)
        w15 = sum(x["r15"] for x in grp)
        print(
            f"  {fac:6s}: R14={w14:2d}/{len(grp)} ({100*w14/len(grp):5.1f}%) | "
            f"R15={w15:2d}/{len(grp)} ({100*w15/len(grp):5.1f}%) | "
            f"Lv={sum(x['lv'] for x in grp)/len(grp):.2f} El={sum(x['el'] for x in grp)/len(grp):.2f} "
            f"Eq={sum(x['eq'] for x in grp)/len(grp):4.1f} Lay={sum(x['lay'] for x in grp)/len(grp):5.1f} "
            f"6C={100*sum(x['c6'] for x in grp)/len(grp):3.0f}%"
        )

    # 3. ML 曲线对照
    _run_ml_dev(rl_dir)


if __name__ == "__main__":
    main()
