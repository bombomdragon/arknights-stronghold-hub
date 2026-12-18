"""
在 5090 GPU 上用开发集 (fixed50: 90000..90049) 观测 V8.4 GrandChamp 基准的宏观运营节奏曲线，
仅用于大局观节拍对照（R1..R15 Lv/3C/6C/Lay/El/Eq/Ref/策略/阵营），绝不触碰 202600 盲测集。
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from bench_harness import RL_DIR  # noqa: E402
from env import StrongholdRLEnv  # noqa: E402
from checkpoint_config import evaluation_kwargs, load_model  # noqa: E402

V84_CHAMP = str(RL_DIR / "runs" / "v84_push_limit" / "phase1_ban_oracle_dagger" / "checkpoints" / "best.pt")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(V84_CHAMP, map_location=device, weights_only=False)
    eval_kw = evaluation_kwargs(ckpt)
    model = load_model(ckpt, device)
    model.eval()
    use_v8 = bool(eval_kw.get("enable_v8_obs", True))

    n_eps = 50
    envs = [
        StrongholdRLEnv(
            data_dir=RL_DIR / "data",
            seed=90000 + i,
            difficulty_mode="mode_single_20",
            enable_tile_placement=True,
            enable_v8_obs=use_v8,
            pure_outcome_reward=False,
        )
        for i in range(n_eps)
    ]
    obs_list = [e.reset(seed=90000 + i)[0] for i, e in enumerate(envs)]
    snaps: dict[int, list[dict[str, float]]] = defaultdict(list)
    last_infos: list[dict[str, Any]] = [{} for _ in range(n_eps)]
    active = [True] * n_eps

    with torch.no_grad():
        while any(active):
            idx_act = [i for i, a in enumerate(active) if a]
            obs_b = np.stack([obs_list[i] for i in idx_act]).astype(np.float32)
            msk_b = np.stack([envs[i].action_mask() for i in idx_act])
            t_obs = torch.from_numpy(obs_b).to(device)
            t_msk = torch.from_numpy(msk_b).to(device)
            logits, _ = model(t_obs, t_msk)
            acts = torch.argmax(logits.masked_fill(~t_msk, -1e9), dim=-1).cpu().numpy()

            for k, i in enumerate(idx_act):
                e = envs[i]
                act = int(acts[k])
                if (not e.in_placement_phase) and (not e.in_strategy_pick) and (not e.in_promo_shop) and act == 22:
                    bc = e._covenant_counts(e.board)
                    am = dict(e._active_covenants(bc))
                    top_c = max(e.catalog.core_covenants, key=lambda c: (bc.get(c, 0), e.layers.get(c, 0)))
                    snaps[e.round_num].append({
                        "lv": float(e.level),
                        "hp": float(e.hp),
                        "bn": float(len(e.board)),
                        "el": float(sum(1 for u in e.board if u.elite)),
                        "eq": float(sum(len(u.equips) for u in e.board)),
                        "lay": float(e.layers.get(top_c, 0)),
                        "c3": 1.0 if am.get(top_c, 0) >= 1 else 0.0,
                        "c6": 1.0 if am.get(top_c, 0) >= 2 else 0.0,
                        "ref": float(e.refreshes_this_round),
                        "wg": float(e.money if e.strategy_id != "band_cannot" else 0),
                    })
                o, _, done, _, info = e.step(act)
                obs_list[i] = o
                last_infos[i] = info
                if done:
                    active[i] = False

    fac_cnt: dict[str, list[bool]] = defaultdict(list)
    st_cnt: dict[str, list[bool]] = defaultdict(list)
    final_units: Counter[str] = Counter()
    final_equips: Counter[str] = Counter()
    r14_ok = 0
    r15_ok = 0
    for i, e in enumerate(envs):
        info = last_infos[i]
        ok14 = bool(info.get("real_r14_cleared", False))
        ok15 = bool(info.get("r15_boss_cleared", False) and not info.get("died_by_r14", False) and e.hp > 0)
        r14_ok += int(ok14)
        r15_ok += int(ok15)
        bc = e._covenant_counts(e.board)
        top_c = max(e.catalog.core_covenants, key=lambda c: (bc.get(c, 0), e.layers.get(c, 0)))
        fac_cnt[top_c].append(ok14)
        st_cnt[str(e.strategy_id)].append(ok14)
        for u in e.board:
            final_units[u.spec.name + ("*" if u.elite else "")] += 1
            for eq in u.equips:
                final_equips[eq.spec.name + ("*" if eq.elite else "")] += 1

    print(f"=== V8.4 GrandChamp ML Curve (dev50: 90000..90049) ===")
    print(f"  R14: {r14_ok}/{n_eps} ({100*r14_ok/n_eps:.1f}%) | R15: {r15_ok}/{n_eps} ({100*r15_ok/n_eps:.1f}%)")
    print("  Factions:", {k: f"{sum(v)}/{len(v)}({100*sum(v)/len(v):.0f}%)" for k, v in sorted(fac_cnt.items(), key=lambda kv: -len(kv[1]))})
    print("  Strats:  ", {k: f"{sum(v)}/{len(v)}({100*sum(v)/len(v):.0f}%)" for k, v in sorted(st_cnt.items(), key=lambda kv: -len(kv[1]))})
    print("  TopUnits:", final_units.most_common(15))
    print("  TopEqs:  ", final_equips.most_common(12))
    for r in range(1, 16):
        arr = snaps[r]
        if not arr:
            continue
        m = lambda k: sum(x[k] for x in arr) / len(arr)
        print(f"    R{r:2d} (n={len(arr):2d}): Lv={m('lv'):.2f} B={m('bn'):.1f} HP={m('hp'):4.1f} El={m('el'):.2f} Eq={m('eq'):4.1f} 3C={100*m('c3'):3.0f}% 6C={100*m('c6'):3.0f}% Lay={m('lay'):5.1f} Ref={m('ref'):.1f} Wg={m('wg'):.2f}")


if __name__ == "__main__":
    main()
