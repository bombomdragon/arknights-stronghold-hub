"""5090 环境与基线模型只读勘察脚本（严格隔离在 D:\\nana_placement\\ 内运行）。"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

RL_DIR = Path(r"D:\stronghold_rl_ai")
if not RL_DIR.is_dir():
    RL_DIR = Path(__file__).resolve().parent.parent / "stronghold_rl_ai"
sys.path.insert(0, str(RL_DIR))

from combat_sim import WaveCatalog, load_maps  # noqa: E402


def main() -> int:
    print("=== 1. 核心代码哈希核对 ===")
    for fn in ("combat_sim.py", "env.py", "rule_policy.py", "model.py", "checkpoint_config.py"):
        p = RL_DIR / fn
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.is_file() else "MISSING"
        print(f"  {fn:<22s} {h}")

    print("\n=== 2. 硬件资源核查 ===")
    print(f"  CPU logical cores: {os.cpu_count()}")
    try:
        import torch
        print(f"  Torch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    except Exception as exc:
        print(f"  Torch import failed: {exc}")

    print("\n=== 3. 可用 ML Checkpoint 盘点 ===")
    runs_dir = RL_DIR / "runs"
    if runs_dir.is_dir():
        cands = []
        for pattern in (
            "v84_push_limit/**/best*.pt",
            "v83_push45/**/best*.pt",
            "v85_push65/**/best*.pt",
            "v8_v311_solo20_nolock*/checkpoints/best.pt",
            "v8_v311_pivot_generalist_w22/checkpoints/best.pt",
            "v8_v311_w22_*/checkpoints/best.pt",
        ):
            cands.extend(sorted(runs_dir.glob(pattern)))
        seen = set()
        import torch
        for p in cands:
            if p in seen:
                continue
            seen.add(p)
            try:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                meta = ck.get("meta") or {}
                rel = p.relative_to(runs_dir)
                print(
                    f"  {str(rel):<68s} | obs={ck.get('obs_dim')} act={ck.get('num_actions')} "
                    f"diff={meta.get('difficulty_mode')} r14={meta.get('r14_primary_clear')} "
                    f"pure={meta.get('pure_outcome_reward')} focus={meta.get('focus_faction')} "
                    f"d={ck.get('d_model')}"
                )
            except Exception as exc:
                print(f"  {p}: LOAD_ERR {exc}")

    print("\n=== 4. 全部 10 张官方地图拓扑 ===")
    maps = load_maps(RL_DIR / "data")
    for mid, m in sorted(maps.items()):
        up_set = {(int(x), int(y)) for x, y in m.upper_route if (int(x), int(y)) in m.tiles and m.tiles[(int(x), int(y))].on_route}
        lo_set = {(int(x), int(y)) for x, y in m.lower_route if (int(x), int(y)) in m.tiles and m.tiles[(int(x), int(y))].on_route}
        merge_cells = sorted(up_set & lo_set, key=lambda c: m.tiles[c].dist_to_blue)
        print(
            f"  {mid} {m.name:<12s} | H={len(m.high_tiles):2d} S={len(m.ground_safe_tiles):2d} "
            f"R={len(m.ground_route_tiles):2d} merge={len(merge_cells):2d} "
            f"sp={sorted(m.special_kinds)} fly={len(m.fly_cell_set):2d}"
        )
        for r in range(4):
            cells_s = []
            for c in range(7):
                t = m.tiles.get((c, r))
                if t is None:
                    cells_s.append("   X   ")
                else:
                    tag = "H" if t.is_high else ("S" if t.is_sealed_ground else f"R{t.route_hits}")
                    sp = t.special_terrain[:2] if t.special_terrain else ".."
                    cells_s.append(f"{tag:>2}:{sp}:{int(t.dist_to_blue):1d}")
            print(f"    r{r}: " + " ".join(cells_s))

    print("\n=== 5. Solo-20 敌方波次与 Boss 关键物理属性 ===")
    wc = WaveCatalog(RL_DIR / "data", difficulty_mode="mode_single_20")
    for r in (1, 4, 7, 10, 12, 13, 14, 15):
        groups = wc.groups_by_round.get(r, [])
        fly_g = 0
        invis_g = 0
        ranged_max = 0.0
        bosses = []
        for _, acts, is_b in groups:
            spawns, pv = wc._build_wave(r, acts, is_b, 1.0)
            if pv.has_flying:
                fly_g += 1
            if any(s.enemy.invisible for s in spawns):
                invis_g += 1
            ranged_max = max(ranged_max, max((s.enemy.attack_range for s in spawns), default=0.0))
            for s in spawns:
                if s.enemy.is_boss:
                    e = s.enemy
                    bosses.append(f"{e.name}(gate={s.gate},hp={int(e.hp)},atk={int(e.atk)},rng={e.attack_range:.1f},arts={int(e.arts)},def={int(e.defense)},res={int(e.res)},spd={e.speed:.2f},fly={int(e.flying)},inv={int(e.invisible)})")
        print(f"  R{r:2d}: groups={len(groups):2d} fly_groups={fly_g:2d} invis_groups={invis_g:2d} max_rng={ranged_max:.1f}")
        if bosses:
            for b in dict.fromkeys(bosses):
                print(f"       BOSS: {b}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
