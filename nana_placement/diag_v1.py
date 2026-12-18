"""快速逐局剖析 NanaFullRulePolicy 败因（仅用于开发集 90000..90099）。"""
from __future__ import annotations
import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_WS = _PKG.parent
for p in (_WS, _WS / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from env import StrongholdRLEnv
from nana_placement.full_rule_agent import NanaFullRulePolicy


def main() -> None:
    data_dir = (_WS / "stronghold_rl_ai" / "data") if (_WS / "stronghold_rl_ai" / "data").is_dir() else Path(r"D:\stronghold_rl_ai\data")
    for s in range(90000, 90016):
        e = StrongholdRLEnv(data_dir=data_dir, seed=s, difficulty_mode="mode_single_20", enable_tile_placement=True)
        e.reset(seed=s)
        p = NanaFullRulePolicy(placement_variant="fast")
        info = {}
        while not e.done:
            _, _, _, _, info = e.step(p.select_action(e))
        bc = e._covenant_counts(e.board)
        top = max(e.catalog.core_covenants, key=lambda c: (bc.get(c, 0), e.layers.get(c, 0)))
        board_str = ",".join(u.spec.name + ("*" if u.elite else "") + f"[{len(u.equips)}]" for u in e.board)
        print(
            f"s={s} fac={str(p._locked_faction):4s} st={e.strategy_id:13s} "
            f"R14={int(info['real_r14_cleared'])} R15={int(info['r15_boss_cleared'])} "
            f"endR={e.round_num:2d} hp={e.hp:2d} lv={e.level} lay={e.layers.get(top, 0):3d} "
            f"el={sum(u.elite for u in e.board)} eq={sum(len(u.equips) for u in e.board):2d} "
            f"eth={info['ethan_flips']} dmg14={info['r14_boss_dmg_ratio']:.2f} | {board_str}"
        )


if __name__ == "__main__":
    main()
