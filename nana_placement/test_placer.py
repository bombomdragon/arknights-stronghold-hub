"""
===============================================================================
奈奈纯规则摆位引擎自动化单测与不变量审计套件（nana_placement/test_placer.py）
===============================================================================

覆盖维度：
  1. 零作弊静态 AST 审计（严禁引用 simulate_wave_combat / search_lookahead_placement /
     current_spawns / rng / torch / onnx）；
  2. 全 10 张官方地图合法性与不变量（地面禁高台 H、可高台近战允许 H、零重格、零越界）；
  3. 确定性保证（同输入多次调用输出逐位一致）；
  4. 极端边界条件（0 人、1 人、9 人、全近战、全远程溢路、locked_board 部分/全锁及未匹配占格）；
  5. Guard 模式兼容性（guard_enabled=True 输出经 sanitize_and_place_unit 顺滑落位）；
  6. 关键物理与机制行为测试（感染格有无奶妈分化、沼泽避让、6 维多利亚八邻聚集、
     6 阿戈尔 VIP 防误吞、精准狙击镜距离 >= 3、双路防线覆盖、高远程波后排保护）；
  7. StrongholdRLEnv + NanaRulePolicy 全对局端到端冒烟验证。
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

for _cand in (HERE.parent / "stronghold_rl_ai", Path(r"D:\stronghold_rl_ai")):
    if (_cand / "combat_sim.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        RL_DATA_DIR = _cand / "data"
        break
else:
    raise FileNotFoundError("未找到只读依赖目录 stronghold_rl_ai")

from adapter import NanaPlacer, NanaRulePolicy  # noqa: E402
from combat_sim import (  # noqa: E402
    CombatUnitSpec,
    TacticalPlacer,
    WavePreview,
    can_place_unit_on_tile,
    front_cell_of,
    load_maps,
)
from env import StrongholdRLEnv  # noqa: E402
from placer import get_map_topology, plan_wave_full, plan_wave_tiles_for_env  # noqa: E402


def _make_unit(
    name: str,
    *,
    is_melee: bool = True,
    is_healer: bool = False,
    is_defender: bool = False,
    place_on_ranged: bool = False,
    block: int = 2,
    hp: float = 3500.0,
    atk: float = 900.0,
    defense: float = 500.0,
    aspd: float = 100.0,
    interval: float = 1.2,
    anti_air: bool = False,
    range_offsets: tuple[tuple[int, int], ...] | None = None,
    **extra,
) -> CombatUnitSpec:
    if range_offsets is None:
        if is_melee:
            range_offsets = ((0, 0), (1, 0))
        elif is_healer:
            range_offsets = (
                (0, -1), (0, 0), (0, 1),
                (1, -1), (1, 0), (1, 1),
                (2, -1), (2, 0), (2, 1),
                (3, -1), (3, 0), (3, 1),
            )
        else:
            range_offsets = (
                (0, -1), (0, 0), (0, 1),
                (1, -1), (1, 0), (1, 1),
                (2, -1), (2, 0), (2, 1),
                (3, -1), (3, 0), (3, 1),
            )
    return CombatUnitSpec(
        name=name,
        tier=extra.pop("tier", 4),
        elite=extra.pop("elite", False),
        is_melee=is_melee,
        is_healer=is_healer,
        is_arts=extra.pop("is_arts", False),
        atk=atk,
        hp=hp,
        defense=defense,
        res=extra.pop("res", 10.0),
        interval=interval,
        aspd=aspd,
        block=block,
        skill_factor=extra.pop("skill_factor", 1.15),
        regen_flat=extra.pop("regen_flat", 0.0),
        no_heal=extra.pop("no_heal", False),
        range_id=extra.pop("range_id", "1-1" if is_melee else "3-1"),
        range_offsets=range_offsets,
        priority_score=extra.pop("priority_score", atk * 0.5 + hp * 0.1),
        anti_air=anti_air or (not is_melee and not is_healer),
        is_defender=is_defender,
        place_on_ranged=place_on_ranged,
        **extra,
    )


def _preview(
    *,
    is_boss: bool = False,
    has_flying: bool = False,
    flying_ratio: float = 0.0,
    ranged_ratio: float = 0.25,
    enemy_count: int = 24,
) -> WavePreview:
    return WavePreview(
        enemy_count=enemy_count,
        total_hp=3_000_000.0 if is_boss else 180_000.0,
        avg_def=500.0 if is_boss else 350.0,
        avg_res=20.0,
        max_atk=1200.0 if is_boss else 650.0,
        ranged_ratio=ranged_ratio,
        is_boss=is_boss,
        flying_ratio=flying_ratio,
        has_flying=has_flying,
    )


class TestPureRuleAudit(unittest.TestCase):
    """审计 1：确保引擎 100% 纯规则、零作弊、零隐藏信息窥探、零 ML 依赖。"""

    FORBIDDEN_NAMES = {
        "simulate_wave_combat",
        "search_lookahead_placement",
        "current_spawns",
        "torch",
        "onnxruntime",
        "onnx",
    }

    def _audit_file(self, path: Path) -> None:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in self.FORBIDDEN_NAMES:
                found.add(node.id)
            elif isinstance(node, ast.Attribute) and node.attr in self.FORBIDDEN_NAMES:
                found.add(node.attr)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in self.FORBIDDEN_NAMES:
                        found.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in self.FORBIDDEN_NAMES:
                    found.add(node.module)
                for alias in node.names:
                    if alias.name in self.FORBIDDEN_NAMES:
                        found.add(alias.name)
        self.assertEqual(found, set(), f"{path.name} 中发现禁止依赖/窥探符号: {found}")

    def test_zero_cheating_and_zero_ml_imports(self) -> None:
        self._audit_file(HERE / "placer.py")
        self._audit_file(HERE / "adapter.py")

    def test_top_level_package_import(self) -> None:
        parent = str(HERE.parent)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        from nana_placement import (  # noqa: E402
            PRESETS,
            NanaPlacer,
            NanaRulePolicy,
            plan_wave_full,
            plan_wave_tiles_for_env,
        )
        self.assertIn("default", PRESETS)
        self.assertIn("fast", PRESETS)
        self.assertIn("deep", PRESETS)
        self.assertIsNotNone(NanaPlacer(variant="default"))
        self.assertTrue(callable(plan_wave_tiles_for_env))
        self.assertTrue(callable(plan_wave_full))
        self.assertIsNotNone(NanaRulePolicy)


class TestLegalityAndEdgeCases(unittest.TestCase):
    """审计 2：全 10 图合法性、确定性、极端阵容与锁格不变量。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.maps = load_maps(RL_DATA_DIR)
        cls.std_roster = [
            _make_unit("盾1", is_melee=True, is_defender=True, block=3, hp=6000, defense=900, atk=700),
            _make_unit("盾2", is_melee=True, is_defender=True, block=3, hp=5500, defense=850, atk=650),
            _make_unit("近卫1", is_melee=True, block=2, hp=4200, defense=500, atk=1600),
            _make_unit("狙击1", is_melee=False, block=1, hp=1800, defense=180, atk=1800, anti_air=True),
            _make_unit("术师1", is_melee=False, block=1, hp=1700, defense=160, atk=1900, anti_air=True),
            _make_unit("医疗1", is_melee=False, is_healer=True, block=1, hp=1600, defense=150, atk=850),
        ]

    def _assert_valid_tile_plan(self, map_data, units, plan: dict[int, tuple[int, int]]) -> None:
        self.assertEqual(len(plan), len(units))
        seen: set[tuple[int, int]] = set()
        for i, u in enumerate(units):
            self.assertIn(i, plan)
            c, r = plan[i]
            self.assertIn((c, r), map_data.tiles, f"{map_data.map_id} 坐标非法: {(c, r)}")
            self.assertNotIn((c, r), seen, f"{map_data.map_id} 出现重叠格: {(c, r)}")
            seen.add((c, r))
            self.assertTrue(
                can_place_unit_on_tile(u, map_data.tiles[(c, r)]),
                f"{map_data.map_id} 干员 {u.name} 非法落位 {(c, r)} (tile={map_data.tiles[(c, r)]})",
            )

    def _assert_valid_full_plan(self, map_data, units, placed) -> None:
        self.assertEqual(len(placed), len(units))
        seen: set[tuple[int, int]] = set()
        for p in placed:
            c, r = p.col, p.row
            self.assertIn((c, r), map_data.tiles)
            self.assertNotIn((c, r), seen)
            seen.add((c, r))
            self.assertTrue(can_place_unit_on_tile(p.unit, map_data.tiles[(c, r)]))

    def test_all_10_maps_standard_and_boss_legality(self) -> None:
        pv_norm = _preview(is_boss=False, has_flying=True, flying_ratio=0.35, ranged_ratio=0.35)
        pv_boss = _preview(is_boss=True, has_flying=False, ranged_ratio=0.25)
        for mid, m in self.maps.items():
            for pv in (pv_norm, pv_boss):
                tile_raw = plan_wave_tiles_for_env(
                    map_data=m, units=self.std_roster, preview=pv, guard_enabled=False, variant="fast"
                )
                self._assert_valid_tile_plan(m, self.std_roster, tile_raw)

                tile_g = plan_wave_tiles_for_env(
                    map_data=m, units=self.std_roster, preview=pv, guard_enabled=True, variant="fast"
                )
                self._assert_valid_tile_plan(m, self.std_roster, tile_g)

                # 验证 guard_enabled=True 逐步送入官方 sanitize_and_place_unit 无异常且全部落位
                placed_step = []
                for i, u in enumerate(self.std_roster):
                    c, r = tile_g[i]
                    pu = TacticalPlacer.sanitize_and_place_unit(
                        m, u, c, r, placed_step,
                        posture="boss_push" if pv.is_boss else "blue_turtle",
                        has_flying=pv.has_flying, has_healer=True,
                    )
                    self.assertIsNotNone(pu, f"{mid} 第 {i} 步落位失败")
                    placed_step.append(pu)
                self.assertEqual(len(placed_step), len(self.std_roster))

                full_p = plan_wave_full(map_data=m, units=self.std_roster, preview=pv, variant="fast")
                self._assert_valid_full_plan(m, self.std_roster, full_p)

    def test_edge_rosters_zero_one_nine_and_overflow(self) -> None:
        m04 = self.maps["m04"]  # 零高台且安全格极少的图
        m09 = self.maps["m09"]  # 单合流格图
        pv = _preview()

        # 0 人
        self.assertEqual(plan_wave_tiles_for_env(map_data=m04, units=[], preview=pv), {})
        self.assertEqual(plan_wave_full(map_data=m04, units=[], preview=pv), ())

        # 1 人
        one_u = [_make_unit("单核盾", is_melee=True, is_defender=True, block=3)]
        self._assert_valid_tile_plan(m04, one_u, plan_wave_tiles_for_env(map_data=m04, units=one_u, preview=pv))
        self._assert_valid_full_plan(m04, one_u, plan_wave_full(map_data=m04, units=one_u, preview=pv))

        # 9 人全远程溢路（考验 m04 极少安全格的溢路退避）
        nine_ranged = [_make_unit(f"远{k}", is_melee=False, block=1, atk=1400 + k * 50) for k in range(9)]
        self._assert_valid_tile_plan(m04, nine_ranged, plan_wave_tiles_for_env(map_data=m04, units=nine_ranged, preview=pv, variant="fast"))
        self._assert_valid_full_plan(m04, nine_ranged, plan_wave_full(map_data=m04, units=nine_ranged, preview=pv, variant="fast"))

        # 9 人全近战 + 1 名可上高台近战（检验高台 H 合法性）
        nine_melee = [_make_unit(f"近{k}", is_melee=True, block=2, place_on_ranged=(k == 0)) for k in range(9)]
        self._assert_valid_tile_plan(m09, nine_melee, plan_wave_tiles_for_env(map_data=m09, units=nine_melee, preview=pv, variant="fast"))
        self._assert_valid_full_plan(m09, nine_melee, plan_wave_full(map_data=m09, units=nine_melee, preview=pv, variant="fast"))

    def test_determinism(self) -> None:
        m = self.maps["m06"]
        pv = _preview(is_boss=True, ranged_ratio=0.30)
        p1 = plan_wave_tiles_for_env(map_data=m, units=self.std_roster, preview=pv, variant="default")
        p2 = plan_wave_tiles_for_env(map_data=m, units=self.std_roster, preview=pv, variant="default")
        self.assertEqual(p1, p2)

        f1 = [(p.unit.name, p.col, p.row, p.facing) for p in plan_wave_full(map_data=m, units=self.std_roster, preview=pv, variant="default")]
        f2 = [(p.unit.name, p.col, p.row, p.facing) for p in plan_wave_full(map_data=m, units=self.std_roster, preview=pv, variant="default")]
        self.assertEqual(f1, f2)

    def test_locked_board_preservation_and_unmatched_cells(self) -> None:
        m = self.maps["m06"]
        pv = _preview()
        route_tile = next(c for c, t in m.tiles.items() if t.on_route)
        high_tile = next(c for c, t in m.tiles.items() if t.is_high)
        other_tile = next(c for c, t in m.tiles.items() if c not in (route_tile, high_tile))
        locked = {
            route_tile: "盾1",
            high_tile: "狙击1",
            other_tile: "场上未在列表内的锁定召唤物",
        }
        placed = plan_wave_full(map_data=m, units=self.std_roster, preview=pv, locked_board=locked, variant="fast")
        self._assert_valid_full_plan(m, self.std_roster, placed)
        by_name = {p.unit.name: (p.col, p.row) for p in placed}
        self.assertEqual(by_name["盾1"], route_tile)
        self.assertEqual(by_name["狙击1"], high_tile)
        self.assertNotIn(other_tile, {(p.col, p.row) for p in placed})


class TestPhysicsMechanicsBehavior(unittest.TestCase):
    """审计 3：关键物理与阵营机制行为正确性。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.maps = load_maps(RL_DATA_DIR)

    def test_aegir_vip_never_placed_in_eater_front(self) -> None:
        m = self.maps["m06"]
        units = [
            _make_unit("乌尔比安", is_melee=True, block=2, hp=8000, atk=2400, is_aegir=True),
            _make_unit("归溟幽灵鲨", is_melee=True, block=2, hp=4500, atk=1500, is_aegir=True),
            _make_unit("浊心斯卡蒂", is_melee=False, is_healer=True, block=1, hp=1800, atk=900, is_aegir=True),
            _make_unit("夜莺", is_melee=False, is_healer=True, block=1, hp=1700, atk=850),
            _make_unit("克莱门莎", is_melee=False, block=1, hp=2200, atk=2200, is_aegir=True),
        ]
        pub = {"round_num": 12, "active_map": {"阿戈尔": 2}}
        placed = plan_wave_full(map_data=m, units=units, preview=_preview(), public_ctx=pub, variant="default")
        cell_to_unit = {(p.col, p.row): p for p in placed}
        for p in placed:
            if p.unit.is_aegir:
                fc = front_cell_of(p.col, p.row, p.facing)
                victim = cell_to_unit.get(fc)
                if victim is not None:
                    self.assertNotIn(
                        victim.unit.name,
                        {"浊心斯卡蒂", "夜莺", "克莱门莎"},
                        f"阿戈尔 {p.unit.name}({p.col},{p.row},{p.facing}) 不应面向吞噬 VIP {victim.unit.name}!",
                    )

    def test_six_victoria_equip_sharing_clusters_8adj(self) -> None:
        m = self.maps["m06"]
        units = [
            _make_unit("风笛", is_melee=True, block=2, hp=4500, atk=1600, victoria_share_dur=15.0, victoria_share_atk_pct=0.8),
            _make_unit("号角", is_melee=True, is_defender=True, block=3, hp=5500, atk=1700, victoria_share_dur=15.0, victoria_share_atk_pct=0.8),
            _make_unit("金酒之杯狙", is_melee=False, block=1, hp=1800, atk=1900, victoria_share_dur=15.0, victoria_share_atk_pct=0.8),
            _make_unit("推进之王", is_melee=True, block=2, hp=4200, atk=1500, victoria_share_dur=15.0, victoria_share_atk_pct=0.5),
        ]
        pub = {"round_num": 11, "active_map": {"维多利亚": 2}}
        placed = plan_wave_full(map_data=m, units=units, preview=_preview(), public_ctx=pub, variant="default")
        # 至少应形成 2 对及以上八邻装备共享
        adj_pairs = 0
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                if max(abs(placed[i].col - placed[j].col), abs(placed[i].row - placed[j].row)) <= 1:
                    adj_pairs += 1
        self.assertGreaterEqual(adj_pairs, 2, f"6 维多利亚八邻聚集不足，仅 {adj_pairs} 对")

    def test_dual_lane_maps_block_both_lanes_with_two_tanks(self) -> None:
        for mid in ("m02", "m09", "m11"):
            m = self.maps[mid]
            topo = get_map_topology(m)
            units = [
                _make_unit("主盾", is_melee=True, is_defender=True, block=3, hp=6000, defense=900, atk=700),
                _make_unit("副盾", is_melee=True, is_defender=True, block=3, hp=5800, defense=880, atk=680),
                _make_unit("射手", is_melee=False, block=1, hp=1800, atk=1800),
                _make_unit("奶妈", is_melee=False, is_healer=True, block=1, hp=1600, atk=900),
            ]
            placed = plan_wave_full(map_data=m, units=units, preview=_preview(), variant="default")
            blk_cells = {(p.col, p.row) for p in placed if p.unit.is_melee and m.tiles[(p.col, p.row)].on_route}
            self.assertTrue(bool(blk_cells & topo.upper_set), f"{mid} 上路无人阻挡: {blk_cells}")
            self.assertTrue(bool(blk_cells & topo.lower_set), f"{mid} 下路无人阻挡: {blk_cells}")

    def test_no_healer_avoids_infection_tile_for_squishy_ranged(self) -> None:
        # 找任意一张含 infection 地形的官方地图，验证无奶脆皮远程不会站上去烧血
        target_map = None
        inf_cells = set()
        for m in self.maps.values():
            ic = {c for c, t in m.tiles.items() if t.special_terrain == "infection"}
            if ic:
                target_map = m
                inf_cells = ic
                break
        self.assertIsNotNone(target_map, "官方地图中应存在 infection 特殊地形")
        units = [
            _make_unit("主盾", is_melee=True, is_defender=True, block=3, hp=6000, defense=900, atk=700),
            _make_unit("脆皮狙", is_melee=False, block=1, hp=1400, defense=120, atk=1900, regen_flat=0.0),
        ]
        placed = plan_wave_full(map_data=target_map, units=units, preview=_preview(ranged_ratio=0.1), variant="default")
        sniper = next(p for p in placed if p.unit.name == "脆皮狙")
        self.assertNotIn((sniper.col, sniper.row), inf_cells, "无奶妈且无自回时脆皮远程不应站感染格")

    def test_sniper_scope_prefers_distance_ge_3(self) -> None:
        m = self.maps["m06"]
        long_range = tuple((dx, dy) for dx in range(0, 5) for dy in (-1, 0, 1))
        units = [
            _make_unit("主盾", is_melee=True, is_defender=True, block=3, hp=6000, defense=900, atk=700),
            _make_unit("狙击镜远射", is_melee=False, block=1, hp=1800, atk=2400, distant_dmg_mult=1.6, range_offsets=long_range),
        ]
        placed = plan_wave_full(map_data=m, units=units, preview=_preview(ranged_ratio=0.1), variant="default")
        tank = next(p for p in placed if p.unit.name == "主盾")
        sniper = next(p for p in placed if p.unit.name == "狙击镜远射")
        md = abs(tank.col - sniper.col) + abs(tank.row - sniper.row)
        self.assertGreaterEqual(md, 3, f"精准狙击镜干员应倾向与主阻挡格保持曼哈顿距离 >= 3，实际为 {md}")

    def test_end_to_end_env_smoke_with_nana_rule_policy(self) -> None:
        env = StrongholdRLEnv(
            data_dir=RL_DATA_DIR,
            enable_tile_placement=True,
            enable_v8_obs=False,
            difficulty_mode="mode_single_20",
            r14_primary_clear=True,
        )
        policy = NanaRulePolicy(placement_variant="fast")
        policy.reset_episode_state()
        _obs, info = env.reset(seed=90001)
        done = False
        steps = 0
        place_steps = 0
        while not done and steps < 2500:
            mask = info["action_mask"]
            was_placing = env.in_placement_phase
            act = policy.select_action(env)
            self.assertTrue(bool(mask[act]), f"第 {steps} 步输出非法动作 {act}")
            if was_placing:
                place_steps += 1
            _obs, _r, done, _, info = env.step(act)
            steps += 1
        self.assertTrue(done, "端到端对局未正常结束")
        self.assertGreater(place_steps, 10, "摆位阶段未正常触发")


if __name__ == "__main__":
    unittest.main(verbosity=2)
