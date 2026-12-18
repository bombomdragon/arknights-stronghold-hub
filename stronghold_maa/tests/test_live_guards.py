"""实机执行边界。只使用本地假控制器和隔离的状态文件。"""
import os
import subprocess
import sys
import threading
from unittest.mock import Mock, patch

import numpy as np
import pytest

from test_controller_sync import _CallbackController
import run_live
from agent.actions import NativeMaaActions
from agent.main import StrongholdAgentController
from agent.onnx_brain import (
    ACT_BUY_START, ACT_END_TURTLE, ACT_EQUIP_DPS, ACT_EQUIP_TANK, ACT_REFRESH, ACT_SELL_EQUIP,
    ACT_SELL_START, ACT_UPGRADE,
)
from agent.runtime import debug_dir, file_lock
from agent.strategy_preferences import LABELS, RULE_PREFERENCES, opening_preferences
from agent.vision import DetailPanelReading, LiveScreenState, OcrBox, ShopSlotReading
from web_ui import MODEL_DISPLAY_CATALOG, StrongholdWebController

CFG = dict(brain="rule", model_path="rule:auto", strategy_id="band_amiya", map_id="m04",
           dry_run=False, auto_ready=True, max_actions_per_round=4, prefer_hotkeys=False)


def screen(**changes):
    fields = dict(width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
                  round_num=5, money=7, level=3, remaining_deploy=0,
                  shop_cards={0: ShopSlotReading(slot=0, name="截云", kind="operator", bought=False, price=2)})
    return LiveScreenState(**{**fields, **changes})


@pytest.fixture
def game(tmp_path, monkeypatch):
    ctrl = StrongholdAgentController(preview_path=tmp_path / "debug" / "preview.png")
    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": False, "click_inspect_uncertain": False})
    monkeypatch.setattr(NativeMaaActions, "_sleep", lambda *args: None)
    monkeypatch.setattr(ctrl, "_save_ai_memory_snapshot", lambda *a, **kw: None)
    monkeypatch.setattr(ctrl, "_save_live_preview", lambda *a, **kw: None)
    for method, result in {
        "detect_occupied_bench_slots": [], "detect_occupied_equip_slots": [],
        "recognize_board_map": ("m04", 0.1, 10.0), "is_shop_expanded": True,
        "is_sell_overlay_visible": False, "read_ready_confirm_dialog": None, "is_hand_full": False,
        "read_active_strategy_portrait": (None, 0, 0),
    }.items():
        monkeypatch.setattr(ctrl.vision, method, Mock(return_value=result))
    ctrl.vision.read_state = lambda *a, **kw: screen()
    brain = ctrl._get_brain("rule", "rule:auto")
    fake = _CallbackController(np.zeros((720, 1280, 3), np.uint8))
    return ctrl, brain, fake


def _deploy_session(game, monkeypatch, slots, remaining):
    ctrl, brain, fake = game
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = lambda *a, **kw: screen(remaining_deploy=remaining)
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(slots)
    ctrl.live_bench_slots = list(slots.items())
    ctrl.live_bench_meta = {slot: {"name": name, "elite": True} for slot, name in slots.items()}
    ctrl._unit_deploy_priority = lambda *a, **kw: 1
    ctrl._build_unit_candidate_cells = lambda *a, **kw: [(1, 1, "right"), (1, 2, "right"), (2, 1, "right")]
    drag = Mock()
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ready = ctrl.geo.ready_btn(1280, 720, 1.0)
    return drag, (ready.x, ready.y)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_bounces_leave_units_on_bench_without_pausing(game, monkeypatch, count):
    ctrl, brain, fake = game
    slots = dict(list({9: "陨星", 8: "卡涅利安", 7: "耶拉"}.items())[:count])
    drag, ready = _deploy_session(game, monkeypatch, slots, 8)
    brain.apply_memory_override({"board": [
        {"name": name, "col": idx, "row": 0, "elite": True}
        for idx, name in enumerate(slots.values())
    ]})
    brain.clear_memory_override()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert [call.args[0] for call in drag.call_args_list] == [9, 9, 8, 8][:2 * count]
    assert not ctrl.read_manual_control()["paused"] and fake.clicks == [ready]
    assert not ctrl.occupied_board_cells and not ctrl.board_unit_records and not ctrl._pending_board_verify
    assert dict(ctrl.live_bench_slots) == slots and all(m["elite"] for m in ctrl.live_bench_meta.values())
    assert not brain.env.board and {u.spec.name for u in brain.env.bench} == set(slots.values())
    assert ctrl._last_rem_deploy_corrected == 8
    ctrl._repair_after_board_verify.assert_not_called()
    brain.begin_rest_turn(6)
    assert not brain.env.board and {u.spec.name for u in brain.env.bench} == set(slots.values())


def test_bounce_does_not_spend_last_deployment_slot(game, monkeypatch):
    ctrl, brain, fake = game
    slots = {9: "陨星", 8: "角峰"}
    drag, ready = _deploy_session(game, monkeypatch, slots, 1)
    drag.side_effect = lambda slot, *a, **kw: slots.pop(8) if slot == 8 else None
    ctrl.execute_rest_turn(None, fake, CFG)
    assert [call.args[0] for call in drag.call_args_list] == [9, 9, 8]
    assert ctrl.board_unit_records == {(1, 1): "角峰"} and ctrl.live_bench_slots == [(9, "陨星")]
    assert ctrl._last_rem_deploy_corrected == 0 and fake.clicks == [ready]
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("case", ["manual", "battle", "promo", "blocked", "delayed", "ready_off"])
def test_deploy_rescan_never_drags_blindly(game, monkeypatch, case):
    ctrl, brain, fake = game
    drag, ready = _deploy_session(game, monkeypatch, {9: "耶拉"}, 1)

    def after(*a, **kw):
        if case == "manual":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if case in ("battle", "promo", "blocked"):
            ctrl.vision.is_shop_expanded.return_value = False
        if case == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(is_rest_phase=False, is_battle=True)
        if case == "promo":
            ctrl.vision.read_state = lambda *a, **kw: screen(in_promo_pick=True)
        if case == "delayed":
            ctrl.vision.is_shop_expanded.side_effect = iter([False, True])

    drag.side_effect = after
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": case != "ready_off"})
    assert drag.call_count == (2 if case in ("delayed", "ready_off") else 1)
    if case == "blocked":
        point = ctrl.geo.open_or_close_shop_btn(1280, 720, 1.0)
        assert fake.clicks == [(point.x, point.y)]
    else:
        assert fake.clicks == ([ready] if case == "delayed" else [])
    assert ctrl.read_manual_control()["paused"] == (case in ("manual", "blocked"))
    assert not ctrl._pending_board_verify and not ctrl.board_unit_records
    assert ctrl.live_bench_slots == [(9, "耶拉")]


def test_empty_scan_does_not_deploy_a_planned_unit(game, monkeypatch):
    ctrl, brain, fake = game
    drag, ready = _deploy_session(game, monkeypatch, {}, 1)
    ctrl.live_bench_slots = [(9, "陨星")]
    ctrl.execute_rest_turn(None, fake, CFG)
    drag.assert_not_called()
    assert not ctrl.board_unit_records and fake.clicks == [ready]


def test_bounced_slot_deferred_on_reentry_but_not_next_round(game, monkeypatch):
    ctrl, brain, fake = game
    drag, _ = _deploy_session(game, monkeypatch, {9: "陨星"}, 1)
    cfg = {**CFG, "auto_ready": False}
    ctrl.execute_rest_turn(None, fake, cfg)
    ctrl.execute_rest_turn(None, fake, cfg)
    assert drag.call_count == 2 and not fake.clicks
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, remaining_deploy=1)
    ctrl.execute_rest_turn(None, fake, cfg)
    assert drag.call_count == 4 and not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("status", ["ready", "hidden", "battle", "overlay", "pause"])
def test_ready_after_bounce_requires_current_button(game, monkeypatch, status):
    ctrl, brain, fake = game
    ctrl._last_turn_round = 1  # 从已识别整备槽的回合中途开始，不能触发新局清空名单。
    drag, ready = _deploy_session(game, monkeypatch, {9: "陨星"}, 8)
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, remaining_deploy=8, raw_ready="准备就绪")

    def change_before_ready(*args, **kw):
        if kw.get("phase") != "准备就绪前":
            return
        if status == "hidden":
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, raw_ready="")
        if status == "pause":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if status == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, is_rest_phase=False, is_battle=True)
        if status == "overlay":
            ctrl.vision.is_sell_overlay_visible.return_value = True

    ctrl._save_ai_memory_snapshot = change_before_ready
    ctrl.execute_rest_turn(object(), fake, CFG)
    assert drag.call_count == 2
    assert fake.clicks == ([ready] if status == "ready" else [])
    assert ctrl.read_manual_control()["paused"] == (status in ("hidden", "overlay", "pause"))


def _resume_session(game):
    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, remaining_deploy=0, raw_ready="准备就绪")
    ctrl.vision.recognize_board_map.return_value = ("m04", 21.05, 5.7)
    cells = list(brain.env.catalog.maps["m04"].tiles)[:9]
    ctrl.vision.rank_board_candidates = Mock(return_value=cells)
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl._pick_swap_pair = Mock(return_value=None)
    return cells, list(brain.env.catalog.operators)[:9], next(iter(brain.env.catalog.equipments))


def test_rebuild_checks_remembered_units_before_high_texture_empty_tiles(game):
    ctrl, brain, fake = game
    cells, names, _ = _resume_session(game)
    # 纹理最强的是未知空格，最后一个才是已记住的干员。仍需逐格点详情验证。
    ctrl.board_unit_records[cells[-1]] = names[0]
    ctrl.occupied_board_cells.add(cells[-1])
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading(names[0], "operator", 1.0, panel_opened=True),
        DetailPanelReading(None, None, panel_opened=False),
        *(DetailPanelReading(n, "operator", 1.0, panel_opened=True) for n in names[1:8]),
    ])
    ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "", "auto_ready": False})
    points = [c.args[3] for c in ctrl.inspect_point_via_detail.call_args_list]
    assert points[:2] == [ctrl.geo.board_cell_point(*cell, 1280, 720, shop_expanded=True)
                          for cell in (cells[-1], cells[0])]
    assert ctrl.board_unit_records == dict(zip([cells[-1]] + cells[1:8], names[:8]))
    assert not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_called_once()


@pytest.mark.parametrize("known", [0, 1])
def test_resume_restores_all_units_before_decision(game, known):
    ctrl, brain, fake = game
    cells, names, eq = _resume_session(game)
    if known:
        # 模拟部署动画使第一张补采帧和最后一张回核帧识图分差不足。
        ok, weak = ("m04", 21.05, 5.7), (None, 21.46, 3.48)
        ctrl.vision.recognize_board_map.side_effect = [ok, weak, ok, weak, ok]
        ctrl.board_unit_records[cells[0]] = names[0]
        ctrl.occupied_board_cells.add(cells[0])
        ctrl._set_board_unit_meta(cells[0], names[0], facing="left")
    ctrl.vision.detect_occupied_bench_slots.return_value = [8, 9]
    ctrl.vision.detect_occupied_equip_slots.return_value = [2]
    details = [
        DetailPanelReading(name, "operator", 1.0, elite=int(i == 0), equips=[eq] if not i else [], panel_opened=True)
        for i, name in enumerate(names)
    ]
    details.extend([DetailPanelReading("召唤物", "summon", 0.9, panel_opened=True),
                    DetailPanelReading(eq, "equipment", 1.0, panel_opened=True)])
    ctrl.inspect_point_via_detail = Mock(side_effect=details)

    def predict():
        assert ctrl.inspect_point_via_detail.call_count == 11
        assert ctrl.board_unit_records == dict(zip(cells, names[:8]))
        assert [u.spec.name for u in brain.env.board] == names[:8]
        assert brain.env.board[0].elite and ctrl.unit_equipped_items == {names[0]: [eq]}
        assert ctrl.board_unit_meta[cells[0]]["facing"] == ("left" if known else "")
        assert ctrl.live_bench_slots == [(8, names[8])] and ctrl._is_summon_bench_slot(9)
        assert [u.spec.name for u in brain.env.bench] == [names[8]]
        assert [item.spec.name for item in brain.env.equip_bag] == [eq]
        assert not brain._override_locked_fields and not ctrl._override_locked_fields
        assert not fake.clicks and not fake.swipes
        return ACT_END_TURTLE, 1.0

    brain.predict_action.side_effect = predict
    result = ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "", "auto_ready": False})
    assert not result.get("reason") and not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_called_once()
    assert ctrl.match_map_id == "m04"


@pytest.mark.parametrize("fault", [
    "map", "disabled", "blocked", "short", "unknown", "empty_twice", "count", "battle", "paused", "bag",
])
def test_resume_rejects_partial_roster_without_buying_or_ready(game, fault):
    ctrl, brain, fake = game
    cells, names, eq = _resume_session(game)
    ctrl.board_unit_records[cells[0]] = names[0]
    ctrl.occupied_board_cells.add(cells[0])
    brain.apply_memory_override({"board": [dict(col=cells[0][0], row=cells[0][1], name=names[0])]})
    brain.clear_memory_override()
    if fault == "map":
        ctrl.vision.recognize_board_map.return_value = ("m01", 3.0, 7.0)
    if fault == "disabled":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": False})
    if fault == "blocked":
        ctrl.vision.is_sell_overlay_visible.return_value = True
    if fault == "short":
        ctrl.vision.rank_board_candidates.return_value = cells[:6]
    if fault == "bag":
        ctrl.vision.detect_occupied_equip_slots.return_value = [0]

    def inspect(*args, **kwargs):
        i = ctrl.inspect_point_via_detail.call_count
        if fault == "empty_twice":
            return DetailPanelReading(None, None, 0.0, panel_opened=False)
        if fault == "unknown" and i == 2:
            return DetailPanelReading(names[1], "operator", 0.4, panel_opened=True)
        if fault == "count" and i == 8:
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, remaining_deploy=1)
        if fault == "paused":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if fault == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(round_num=6, is_rest_phase=False, is_battle=True)
        return DetailPanelReading(names[i - 1], "operator", 1.0, panel_opened=True)

    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    result = ctrl.execute_rest_turn(object(), fake, CFG)
    assert result.get("reason") and not fake.clicks and not fake.swipes
    assert ctrl.read_manual_control()["paused"] == (fault != "battle")
    brain.predict_action.assert_not_called()
    assert ctrl.board_unit_records == {cells[0]: names[0]}
    assert [u.spec.name for u in brain.env.board] == [names[0]]
    assert not brain._override_locked_fields and not ctrl.live_bench_slots
    expected = {"unknown": 2, "empty_twice": 2, "battle": 1, "paused": 1, "count": 8, "bag": 9}
    assert ctrl.inspect_point_via_detail.call_count == expected.get(fault, 0)


def test_rank_board_candidates_ignores_smooth_tiles(game):
    ctrl, brain, fake = game
    cells = [(0, 0), (1, 0), (2, 0), (3, 0)]
    img = np.full_like(fake.image, 200)
    for cell in cells[::2]:
        point = ctrl.geo.board_cell_point(*cell, 1280, 720, shop_expanded=True)
        x, y = point.x, point.y
        img[y - 30:y, x - 12:x + 12:2] = 25
    assert set(ctrl.vision.rank_board_candidates(img, cells)) == set(cells[::2])
    assert not ctrl.vision.rank_board_candidates(fake.image, cells)


def _board_image(ctrl, *cells):
    frame = np.full((720, 1280, 3), 190, dtype=np.uint8)
    for cell in cells:
        pt = ctrl.geo.board_cell_point(*cell, 1280, 720, shop_expanded=True)
        frame[pt.y - 30:pt.y + 3, pt.x - 16:pt.x + 16] = np.random.default_rng(77).integers(
            0, 180, (33, 32, 3), dtype=np.uint8,
        )
    return frame


def test_grid_scan_needs_a_local_change_and_same_camera(game):
    ctrl, brain, fake = game
    brain.set_map("m02")
    tiles = brain.env.map_data.tiles
    scan = ctrl.vision.scan_board
    before = scan(_board_image(ctrl, (1, 1)), tiles)
    after = scan(_board_image(ctrl, (1, 1), (1, 2), (4, 2)), tiles)
    assert set(after.scores) == {(1, 1), (1, 2)}  # (4, 2) 是地图障碍
    assert before.arrivals(after) == {(1, 2)}
    assert after.arrivals(before) == set()
    assert before.arrivals(scan(fake.image, tiles)) is None
    after.corners = tuple((x + 18, y) for x, y in after.corners)
    assert before.arrivals(after) is None


def test_grid_projection_and_grip_stay_in_viewport(game):
    ctrl, brain, fake = game
    geo = ctrl.geo
    ref = geo.deploy_drag_target(2, 1, 1280, 720, shop_expanded=True)
    frame = np.pad(_board_image(ctrl, (2, 1)), ((90, 90), (160, 160), (0, 0)))
    assert set(ctrl.vision.scan_board(frame, [(2, 1), (2, 0), (3, 1)]).scores) == {(2, 1)}
    assert geo.resolve_viewport(1600, 900) == (160, 90, 1280, 720)
    for col in range(7):
        for row in range(4):
            drop = geo.deploy_drag_target(col, row, 1600, 900, shop_expanded=True)
            assert drop == geo.board_cell_point(col, row, 1600, 900, shop_expanded=False)
            if (col, row) == (2, 1):
                assert (drop.x, drop.y) == (ref.x + 160, ref.y + 90)
            for facing in ("up", "down", "left", "right"):
                start, end = geo.facing_aim_segment(col, row, facing, 1600, 900)
                assert start == drop and 160 <= end.x < 1440 and 90 <= end.y < 810
                shift = {"left": start.x - end.x, "right": end.x - start.x,
                         "up": start.y - end.y, "down": end.y - start.y}
                assert shift[facing] > 0
    frame[:90] = 100
    assert geo.update_viewport_from_image(frame) == (0, 0, 1600, 900)
    geo.clear_active_viewport()
    rect = geo.bench_slot_rect(9, 1280, 720, shop_expanded=True)
    center = geo.bench_slot_point(9, 1280, 720, shop_expanded=True)
    assert ctrl.vision.bench_grip_point(fake.image, 9) == center
    fake.image[rect.y + rect.h // 4:rect.y + rect.h // 2, rect.x + rect.w // 5:rect.x + rect.w // 2:2] = 240
    grip = ctrl.vision.bench_grip_point(fake.image, 9)
    assert 0 < center.x - grip.x <= round(rect.w * .12)
    assert 0 < center.y - grip.y <= round(rect.h * .12)


def test_grid_candidates_respect_map_role_reservations_and_attack_direction(game):
    from types import SimpleNamespace

    ctrl, brain, _ = game
    build = ctrl._build_unit_candidate_cells
    brain.set_map("m02")
    team = (SimpleNamespace(unit=SimpleNamespace(name="耶拉"), col=1, row=1, facing="down"),)
    fallback = [(4, 2, "right"), (1, 1, "down"), (2, 1, "left")]
    used = set(brain.env.map_data.tiles) - {(1, 1)}
    assert build(brain, "陨星", team, used, fallback) == []
    assert build(brain, "耶拉", team, used, fallback) == [(1, 1, "down")]
    assert not build(brain, "未知干员", (), set(), fallback)
    assert not ctrl._build_summon_candidate_cells(brain, {}, set(brain.env.map_data.tiles), fallback)
    brain.set_map("m05")
    only_high = set(brain.env.map_data.tiles) - {(1, 0)}
    brain.get_preset_target_cells = Mock(return_value=[(1, 0, "left")])
    assert build(brain, "角峰", (), only_high, fallback, preferred_cell=(1, 0)) == []
    assert build(brain, "温蒂", (), only_high, fallback) == [(1, 0, "left")]
    brain.get_preset_target_cells.return_value = []
    assert build(brain, "陨星", (), only_high, fallback) == [(1, 0, "down")]


def test_grid_boss_cannot_move_to_obstacle_or_summon(game):
    from types import SimpleNamespace

    ctrl, brain, fake = game
    brain.set_map("m02")
    ctrl.board_unit_records = {(1, 1): "银灰"}
    ctrl.occupied_board_cells = {(1, 1)}
    ctrl.summon_board_cells = {(2, 1): "召唤物"}
    planned = tuple(SimpleNamespace(unit=SimpleNamespace(name="银灰"), col=x, row=y, facing="left")
                    for x, y in [(4, 2), (2, 1)])
    moves, _ = ctrl._boss_reposition(Mock(), brain, planned, shop_expanded=True, dry_run=True)
    assert moves == 0 and ctrl.board_unit_records == {(1, 1): "银灰"}


@pytest.mark.parametrize("change", ["move", "bounce", "lost_other", "duplicate"])
def test_grid_boss_push_requires_new_cell_and_vacated_source(game, change):
    from types import SimpleNamespace
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    src, dst, other = (1, 1), (2, 1), (3, 3)
    ctrl.board_unit_records = {src: "银灰", other: "耶拉"}
    ctrl.occupied_board_cells = {src, other}
    ctrl._set_board_unit_meta(src, "银灰", elite=True, facing="right")
    fake.image = _board_image(ctrl, src, other)
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    planned = (SimpleNamespace(unit=SimpleNamespace(name="银灰"), col=dst[0], row=dst[1], facing="left"),)
    seen = {"move": [dst, other], "bounce": [src, other], "lost_other": [dst], "duplicate": [src, dst, other]}
    actor.move_board_unit = Mock(side_effect=lambda *a, **kw: setattr(fake, "image", _board_image(ctrl, *seen[change])))
    kwargs = dict(shop_expanded=True, dry_run=False, place_fn=session.place)
    if change in ("lost_other", "duplicate"):
        with pytest.raises(_AutoInputStopped):
            ctrl._boss_reposition(actor, brain, planned, **kwargs)
        assert ctrl.read_manual_control()["paused"]
    else:
        moves, _ = ctrl._boss_reposition(actor, brain, planned, **kwargs)
        assert moves == int(change == "move")
    actor.move_board_unit.assert_called_once()
    expected = dst if change == "move" else src
    assert ctrl.board_unit_records == {expected: "银灰", other: "耶拉"}
    assert ctrl.board_unit_meta[expected]["elite"]


def test_grid_summon_range_follows_actual_owner_facing(game):
    ctrl, brain, _ = game
    brain.set_map("m02")
    meta = ctrl.vision.get_summon_meta("狼群")
    assert meta["ownerRangeOnly"]

    def options():
        return {(x, y) for x, y, _ in ctrl._build_summon_candidate_cells(brain, meta, set(), [])}

    assert not options()
    ctrl.board_unit_records[(2, 1)] = "伺夜"
    assert not options()
    ctrl._set_board_unit_meta((2, 1), "伺夜", elite=False, facing="right")
    right = options()
    assert (3, 1) in right and (1, 1) not in right and (2, 1) not in right
    ctrl._set_board_unit_meta((2, 1), "伺夜", elite=False, facing="left")
    left = options()
    assert (1, 1) in left and (3, 1) not in left


@pytest.mark.parametrize("landed", [True, False])
def test_grid_summon_does_not_trust_disappearing_slot(game, landed):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    ctrl._record_bench_summon(9, "召唤物")
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    first = ctrl._build_summon_candidate_cells(brain, ctrl.live_bench_summon_slots[9], set(), [])[0][:2]
    fake.image = _board_image(ctrl, first)

    def release(slot, x, y, facing, **kw):
        assert slot == 9 and (x, y) != first
        ctrl.vision.detect_occupied_bench_slots.return_value = []
        if landed:
            fake.image = _board_image(ctrl, first, (x, y))

    actor.deploy_from_bench = Mock(side_effect=release)
    kwargs = dict(safe_fallback_cells=[], cur_occ=[9], shop_expanded=True, deployment=session)
    if landed:
        count, _, slots = ctrl._deploy_bench_summons(actor, brain, **kwargs)
        assert count == 1 and not slots and not ctrl.live_bench_summon_slots
        assert ctrl.summon_board_cells == {actor.deploy_from_bench.call_args.args[1:3]: "召唤物"}
    else:
        with pytest.raises(_AutoInputStopped):
            ctrl._deploy_bench_summons(actor, brain, **kwargs)
        assert ctrl.read_manual_control()["paused"] and 9 in ctrl.live_bench_summon_slots
        assert not ctrl.summon_board_cells
    actor.deploy_from_bench.assert_called_once()
    assert not ctrl.board_unit_records and not ctrl.occupied_board_cells


def _landing_scene(game):
    from agent.main import _BoardDeployment

    ctrl, brain, fake = game
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    fake.image = _board_image(ctrl)
    return session, actor


@pytest.mark.parametrize("name,origin,target,device_name", [
    ("凯瑟琳", 8, 9, "爬行号·防护单元"), ("伺夜", 9, 9, "狼群"), ("伺夜", 8, 0, "狼群"),
])
def test_deploy_summoner_preserves_operator_and_actual_device_slot(game, name, origin, target, device_name):
    ctrl, brain, fake = game
    session, actor = _landing_scene(game)
    before = fake.image
    ctrl.live_bench_slots = [(origin, name)]
    ctrl.live_bench_meta[origin] = {"name": name, "elite": True}
    ctrl.vision.detect_occupied_bench_slots.return_value = [origin]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(remaining_deploy=int(frame is before))
    def release(*args, **kwargs):
        ctrl.vision.detect_occupied_bench_slots.return_value = [target]
        fake.image = _board_image(ctrl, (1, 1))
    actor.deploy_from_bench = Mock(side_effect=release)
    actual, slots, spawn = session.place(origin, name, (1, 1), "right")
    assert (actual, slots, spawn) == ((1, 1), [target], target)
    meta = ctrl._consume_deployed_operator(origin, name, spawn)
    assert meta == {"name": name, "elite": True} and not ctrl.live_bench_slots
    assert list(ctrl.live_bench_summon_slots) == [target]
    assert ctrl.live_bench_meta[target]["name"] == device_name
    assert not ctrl._sellable_bench_slots(slots)
    actor.deploy_from_bench.assert_called_once()


@pytest.mark.parametrize("name,after,remaining", [
    ("陨星", [9], 0), ("凯瑟琳", [9, 7], 0), ("凯瑟琳", [9], 1), ("伺夜", [8], 1),
])
def test_unexpected_bench_or_hud_changes_do_not_create_summons(game, name, after, remaining):
    from agent.main import _AutoInputStopped

    ctrl, brain, fake = game
    session, actor = _landing_scene(game)
    ctrl.vision.detect_occupied_bench_slots.return_value = [8]
    ctrl.vision.read_state = Mock(return_value=screen(remaining_deploy=remaining))
    def release(*args, **kwargs):
        ctrl.vision.detect_occupied_bench_slots.return_value = after
        fake.image = _board_image(ctrl, (1, 1))
    actor.deploy_from_bench = Mock(side_effect=release)
    with pytest.raises(_AutoInputStopped):
        session.place(8, name, (1, 1), "right", remaining=1)
    actor.deploy_from_bench.assert_called_once()
    assert not ctrl.live_bench_summon_slots


def test_multi_charge_summon_keeps_remaining_device_and_records_only_real_cell(game):
    ctrl, brain, fake = game
    session, actor = _landing_scene(game)
    name = "爬行号·防护单元"
    ctrl._record_bench_summon(9, name)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    def release(slot, x, y, facing, **kwargs):
        fake.image = _board_image(ctrl, (x, y))
    actor.deploy_from_bench = Mock(side_effect=release)
    count, _, slots = ctrl._deploy_bench_summons(
        actor, brain, safe_fallback_cells=[], cur_occ=[9], shop_expanded=True, deployment=session,
    )
    assert count == 1 and slots == [9]
    assert ctrl._is_summon_bench_slot(9) and ctrl.live_bench_meta[9]["name"] == name
    assert ctrl.summon_board_cells == {actor.deploy_from_bench.call_args.args[1:3]: name}
    assert not ctrl.board_unit_records
    actor.deploy_from_bench.assert_called_once()


@pytest.mark.parametrize("result", ["settles", "verified", "wrong_name", "wrong_hud", "wrong_panel"])
def test_long_flash_requires_hud_and_detail_if_not_stable(game, result):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    session, actor = _landing_scene(game)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = Mock(return_value=screen(remaining_deploy=int(result == "wrong_hud")))
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        "卡达" if result == "wrong_name" else "陨星", "operator", 1.0, panel_opened=result != "wrong_panel",
    ))
    def release(*a, **kw):
        ctrl.vision.detect_occupied_bench_slots.return_value = []
        off, on = _board_image(ctrl), _board_image(ctrl, (1, 1))
        sequence = iter([on, off, on, off, on, on if result == "settles" else off])
        fake.on_screencap = lambda sim: setattr(sim, "image", next(sequence, on))
    actor.deploy_from_bench = Mock(side_effect=release)
    if result in ("settles", "verified"):
        assert session.place(9, "陨星", (1, 1), "right", remaining=1) == ((1, 1), [], None)
    else:
        with pytest.raises(_AutoInputStopped):
            session.place(9, "陨星", (1, 1), "right", remaining=1)
    actor.deploy_from_bench.assert_called_once()
    assert ctrl.inspect_point_via_detail.call_count == int(result not in ("settles", "wrong_hud"))


def test_swap_vacancy_waits_for_hud_without_selling_again(game):
    ctrl, _, fake = game
    session, actor = _landing_scene(game)
    session.last_scan_frame = fake.image
    ctrl.vision.read_state = Mock(side_effect=[screen(remaining_deploy=n) for n in (0, 0, 1)])
    assert session.wait_for_vacancy() == 1
    assert not fake.clicks and not fake.swipes


def test_recall_pair_waits_for_return_animation_without_repeating_drag(game):
    ctrl, brain, _ = game
    ctrl.board_unit_records = {(1, 1): "拉普兰德"}
    ctrl.live_bench_slots = [(9, "拉普兰德")]
    actor = Mock()
    scan = Mock(side_effect=[(True, [9]), (True, [9]), (True, [9, 0])])
    assert ctrl._try_recall_pair(actor, brain, (1, 1), "拉普兰德", [9], shop_expanded=True,
                                 dry_run=False, rescan_fn=scan) == (0, True, [9, 0])
    actor.recall_from_board.assert_called_once()
    actor.sell_board_unit.assert_not_called()
    assert scan.call_count == 3


@pytest.mark.parametrize("before_count", [1, 0, None, 2])
def test_swap_tall_sprite_uses_saved_pre_drag_frame(game, before_count):
    from agent.main import _AutoInputStopped, _BoardDeployment

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.match_map_id = "m02"
    brain.set_map(ctrl.match_map_id)
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False)
    session = _BoardDeployment(ctrl, object(), fake, actor, brain, screen(), 1.0, set(), lambda st: st.is_rest_phase)
    prior = _board_image(ctrl)
    fake.image = prior
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl.vision.read_state = lambda ctx, frame, **kw: screen(
        remaining_deploy=before_count if np.array_equal(frame, prior) else 0, raw_ready="准备就绪")
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        "陨星", "operator", 1.0, elite=1, panel_opened=True))

    def release(slot, x, y, facing, **kw):
        fake.image = _board_image(ctrl, (x, y), (x, y - 1))
        ctrl.vision.detect_occupied_bench_slots.return_value = []

    actor.deploy_from_bench = Mock(side_effect=release)
    if before_count == 1:
        assert session.place(9, "陨星", (1, 1), "right") == ((1, 1), [], None)
        ctrl.inspect_point_via_detail.assert_called_once()
    else:
        with pytest.raises(_AutoInputStopped):
            session.place(9, "陨星", (1, 1), "right")
        ctrl.inspect_point_via_detail.assert_not_called()
    actor.deploy_from_bench.assert_called_once()


def test_grid_facing_requires_prompt_even_with_open_detail(game, monkeypatch):
    ctrl, _, fake = game
    monkeypatch.setattr(ctrl.vision, "has_detail_panel", lambda img: True)
    ocr = Mock(return_value=[OcrBox("售出", 0, 0, 40, 20)])
    monkeypatch.setattr(ctrl.vision, "_run_ocr", ocr)
    assert not ctrl.vision.has_facing_prompt(object(), fake.image)
    ocr.return_value = [OcrBox("拖回中心区域取消", 0, 0, 40, 20)]
    assert ctrl.vision.has_facing_prompt(object(), fake.image)


@pytest.mark.parametrize("case", [
    "occupied", "neighbor", "missing", "wrong", "disabled", "multiple", "far", "battle", "unstable",
    "tall", "tall_wrong_name", "tall_wrong_count",
])
def test_grid_live_drop_uses_verified_cell_only(game, monkeypatch, case):
    ctrl, brain, fake = game
    ctrl._last_turn_round = 1
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": case != "disabled"})
    slots = {9: "陨星"}
    ctrl.live_bench_slots = list(slots.items())
    ctrl.live_bench_meta = {9: {"name": "陨星", "elite": True}}
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(slots)
    ctrl.vision.read_state = lambda *a, **kw: screen(round_num=1, remaining_deploy=8 if slots or case == "tall_wrong_count" else 7,
                                                    raw_ready="准备就绪")
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    brain.plan_board_deployment = Mock(return_value=())
    brain.get_preset_target_cells = Mock(return_value=[(1, 1, "right")])
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading(
        None if case == "missing" else "耶拉" if case in ("wrong", "tall_wrong_name") else "陨星",
        "operator", 1.0, elite=1, panel_opened=case != "missing",
    ))
    initial = [(1, 1)] if case == "occupied" else []
    fake.image = _board_image(ctrl, *initial)

    def land(slot, x, y, facing, **kw):
        assert slot == 9 and kw.get("grip") is not None
        assert (x, y) == ((1, 2) if initial else (1, 1))
        slots.clear()
        observed = {"occupied": [(x, y)], "missing": [], "multiple": [(1, 1), (2, 1)],
                    "far": [(3, 1)]}.get(case, [(2, 1)])
        if case.startswith("tall"):
            observed = [(x, y - 1), (x, y)]
        fake.image = _board_image(ctrl, *initial, *observed)
        if case == "battle":
            ctrl.vision.read_state = lambda *a, **kw: screen(is_rest_phase=False, is_battle=True)
        if case == "unstable":
            samples = iter([fake.image, _board_image(ctrl)] * 3)
            fake.on_screencap = lambda sim: setattr(sim, "image", next(samples, sim.image))

    drag = Mock(side_effect=land)
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    ctrl.execute_rest_turn(object(), fake, {**CFG, "map_id": "m02"})
    drag.assert_called_once()
    if case in ("neighbor", "occupied", "tall"):
        actual = {"neighbor": (2, 1), "occupied": (1, 2), "tall": (1, 1)}[case]
        assert ctrl.board_unit_records == {actual: "陨星"} and ctrl.occupied_board_cells == {actual}
        assert ctrl.board_unit_meta[actual]["elite"] and not ctrl.live_bench_slots
        assert [u.spec.name for u in brain.env.board] == ["陨星"]
        assert not ctrl.read_manual_control()["paused"]
        ready = ctrl.geo.ready_btn(1280, 720, 1.0)
        assert fake.clicks == [(ready.x, ready.y)]
    else:
        assert not ctrl.board_unit_records and not ctrl.occupied_board_cells
        assert ctrl.live_bench_slots == [(9, "陨星")] and not fake.clicks and not fake.swipes
        assert ctrl.read_manual_control()["paused"] == (case != "battle")
    if case in ("neighbor", "missing", "wrong", "tall", "tall_wrong_name"):
        verify = (1, 1) if case in ("missing", "tall", "tall_wrong_name") else (2, 1)
        assert ctrl.inspect_point_via_detail.call_count == 1
        assert ctrl.inspect_point_via_detail.call_args.args[3] == ctrl.geo.board_cell_point(
            *verify, 1280, 720, shop_expanded=True,
        )
    else:
        ctrl.inspect_point_via_detail.assert_not_called()


@pytest.mark.parametrize("changed", [{"is_rest_phase": False}, {"is_ready": True}])
def test_phase_change_cancels_remaining_gestures(game, changed):
    ctrl, brain, fake = game
    brain.predict_action = lambda: (ACT_REFRESH, 1.0)
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(**changed)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert fake.clicks == [(1216, 458)]
    assert not fake.swipes


def test_final_ready_needs_a_fresh_frame(game):
    ctrl, brain, fake = game
    brain.predict_action = lambda: (ACT_END_TURTLE, 1.0)
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(), screen(is_ready=True)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert not fake.clicks


def test_pause_after_inference_prevents_input(game):
    ctrl, brain, fake = game
    def predict():
        ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        return ACT_REFRESH, 1.0
    brain.predict_action = predict
    ctrl.execute_rest_turn(None, fake, CFG)
    assert not fake.clicks and not fake.swipes


def test_manual_stop_shopping_survives_pipeline_handoff(game):
    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "pending_commands": [{"cmd": "skip_shop_round"}]})
    ctrl.execute_manual_control(None, fake, CFG)
    brain.predict_action = Mock(return_value=(ACT_REFRESH, 1.0))
    ctrl.execute_rest_turn(None, fake, CFG)
    brain.predict_action.assert_not_called()
    assert not ctrl._skip_shop_requested and fake.clicks == [(1200, 103)]


@pytest.mark.parametrize("act", [ACT_EQUIP_DPS, ACT_SELL_EQUIP, ACT_SELL_START])
def test_no_fictitious_inventory_changes(game, act):
    ctrl, brain, fake = game
    from env import UnitInst
    if act == ACT_SELL_START:
        # 在 R5 已同步后设置待售卡，避免跨回合自动补位把干员移到棋盘。
        brain.begin_rest_turn(5)
        brain.env.bench = [UnitInst(spec=brain.env.catalog.operators["截云"], elite=False)]
        brain.env.board = []
    else:
        ctrl.apply_memory_override(dict(board=[dict(col=2, row=2, name="银灰")],
                                        equip_bag=[dict(slot=0, name="突袭手雷", role="dps")]))
    decisions = iter([act, ACT_END_TURTLE])
    masks = []
    def predict():
        masks.append(brain.env.action_mask())
        return next(decisions), 1.0
    brain.predict_action = predict
    with patch.object(brain, "apply_shadow_action", wraps=brain.apply_shadow_action) as advance:
        ctrl.execute_rest_turn(None, fake, CFG)
    advance.assert_not_called()
    assert not fake.swipes and fake.clicks == [(1200, 103)]
    if act == ACT_SELL_START:
        assert [u.spec.name for u in brain.env.bench] == ["截云"]
    else:
        assert [item.spec.name for item in brain.env.equip_bag] == ["突袭手雷"]
        assert not brain.env.board[0].equips
    assert not masks[1][act] and not masks[0][ACT_EQUIP_TANK]
    assert "action_mask" not in brain.env.__dict__


def test_upgrade_debit_then_delayed_ocr(game):
    ctrl, brain, fake = game
    brain.predict_action = Mock(side_effect=[(ACT_UPGRADE, 1.0), (ACT_END_TURTLE, 1.0)])
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(money=4), screen(money=4, level=4),
                                              screen(level=4), screen(level=4)])
    ctrl.execute_rest_turn(None, fake, CFG)
    assert brain.upgrade_blocked_round is None
    assert brain.predict_action.call_count == 2


def test_single_upgrade_does_not_confirm_two_levels(game, capsys):
    ctrl, brain, fake = game
    brain.predict_action = Mock(side_effect=[(ACT_UPGRADE, 1.0), (ACT_END_TURTLE, 1.0)])
    ctrl.vision.read_state = Mock(side_effect=[screen(level=1), screen(money=4, level=3),
                                              screen(money=4, level=2), screen(level=2), screen(level=2)])
    ctrl.execute_rest_turn(None, fake, CFG)
    log = capsys.readouterr().out
    assert "1 本 → 3 本" not in log and "1 本 → 2 本" in log
    assert brain.predict_action.call_count == 2


def test_money_rejects_low_score_and_separates_one_from_seven(game):
    ctrl, _, fake = game
    v = ctrl.vision
    rect = ctrl.geo.roi_money_box(1280, 720, 1.0)
    v._custom_ocr_fn = lambda *_: [OcrBox("7", 1193, 518, 13, 17, 0.610206)]
    assert v.read_money(None, fake.image) is None
    fake.image[rect.y + 8:rect.y + 23, rect.x + 16:rect.x + 21] = (0, 200, 250)
    assert v.read_money(None, fake.image) == 1
    fake.image[rect.y + 8:rect.y + 11, rect.x + 10:rect.x + 20] = (0, 200, 250)
    v._custom_ocr_fn = lambda *_: [OcrBox("7", 1181, 513, 25, 28, 0.95)]
    assert v.read_money(None, fake.image) == 7
    v._custom_ocr_fn = lambda *_: [OcrBox("17", 1181, 513, 25, 28, 0.95)]
    assert v.read_money(None, fake.image) == 17


@pytest.mark.parametrize("texts,hit", [
    (["资金", "不足"], True), (["不足"], True), (["准备就绪"], False), (["人手不足"], False),
])
def test_no_funds_even_when_ocr_splits_the_message(game, texts, hit):
    ctrl, _, fake = game
    ctrl.vision._custom_ocr_fn = lambda *_: [OcrBox(t, i * 30, 80, 30, 20) for i, t in enumerate(texts)]
    assert ctrl.vision.is_no_funds_toast(None, fake.image) is hit


def test_recheck_wallet_before_inference(game):
    ctrl, brain, fake = game
    st = screen(money=7, shop_cards={5: ShopSlotReading(5, "陨星", "operator", price=0)})
    ctrl.vision.read_money = Mock(return_value=1)
    ctrl.vision.read_state = Mock(side_effect=[screen(money=1), st, screen(is_rest_phase=False)])
    seen = []
    def predict():
        seen.append((brain.env.money, bool(brain.env.action_mask()[ACT_BUY_START + 5])))
        return (ACT_REFRESH if len(seen) == 1 else ACT_END_TURTLE), 1.0
    brain.predict_action = predict
    ctrl.execute_rest_turn(None, fake, CFG)
    assert seen == [(1, False), (1, False)]
    assert fake.clicks == [(1216, 458)]
    snap = ctrl.build_ai_memory_snapshot()
    assert snap["shop"][5]["cost"] == 2 and snap["shop"][5]["ocr_price"] == 0
    ctrl.vision.read_money.return_value = 7
    assert ctrl._verify_turn_money(None, lambda: fake.image, observed=7, previous=1, k=1.0) == 7


def test_unreadable_wallet_blocks_input(game):
    ctrl, brain, fake = game
    ctrl.vision.read_state = Mock(return_value=screen(money=None))
    ctrl.vision.read_money = Mock(return_value=None)
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_not_called()
    assert not fake.clicks and not fake.swipes


@pytest.mark.parametrize("kind,name,after,toast", [
    ("operator", "陨星", 1, False),
    ("operator", "陨星", 5, True),
    ("equipment", "不屈弹射器", 6, True),
    ("equipment", "不屈弹射器", 1, False),
])
def test_rejected_purchase_never_updates_either_ledger(game, kind, name, after, toast):
    ctrl, brain, fake = game
    fake.image[:40] = 200
    st = screen(shop_cards={5: ShopSlotReading(5, name, kind, tap_point=(988, 636))})
    ctrl.vision.read_state = Mock(return_value=st)
    ctrl.vision.is_no_funds_toast = Mock(return_value=toast)
    ctrl.vision.read_money = Mock(return_value=after)
    ctrl.vision.find_hand_change_slot = Mock(return_value=(0, None))
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 5, 1.0))
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.read_manual_control()["paused"] and "取消记账" in result["reason"]
    assert len(fake.clicks) == 2 and not fake.swipes
    brain.apply_shadow_action.assert_not_called()
    assert not ctrl.live_bench_slots and not brain.env.equip_bag and not ctrl._pending_board_merges


@pytest.mark.parametrize("after,confirmed", [(7, False), (5, True)])
def test_paid_buy_uses_new_occupied_slot_not_largest_brightness_change(game, after, confirmed):
    ctrl, brain, fake = game
    fake.image[:40] = 200
    old = fake.image
    fresh = old.copy()
    fresh[500:600, 930:1050] = 230
    fake.on_click = lambda f, pt: setattr(f, "image", fresh)
    st = screen(shop_cards={5: ShopSlotReading(5, "陨星", "operator", tap_point=(988, 550))})
    ctrl.vision.read_state = Mock(side_effect=[st, screen(is_rest_phase=False)])
    ctrl.vision.read_money = Mock(return_value=after)
    ctrl.vision.find_hand_change_slot = Mock(return_value=(0, None))
    ctrl.vision.detect_occupied_bench_slots = lambda image, **kw: [9] if image is old else [9, 8]
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 5, 1.0))
    brain.apply_shadow_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.live_bench_slots == ([(8, "陨星")] if confirmed else [])
    assert brain.apply_shadow_action.call_count == int(confirmed)


def _pending_pair(ctrl):
    for cell, facing in [((1, 2), "left"), ((2, 0), "right")]:
        ctrl.board_unit_records[cell] = "慕斯"
        ctrl.occupied_board_cells.add(cell)
        ctrl._set_board_unit_meta(cell, "慕斯", elite=False, facing=facing, equips=["不屈弹射器"] if facing == "left" else [])
    assert ctrl._reconcile_operator_merge_on_buy("慕斯", defer_board=True)
    assert all(m["uncertain"] for m in ctrl.board_unit_meta.values())


def test_merge_verifies_actual_survivor_before_next_decision(game):
    ctrl, brain, fake = game
    _pending_pair(ctrl)
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    ctrl.vision.board_cell_texture = Mock(return_value=0)
    ctrl.inspect_point_via_detail = Mock(side_effect=[
        DetailPanelReading(None, None, panel_opened=False),
        DetailPanelReading("慕斯", "operator", confidence=1.0, elite=1, panel_opened=True),
    ])
    ctrl.vision.read_state = Mock(side_effect=[screen(), screen(is_rest_phase=False)])
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    brain.predict_action.assert_not_called()
    assert ctrl.inspect_point_via_detail.call_count == 2
    assert ctrl.board_unit_records == {(2, 0): "慕斯"}
    m = ctrl.board_unit_meta[(2, 0)]
    assert m["elite"] and m["facing"] == "right" and m["equips"] == ["不屈弹射器"]
    assert not ctrl._pending_board_verify and not ctrl._pending_board_merges


@pytest.mark.parametrize("inspect,read", [
    (False, None),
    (True, DetailPanelReading("角峰", "operator", confidence=1.0, elite=1)),
    (True, DetailPanelReading("慕斯", "operator", confidence=1.0, elite=0)),
    (True, DetailPanelReading(None, None, panel_opened=False)),
])
def test_unresolved_merge_preserves_candidates_and_blocks_play(game, inspect, read):
    ctrl, brain, fake = game
    _pending_pair(ctrl)
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": inspect})
    ctrl.inspect_point_via_detail = Mock(return_value=read)
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(None, fake, CFG)
    assert ctrl.read_manual_control()["paused"] and not fake.clicks and not fake.swipes
    brain.predict_action.assert_not_called()
    assert len(ctrl.board_unit_records) == 2 and ctrl._pending_board_merges
    if not inspect:
        ctrl.inspect_point_via_detail.assert_not_called()
    ctrl.reset_match_state()
    assert not ctrl._pending_board_merges


def _r3_purchase(game, *, kind="operator", name="折桠", slot=3, money=5, price=2, promo=False):
    """用同一张卡的普通、待确认、已买三种帧模拟 MuMu，实机路径仍经过全部操作保护。"""
    from agent.geometry import PixelPoint
    from agent.main import _ShopPurchase

    ctrl, brain, fake = game
    ctrl.match_map_id = "m10"
    brain.set_map("m10")
    v = ctrl.vision
    normal = np.full_like(fake.image, 75)
    normal[:30] = 180
    selected, bought = normal.copy(), normal.copy()
    selected[540:700, 610:740] = (180, 200, 0)
    bought[540:700, 610:740] = (44, 14, 12)
    fake.image = normal
    pt = PixelPoint(668, 666)
    card = ShopSlotReading(slot, name, kind, tap_point=(666, 636), price=price)
    st = screen(round_num=3, remaining_deploy=8, raw_ready="准备就绪", money=money, level=1,
                shop_cards={slot: card}, in_promo_pick=promo)
    ctrl._last_turn_round = 3
    v.read_state = Mock(return_value=st)
    v.purchase_phase_active = Mock(return_value=True)
    v.purchase_confirm_point = Mock(side_effect=lambda ctx, frame, c, **kw: pt if frame is selected else None)
    v.purchase_card_vacated = Mock(side_effect=lambda before, after, c: after is bought)
    v.has_detail_panel = Mock(side_effect=lambda frame: frame is selected)
    v.is_no_funds_toast = Mock(return_value=False)
    v.is_bench_full_toast = Mock(return_value=False)
    v.read_money = Mock(side_effect=lambda ctx, frame, **kw: money - price if frame is bought else money)
    v.detect_occupied_bench_slots.side_effect = lambda frame, **kw: [9] if frame is bought else []
    ctrl._scan_equip_slots_safe = Mock(side_effect=lambda frame, **kw: [4] if frame is bought else [])
    actor = NativeMaaActions(fake, ctrl.geo, 1280, 720, dry_run=False, before_input=ctrl._check_auto_input)
    purchase = _ShopPurchase(ctrl, object(), actor, lambda: fake.post_screencap().wait().get(),
                             st, card, normal, price, set(), [])
    return purchase, normal, selected, bought


@pytest.mark.parametrize("next_step", [False, True])
def test_r3_delayed_purchase_credited_once_before_refresh(game, next_step):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    # 02:44:38 买入，先读到 5 金。稍后卡位 #3 消失、整备 #9 新增，实扣 2 金。
    feedback = iter([selected, normal, normal, bought] if next_step else [selected, normal, bought])
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected)
    def capture(sim):
        if len(sim.clicks) == 2:
            sim.image = next(feedback, bought)
    fake.on_screencap = capture
    after = screen(round_num=3, money=3, level=1, remaining_deploy=7, raw_ready="准备就绪", shop_cards={})
    ctrl.vision.read_state.side_effect = [purchase.state, after, screen(is_battle=True, is_rest_phase=False)]
    applied = []
    real_step = brain.apply_shadow_action
    def step(action):
        applied.append((action, brain.env.money))
        real_step(action)
    brain.apply_shadow_action = step
    def predict():
        if not applied:
            return ACT_BUY_START + 3, 1.0
        assert ctrl.live_bench_slots == [(9, "折桠")] and brain.env.money == 3
        assert [u.spec.name for u in brain.env.board + brain.env.bench] == ["折桠"]
        return ACT_REFRESH, 1.0
    brain.predict_action = predict
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert applied == [(ACT_BUY_START + 3, 5), (ACT_REFRESH, 3)]
    assert fake.clicks == [(666, 636), (668, 666), (1216, 458)]
    assert ctrl.vision.read_money.call_count == (4 if next_step else 3)
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("outcome", ["late", "no_charge", "stuck"])
def test_r3_confirmation_overlay_is_not_a_second_payment(game, outcome):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    purchase, normal, selected, bought = _r3_purchase(game, slot=5, money=2)
    def on_click(sim, xy):
        sim.image = selected if len(sim.clicks) <= 2 else {
            "late": bought, "no_charge": normal, "stuck": selected,
        }[outcome]
    fake.on_click = on_click
    if outcome == "stuck":
        with pytest.raises(_AutoInputStopped):
            purchase.run()
        assert ctrl.read_manual_control()["paused"]
    else:
        result = purchase.run()
        assert result.confirmed == (outcome == "late")
        assert result.unchanged == (outcome == "no_charge")
        assert not ctrl.read_manual_control()["paused"]
    assert len(fake.clicks) == 3
    assert fake.clicks[:2] == [(666, 636), (668, 666)]
    assert fake.clicks[2][1] < 400  # 只点空白关闭面板
    assert not fake.swipes


@pytest.mark.parametrize("reason", ["manual", "skip", "battle", "vanished", "missing", "already_paid"])
def test_r3_confirmation_checks_latest_frame_and_controls(game, reason):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    def select(sim, xy):
        sim.image = {"missing": normal, "already_paid": bought}.get(reason, selected)
    fake.on_click = select
    def phase(*a, **kw):
        if not fake.clicks:
            return True
        mc = ctrl.read_manual_control()
        if reason == "manual":
            ctrl._write_manual_control({**mc, "paused": True})
        if reason == "skip":
            ctrl._write_manual_control({**mc, "pending_commands": [{"cmd": "skip_shop_round"}]})
        if reason == "vanished":
            fake.image = normal
        return reason != "battle"
    ctrl.vision.purchase_phase_active.side_effect = phase
    if reason in ("manual", "battle", "skip"):
        with pytest.raises(_AutoInputStopped):
            purchase.run()
    else:
        result = purchase.run()
        assert result.confirmed == (reason == "already_paid")
    assert fake.clicks == [(666, 636)] and not fake.swipes


@pytest.mark.parametrize("budget", [2, 4])
def test_r3_two_confirmed_no_charges_end_shopping_without_manual_pause(game, budget):
    ctrl, brain, fake = game
    purchase, normal, selected, _ = _r3_purchase(game)
    purchase.state.shop_cards[5] = ShopSlotReading(5, "陨星", "operator", tap_point=(989, 636), price=2)
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if xy[1] == 636 else normal)
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START + i, 1.0) for i in (3, 5)])
    brain.apply_shadow_action = Mock()
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10", "max_actions_per_round": budget})
    assert fake.clicks == [(666, 636), (668, 666), (989, 636), (668, 666), (1200, 103)]
    brain.apply_shadow_action.assert_not_called()
    assert not ctrl.read_manual_control()["paused"] and not ctrl.live_bench_slots


@pytest.mark.parametrize("first_miss", [False, True])
def test_r3_last_purchase_rechecked_before_deploy_even_when_out_of_steps(game, first_miss):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    purchase.state.shop_cards[5] = ShopSlotReading(5, "陨星", "operator", tap_point=(989, 636), price=2)
    slots = ([5] if first_miss else []) + [3]
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if xy[1] == 636 else normal)
    frames = iter([normal, normal, normal, bought])
    def capture(sim):
        if len(sim.clicks) == 2 * len(slots):
            sim.image = next(frames, bought)
    fake.on_screencap = capture
    after = screen(round_num=3, money=3, remaining_deploy=0, raw_ready="准备就绪", level=1, shop_cards={})
    ctrl.vision.read_state.side_effect = lambda *a, **kw: after if fake.image is bought else purchase.state
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START + i, 1.0) for i in slots])
    brain.apply_shadow_action = Mock(wraps=brain.apply_shadow_action)
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10", "max_actions_per_round": len(slots)})
    brain.apply_shadow_action.assert_called_once_with(ACT_BUY_START + 3)
    assert ctrl.live_bench_slots == [(9, "折桠")] and brain.env.money == 3
    assert not ctrl.read_manual_control()["paused"]
    assert brain.predict_action.call_count == len(slots)


@pytest.mark.parametrize("fault", ["phase_changed", "card_changed", "manual"])
def test_r3_stale_decision_never_selects_a_card(game, fault):
    from agent.main import _AutoInputStopped

    ctrl, _, fake = game
    purchase, _, _, bought = _r3_purchase(game)
    def phase(*a, **kw):
        if fault == "manual":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        elif fault == "card_changed":
            fake.image = bought
        return fault != "phase_changed"
    ctrl.vision.purchase_phase_active.side_effect = phase
    with pytest.raises(_AutoInputStopped):
        purchase.run()
    assert not fake.clicks and not fake.swipes


def test_r3_free_promo_and_merge_need_independent_evidence(game):
    ctrl, brain, fake = game
    ctrl.board_unit_records = {(1, 1): "折桠", (1, 2): "折桠"}
    purchase, _, selected, bought = _r3_purchase(game, promo=True, price=0)
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: []
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else bought)
    brain.sync_live_state(purchase.state, map_id="m10")
    brain.apply_shadow_action = Mock()
    result = purchase.run()
    assert result.confirmed and result.new_slot is None and not ctrl._pending_board_merges
    purchase.commit(result, brain)
    assert not ctrl.live_bench_slots and "折桠" in ctrl._pending_board_merges
    with pytest.raises(RuntimeError):
        purchase.commit(result, brain)
    brain.apply_shadow_action.assert_called_once_with(ACT_BUY_START + 3)
    ctrl.vision.read_money.assert_not_called()


def test_r3_full_banner_alone_never_triggers_sale(game):
    ctrl, _, fake = game
    purchase, normal, selected, _ = _r3_purchase(game)
    ctrl.vision.is_hand_full.return_value = True
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else normal)
    result = purchase.run()
    assert result.unchanged and not result.full and not result.confirmed


@pytest.mark.parametrize("condition", ["confirmed", "pending", "no_debit", "not_sold", "unreadable"])
def test_occluded_equipment_requires_debit_and_sold_card(game, condition):
    ctrl, brain, fake = game
    p, _, _, bought = _r3_purchase(game, kind="equipment", name="坚守盾牌", price=1)
    ctrl._last_detected_bench_occ = [8, 9]
    ctrl._scan_equip_slots_safe = Mock(return_value=[])
    ctrl.vision.has_detail_panel = Mock(return_value=condition == "pending")
    ctrl.vision.purchase_card_vacated = Mock(return_value=condition != "not_sold")
    ctrl.vision.read_money = Mock(return_value={"no_debit": 5, "unreadable": None}.get(condition, 4))
    receipt = p._observe(bought, 1)
    assert receipt.confirmed == (condition == "confirmed")
    assert receipt.new_slot is None
    if receipt.confirmed:
        brain.sync_live_state(p.state, map_id="m10")
        brain.apply_shadow_action = Mock()
        p.commit(receipt, brain)
        assert ctrl._inspected_equip_cache[4].name == "坚守盾牌"
        brain.apply_shadow_action.assert_called_once()
    else:
        assert not ctrl._inspected_equip_cache
    assert not fake.clicks


@pytest.mark.parametrize("outcome", ["paid", "stale", "already_selected", "wrong_text", "cyan_text_changed"])
def test_purchase_rechecks_original_slot_before_one_payment(game, outcome):
    from agent.geometry import PixelRect
    from test_purchase_vision import _selected
    ctrl, _, fake = game
    p, normal, selected, bought = _r3_purchase(game)
    del ctrl.vision.purchase_confirm_point
    rect = PixelRect(610, 540, 116, 144)
    p.card.norm_rect = rect.to_norm_rect(1280, 720)
    tile = _selected()[391:535, 702:818]
    if outcome != "cyan_text_changed":
        tile[(tile == (234, 225, 3)).all(axis=2)] = (145, 198, 238)
    selected[540:684, 610:726] = tile
    changed = selected.copy()
    if outcome == "already_selected":
        fake.image = selected

    def read(frame, roi):
        assert frame is selected or frame is changed
        wrong = frame is changed or outcome == "wrong_text"
        return [OcrBox("无法购买" if wrong else "确认购买", roi.x, roi.y, roi.w, roi.h)]

    ctrl.vision._custom_ocr_fn = read

    def phase(ctx, frame, **kw):
        if frame is selected and outcome == "stale":
            fake.image = normal
        if frame is selected and outcome == "cyan_text_changed":
            fake.image = changed
        return True

    ctrl.vision.purchase_phase_active.side_effect = phase

    def action(sim, xy):
        sim.image = selected if xy == (666, 636) else bought

    fake.on_click = action
    p._select_and_confirm()
    expected = [] if outcome == "already_selected" else [(666, 636)]
    if outcome in ("paid", "already_selected"):
        expected.append((668, 652))
    assert fake.clicks == expected


@pytest.mark.parametrize("reason", ["wrong_price", "toast", "no_card_or_slot", "unpaid_slot", "unreadable", "missing_slot"])
def test_r3_real_conflict_still_pauses_without_recording(game, reason):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game)
    after = normal if reason == "no_card_or_slot" else bought
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected if len(sim.clicks) == 1 else after)
    ctrl.vision.read_money.side_effect = None
    ctrl.vision.read_money.return_value = {"wrong_price": 1, "unpaid_slot": 5, "unreadable": None}.get(reason, 3)
    if reason == "missing_slot":
        ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: []
    ctrl.vision.is_no_funds_toast.return_value = reason == "toast"
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    brain.apply_shadow_action = Mock()
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert ctrl.read_manual_control()["paused"] and not ctrl.live_bench_slots
    assert fake.clicks == [(666, 636), (668, 666)] and not fake.swipes
    brain.apply_shadow_action.assert_not_called()


def test_r3_folding_purchase_after_refresh_does_not_inherit_false_failure(game):
    """同一回合先在 #3 延迟成交，刷新后 #5 确认按钮滞留。只能记一次折桠。"""
    from agent.geometry import PixelPoint

    ctrl, brain, fake = game
    purchase, normal, selecting3, paid3 = _r3_purchase(game)
    refreshed = normal.copy()
    selecting5 = refreshed.copy()
    selecting5[540:700, 940:1080] = (180, 200, 0)
    card5 = ShopSlotReading(5, "折桠", "operator", tap_point=(989, 636), price=2)
    state3 = screen(round_num=3, level=1, money=3, remaining_deploy=0, raw_ready="准备就绪", shop_cards={})
    state5 = screen(round_num=3, level=1, money=2, remaining_deploy=0, raw_ready="准备就绪", shop_cards={5: card5})
    v = ctrl.vision
    v.read_state.side_effect = lambda ctx, f, **kw: purchase.state if f is normal else state3 if f is paid3 else state5
    v.purchase_confirm_point.side_effect = lambda ctx, f, c, **kw: (
        PixelPoint(668, 666) if c.slot == 3 and f is selecting3 else
        PixelPoint(1014, 672) if c.slot == 5 and f is selecting5 else None
    )
    v.has_detail_panel.side_effect = lambda f: f is selecting3 or f is selecting5
    v.read_money.side_effect = lambda ctx, f, **kw: 5 if f is normal else 3 if f is paid3 else 2
    v.detect_occupied_bench_slots.side_effect = lambda f, **kw: [] if f is normal or f is selecting3 else [9]
    feedback = iter([normal, normal, normal, paid3])
    def capture(sim):
        if len(sim.clicks) == 2:
            sim.image = next(feedback, paid3)
    def click(sim, xy):
        sim.image = {(666, 636): selecting3, (989, 636): selecting5, (1014, 672): selecting5}.get(xy, refreshed)
    fake.on_click, fake.on_screencap = click, capture
    brain.predict_action = Mock(side_effect=[(a, 1.0) for a in
                                             (ACT_BUY_START + 3, ACT_REFRESH, ACT_BUY_START + 5, ACT_END_TURTLE)])
    brain.apply_shadow_action = Mock(wraps=brain.apply_shadow_action)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, [9]))
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert [call.args[0] for call in brain.apply_shadow_action.call_args_list] == [ACT_BUY_START + 3, ACT_REFRESH]
    assert fake.clicks[:5] == [(666, 636), (668, 666), (1216, 458), (989, 636), (1014, 672)]
    assert len(fake.clicks) == 7 and fake.clicks[5][1] < 400 and fake.clicks[6] == (1200, 103)
    assert ctrl.live_bench_slots == [(9, "折桠")] and brain.env.money == 2
    assert not ctrl.read_manual_control()["paused"] and not fake.swipes


def test_r3_equipment_delayed_debit_records_new_slot_once(game):
    ctrl, brain, fake = game
    purchase, normal, selected, bought = _r3_purchase(game, kind="equipment", name="坚守盾牌", price=1)
    fake.on_click = lambda sim, xy: setattr(sim, "image", selected)
    feedback = iter([normal, bought])
    def capture(sim):
        if len(sim.clicks) == 2:
            sim.image = next(feedback, bought)
    fake.on_screencap = capture
    ctrl.vision.read_state.side_effect = [purchase.state, screen(is_battle=True, is_rest_phase=False)]
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl.execute_rest_turn(purchase.context, fake, {**CFG, "map_id": "m10"})
    assert len(fake.clicks) == 2 and not ctrl.live_bench_slots
    assert ctrl._inspected_equip_cache[4].name == "坚守盾牌"
    assert brain.env.money == 4 and len(brain.env.equip_bag) == 1


def test_two_unconfirmed_purchases_halt_before_ready(game):
    ctrl, brain, fake = game
    cards = {i: ShopSlotReading(i, "陨星", "operator") for i in (4, 5)}
    ctrl.vision.read_state = Mock(side_effect=[screen(shop_cards=cards), screen(shop_cards=cards)])
    ctrl.vision.read_money = Mock(return_value=7)
    brain.predict_action = Mock(side_effect=[(ACT_BUY_START + i, 1.0) for i in (4, 5)])
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(None, fake, CFG)
    assert "连续两次购买" in result["reason"]
    assert ctrl.read_manual_control()["paused"] and not fake.swipes
    assert len(fake.clicks) == 4 and (1200, 103) not in fake.clicks
    brain.apply_shadow_action.assert_not_called()


def test_post_merge_promo_and_balance_checked_before_next_purchase(game):
    ctrl, brain, fake = game
    from env import UnitInst
    brain.begin_rest_turn(5)
    brain.env.board = [UnitInst(spec=brain.env.catalog.operators["慕斯"], elite=False) for _ in range(2)]
    for cell in ((1, 2), (2, 0)):
        ctrl.board_unit_records[cell] = "慕斯"
        ctrl.occupied_board_cells.add(cell)
        ctrl._set_board_unit_meta(cell, "慕斯", elite=False, source="detail_panel")
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    # 无标题晋升页，必须先完成免费选牌并确认入队，才可以查棋盘。
    pair = screen(money=3, remaining_deploy=6, shop_cards={2: ShopSlotReading(2, "慕斯", "operator")})
    promo = screen(money=1, remaining_deploy=7, shop_cards={
        i: ShopSlotReading(i, n, "operator", tap_point=(670 + i * 160, 630))
        for i, n in enumerate(["耶拉", "青枳", "车尔尼"])
    })
    def regular():
        return screen(money=7, remaining_deploy=7, shop_cards={5: ShopSlotReading(5, "陨星", "operator")})
    ctrl.vision.read_state = Mock(side_effect=[pair, promo, regular(), regular(), screen(is_ready=True)])
    ctrl.vision.read_money = Mock(return_value=1)
    ctrl.vision.find_hand_change_slot = Mock(return_value=(8, None))
    ctrl.vision.board_cell_texture = lambda _, cell: int(cell == (2, 0))
    def inspect(*a, **kw):
        assert len(fake.clicks) == 4 and promo.in_promo_pick
        assert ctrl.live_bench_slots == [(8, "耶拉")]
        return DetailPanelReading("慕斯", "operator", 1.0, elite=1)
    ctrl.inspect_point_via_detail = Mock(side_effect=inspect)
    decisions = iter([ACT_BUY_START + 2, ACT_BUY_START + 3, ACT_END_TURTLE])
    def predict():
        act = next(decisions)
        if act == ACT_END_TURTLE:
            assert brain.env.money == 1 and not brain.env.action_mask()[ACT_BUY_START + 5]
        return act, 1.0
    brain.predict_action = Mock(side_effect=predict)
    result = ctrl.execute_rest_turn(None, fake, CFG)
    assert not result.get("reason") and not ctrl.read_manual_control()["paused"]
    assert brain.predict_action.call_count == 3 and ctrl.inspect_point_via_detail.call_count == 1
    assert len(fake.clicks) == 4 and ctrl.board_unit_records == {(2, 0): "慕斯"}
    assert ctrl.board_unit_meta[(2, 0)]["elite"]
    assert all(u.spec.name != "陨星" for u in brain.env.board + brain.env.bench)


def test_bounty_hot_setting_before_pick_and_confirmation(game):
    ctrl, _, fake = game
    def enable(on):
        ctrl._write_manual_control({**ctrl.read_manual_control(), "auto_pick_reward": on})
    def trigger(step):
        return ctrl.execute_guarded_click(None, fake, {"step": step}, (210, 480, 60, 40))
    enable(False)
    assert not trigger("bounty")["clicked"]
    enable(True)
    assert trigger("bounty")["clicked"]
    enable(False)
    assert not trigger("bounty_confirm")["clicked"]
    enable(True)
    assert not trigger("bounty_second")["clicked"]
    assert fake.clicks == [(640, 360)]


def test_single_match_settles_once_without_return_or_reconnect_loss(game):
    ctrl, _, fake = game
    overrides = run_live._auto_flow_override(False, {})
    assert "Stronghold_FlowReconnect" not in overrides
    assert overrides["Stronghold_FlowEnterSoloSim"]["enabled"] is False
    assert overrides["Stronghold_FlowStartSimulation"]["enabled"] is False
    ctrl._read_settlement_result = Mock(return_value="模拟完成")
    for name in ("Stronghold_FlowReturnHome", "Stronghold_FlowReturnHomeOcr", "Stronghold_SettlementReport"):
        assert overrides[name]["next"] == []
        ctrl.execute_match_flow(None, fake, overrides[name]["custom_action_param"])
    assert ctrl._matches_finished == 1 and ctrl._match_results == ["模拟完成"]
    assert not fake.clicks


def test_single_match_starts_only_when_lobby_is_visible():
    tasker = Mock()
    tasker.controller.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3))
    tasker.resource.get_node_data.return_value = {
        "recognition": {"type": "TemplateMatch", "param": {"template": ["lobby.png"]}}
    }
    detail = tasker.post_recognition.return_value.wait.return_value.get.return_value
    node = Mock()
    detail.nodes = [node]
    for hit in (False, True):
        node.recognition.hit = hit
        opening = run_live._at_opening_screen(tasker)
        assert opening is hit
        nodes = run_live._auto_flow_override(False, {}, at_opening=opening)
        assert nodes.get("Stronghold_FlowStartSimulation", {}).get("enabled", True) is hit
        assert nodes["Stronghold_FlowReturnHome"]["next"] == []
        assert not nodes["Stronghold_SettlementReport"]["custom_action_param"]["auto_next"]


def test_single_match_recognizes_solo_button_by_ocr():
    from maa.pipeline import JOCR, JRecognitionType

    tasker = Mock()
    tasker.controller.post_screencap.return_value.wait.return_value.get.return_value = np.zeros((720, 1280, 3))
    tasker.resource.get_node_data.return_value = {
        "recognition": {"type": "OCR", "param": {"expected": ["^独立模拟$"], "roi": [1080, 631, 186, 75]}}
    }
    tasker.post_recognition.return_value.wait.return_value.get.return_value.nodes = [Mock()]
    assert run_live._at_opening_screen(tasker)
    kind, param, _ = tasker.post_recognition.call_args.args
    assert kind == JRecognitionType.OCR and isinstance(param, JOCR)
    assert param.expected == ["^独立模拟$"]


@pytest.mark.parametrize("step", ["enter_solo", "enter_quick"])
def test_auto_next_ignores_old_quick_box_and_clears_stale_round_once(game, step):
    ctrl, brain, fake = game
    ctrl._last_turn_round = 12
    ctrl.match_map_id = "m03"
    ctrl.match_banned_core = {"大炎"}
    ctrl.live_bench_slots = [(9, "真理")]
    brain._last_synced_round = 12
    boxes = [OcrBox("个人模拟", 952, 540, 100, 45), OcrBox("极速模拟", 819, 650, 136, 36)]
    ctrl.vision._custom_ocr_fn = lambda *_: boxes
    cfg = {**CFG, "step": step, "auto_next": True}
    old_box = (757, 615, 66, 70)
    assert not ctrl.execute_match_flow(None, fake, cfg, box=old_box)["clicked"]
    assert not fake.clicks and ctrl.match_map_id == "m03"
    boxes.append(OcrBox("独立模拟", 1104, 650, 136, 36))
    assert ctrl.execute_match_flow(None, fake, cfg, box=old_box)["clicked"]
    assert fake.clicks == [(1172, 668)]
    assert ctrl._last_turn_round == 0 and not ctrl.match_map_id and not ctrl.match_banned_core
    assert not ctrl.live_bench_slots and brain._last_synced_round == 1
    assert ctrl._matches_finished == 0


@pytest.mark.parametrize("level", ["极速模拟", "标准模拟", "规程等级0", "", "规程等级21"])
def test_auto_start_requires_current_solo_level(game, level):
    ctrl, _, fake = game
    ctrl.vision._custom_ocr_fn = lambda *_: [
        OcrBox("开始模拟", 1080, 640, 146, 36),
        OcrBox(level, 20, 674, 100, 30),
        OcrBox("规程等级14", 1000, 315, 200, 48),  # 右侧列表里的未选等级
    ]
    res = ctrl.execute_match_flow(None, fake, {"step": "start_sim"}, box=(1019, 626, 58, 68))
    assert not res["clicked"] and not fake.clicks


@pytest.mark.parametrize("w,h,level", [(960, 540, 1), (1280, 720, 14), (1920, 1080, 20)])
def test_solo_opening_preserves_selected_level_and_scales_with_frame(game, w, h, level):
    ctrl, _, fake = game
    fake.image = np.full((h, w, 3), 100, np.uint8)
    def box(text, x, y):
        return OcrBox(text, round(w*x/1280)-32, round(h*y/720)-10, 64, 20)
    labels = [box("独立模拟", 1172, 668)]
    ctrl.vision._custom_ocr_fn = lambda *_: labels
    enter = {"step": "enter_solo"}
    start = {"step": "start_sim"}
    ctrl.execute_match_flow(None, fake, enter)
    assert not ctrl.execute_match_flow(None, fake, start)["clicked"]
    labels[:] = [box("开始模拟", 1152, 658), box(f"规程等级{level}", 71, 689)]
    assert not ctrl.execute_match_flow(None, fake, enter)["clicked"]
    ctrl.execute_match_flow(None, fake, start)
    assert fake.clicks == [(round(w*1172/1280), round(h*668/720)), (round(w*1152/1280), round(h*658/720))]


def test_command_not_returned_until_queue_write_succeeds(game):
    ctrl, _, _ = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True,
                                "pending_commands": [{"cmd": "click_ready"}]})
    with patch("agent.runtime.os.replace", side_effect=PermissionError("busy")):
        assert ctrl.pop_manual_commands() == []
    assert ctrl.read_manual_control()["paused"]
    assert ctrl.pop_manual_commands() == [{"cmd": "click_ready"}]
    assert ctrl.pop_manual_commands() == []


def test_consumer_serialized_with_new_pause_and_command(game, tmp_path):
    ctrl, _, _ = game
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.enqueue_manual_command({"cmd": "skip_shop_round"})[0]
    submitted = threading.Event()
    def send():
        submitted.set()
        web.update_manual_control({"paused": True})
        web.enqueue_manual_command({"cmd": "inspect_equips"})
    original = ctrl._write_manual_control
    thread = threading.Thread(target=send)
    def interleave(st):
        thread.start()
        assert submitted.wait(2)
        original(st)
    with patch.object(ctrl, "_write_manual_control", side_effect=interleave):
        assert [c["cmd"] for c in ctrl.pop_manual_commands()] == ["skip_shop_round"]
    thread.join(5)
    assert not thread.is_alive()
    assert ctrl.read_manual_control()["paused"]
    assert [c["cmd"] for c in ctrl.pop_manual_commands()] == ["inspect_equips"]


def test_new_pause_overrides_earlier_ready_command(game, tmp_path):
    ctrl, _, fake = game
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.enqueue_manual_command({"cmd": "click_ready"})[0]
    assert web.enqueue_manual_command({"cmd": "skip_shop_round"})[0]
    assert web.update_manual_control({"paused": True})[0]
    result = ctrl.execute_manual_control(None, fake, CFG)
    assert result["paused"] and result["executed"] == ["skip_shop_round"]
    assert not fake.clicks and ctrl.read_manual_control()["paused"]


def test_console_reopen_retains_manual_corrections(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    assert web.apply_ai_memory_patch({"round": 8, "money": 10, "strategy_id": "band_kjerag"})[0]
    assert web.apply_ai_memory_patch({"patch": {"ocr": {"money": 19}, "match": {"strategy_id": "band_kjerag2"}}})[0]
    reopened = StrongholdWebController(root_dir=tmp_path)
    mem = reopened.get_ai_memory_state()
    assert mem["ocr"]["round"] == 8 and mem["ocr"]["money"] == 19
    assert mem["match"]["strategy_id"] == "band_kjerag2"
    assert reopened.override_file.is_file()


def test_strict_channel_selection_and_lock():
    assert run_live._select_target("adb", [1], []) == ("", None)
    assert run_live._select_target("win32", [], [2]) == ("", None)
    assert run_live._select_target("auto", [1], [2]) == ("adb", 2)
    start = Mock(return_value=0)
    guarded = run_live._single_instance(start)
    with file_lock(debug_dir() / "run_live.lock"):
        assert guarded() == 5
        start.assert_not_called()
    assert guarded() == 0


def test_stop_failure_can_be_retried(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    proc = web._proc = Mock()
    proc.poll.return_value = None
    proc.terminate.side_effect = PermissionError("blocked")
    web._status = "running"
    assert not web.stop_task()[0]
    assert web._status == "running" and web._proc is proc
    proc.terminate.side_effect = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("fake", 3), 0]
    assert web.stop_task()[0] and web._status == "idle"
    proc.kill.assert_called_once()


def test_stop_drains_last_log_before_restarting(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    for turn in range(2):
        finished = threading.Event()
        def output():
            assert finished.wait(5)
            yield f"final line {turn}"

        proc = Mock()
        proc.stdout = output()
        proc.poll.side_effect = lambda: 0 if finished.is_set() else None
        proc.terminate.side_effect = finished.set
        proc.wait.return_value = 0
        with patch("web_ui.subprocess.Popen", return_value=proc), patch.object(web._job_guard, "bind"):
            assert web.start_task({"mode": "dry", "brain": "rule"})[0]
            reader = web._log_reader
            assert reader is not None
            assert web.stop_task()[0]
        assert not reader.is_alive() and web._log_reader is None
        status = web.get_status()
        assert status["status"] == "idle"
        assert status["logs"][-2]["text"] == f"final line {turn}"
        assert "已退出" in status["logs"][-1]["text"]


@pytest.mark.parametrize("stop", [False, True])
def test_inherited_log_writer_does_not_hold_console_open(tmp_path, stop):
    """另一写端仍开着，任务退出时也必须保留未换行的中文尾行并允许再次启动。"""
    web = StrongholdWebController(root_dir=tmp_path)
    for turn in range(2):
        rd, wd = os.pipe()
        with os.fdopen(rd, "rb", buffering=0) as reader, os.fdopen(wd, "wb", buffering=0) as writer:
            proc = Mock(stdout=reader)
            exited = threading.Event()
            proc.poll.side_effect = lambda: 0 if exited.is_set() else None
            proc.wait.return_value = 0
            proc.terminate.side_effect = exited.set
            with patch("web_ui.subprocess.Popen", return_value=proc), patch.object(web._job_guard, "bind"):
                assert web.start_task({"mode": "check", "brain": "rule"})[0]
            thread = web._log_reader
            writer.write(f"第{turn}轮\r\n中文尾行".encode("utf-8"))
            if stop:
                assert web.stop_task()[0]
            else:
                exited.set()
            thread.join(1.5)
            assert not thread.is_alive() and reader.closed
            status = web.get_status()
            assert status["status"] == "idle"
            assert [line["text"] for line in status["logs"][-3:-1]] == [f"第{turn}轮", "中文尾行"]
            assert "退出码=0" in status["logs"][-1]["text"]


def test_binary_log_pipe_preserves_split_utf8_and_final_line(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    src = (
        "import sys,time; w=sys.stdout.buffer; "
        "w.write(b'a'*65535 + '端'.encode()); w.flush(); time.sleep(.1); "
        "w.write('尾\\r\\n下一条'.encode()); w.flush()"
    )
    with subprocess.Popen([sys.executable, "-B", "-c", src], stdout=subprocess.PIPE, bufsize=0) as proc:
        web._pump_process_output(proc)
    logs = web.get_status()["logs"]
    assert logs[-3]["text"].endswith("端尾")
    assert logs[-2]["text"] == "下一条"
    assert "退出码=0" in logs[-1]["text"]


@pytest.mark.parametrize("hp", [None, 1, 18])
def test_self_check_missing_readings_do_not_publish_shadow_defaults(game, tmp_path, hp):
    ctrl, brain, _ = game
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, raw_ready="S.W.E.E.P.报告", hp=hp)
    snap = ctrl.build_ai_memory_snapshot(phase="画面自检")
    assert snap["ocr"]["unrecognized_check"] and not snap["shop"]
    for key in ("money", "round", "level", "hp", "upgrade_cost", "upgrade_cost_synced", "refresh_cost"):
        assert snap["ocr"][key] is None
    assert snap["shadow"]["money"] == brain.env.money
    assert ctrl._last_live_state.hp == hp
    assert ctrl.build_ai_memory_snapshot(phase="运营")["ocr"]["money"] == brain.env.money
    ctrl._last_live_state = screen(money=0, level=2, upgrade_cost=0, hp=13)
    real = ctrl.build_ai_memory_snapshot(phase="画面自检")["ocr"]
    assert not real["unrecognized_check"]
    assert (real["round"], real["money"], real["level"], real["hp"], real["upgrade_cost"]) == (5, 0, 2, 13, 0)
    web = StrongholdWebController(root_dir=tmp_path)
    web._live_metrics.update(round="5", money="20", level="3")
    web.append_log("ok", '[StrongholdMAA 自检报告] {"money":null,"level":null,"round":null}')
    assert all(web.get_status()["metrics"][k] == "-" for k in ("round", "money", "level"))


def test_self_check_keeps_low_hp_in_combat_and_locked_hp(game):
    ctrl, brain, _ = game
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, round_num=6, hp=1)
    combat = ctrl.build_ai_memory_snapshot(phase="画面自检")["ocr"]
    assert not combat["unrecognized_check"] and combat["hp"] == 1
    ctrl._last_live_state = LiveScreenState(width=1280, height=720, hp=1)
    ctrl.apply_memory_override({"hp": 9})
    locked = ctrl.build_ai_memory_snapshot(phase="画面自检")["ocr"]
    assert not locked["unrecognized_check"] and locked["hp"] == brain.env.hp == 9


def test_logs_and_strategy_preferences(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    assert web._process_log_level("[ERR] child return error") == "error"
    assert web._process_log_level("[Step 01] -> 购买") == "info"
    assert web._process_log_level("启动任务，按 Ctrl+C 可随时安全停止") == "info"
    assert web.get_status(9999)["logs"]
    assert web.get_status()["log_session"]
    meta = web._meta_cache
    for faction, ids in RULE_PREFERENCES.items():
        assert meta["rule_preferences"][faction] == [LABELS[sid] for sid in ids]
        assert opening_preferences("", faction, set()) == ids
    for filename, entry in MODEL_DISPLAY_CATALOG.items():
        assert [LABELS[sid] for sid in opening_preferences(filename, "", set())] == list(entry[3])
    assert opening_preferences("kjerag_v7_grid.onnx", "谢拉格", set())[0] == "band_kjerag2"


def test_shop_card_rect_ui100_aligns_closure_purchase_confirm():
    from test_purchase_vision import _selected
    from agent.geometry import PixelPoint, StrongholdGeometry
    from agent.onnx_brain import resolve_data_dir
    from agent.vision import ShopSlotReading, StrongholdVision

    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    vis = StrongholdVision(geo, data)

    r5_100 = geo.shop_card_rect(5, 960, 540, k=1.0, theme="closure")
    r4_100 = geo.shop_card_rect(4, 960, 540, k=1.0, theme="closure")
    r5_90 = geo.shop_card_rect(5, 960, 540, k=0.9, theme="closure")
    assert 698 <= r5_100.x <= 705 and 115 <= r5_100.w <= 119
    assert 120 <= (r5_100.x - r4_100.x) <= 124
    assert r5_90.w == 105 and r5_90.x == 730

    # 无动态 norm_rect 回退到静态 shop_card_rect 时，仍能准确命中 100% UI 可露希尔皮肤的青色确认购买按钮
    vis.detect_shop_theme = lambda _img: "closure"  # type: ignore[method-assign]
    card_static = ShopSlotReading(slot=5, name="折桠", kind="operator", price=2, norm_rect=None, tap_point=None)
    pt = vis.purchase_confirm_point(None, _selected(), card_static, k=1.0)
    assert isinstance(pt, PixelPoint)
    assert 750 <= pt.x <= 770 and 495 <= pt.y <= 515


def test_round_ocr_glitch_spike_and_non_r1_rollback_do_not_wipe_board(game):
    ctrl, brain, fake = game
    ctrl.board_unit_records = {(1, 1): "耶拉", (1, 2): "陨星"}
    ctrl.occupied_board_cells = {(1, 1), (1, 2)}
    ctrl.match_map_id = "m02"
    ctrl._last_turn_round = 6
    brain.predict_action = Mock(side_effect=[(ACT_REFRESH, 1.0), (ACT_REFRESH, 1.0), (ACT_END_TURTLE, 1.0)])
    # 同休整回合内 R6 -> R15 -> R6 单帧跳变不得触发 boss_push 或清空棋盘与地图
    ctrl.vision.read_state = Mock(side_effect=[
        screen(round_num=6, money=6),
        screen(round_num=15, money=5),
        screen(round_num=6, money=4),
        screen(round_num=6, money=4),
    ])
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 4})
    assert ctrl._last_turn_round == 6
    assert ctrl.match_map_id == "m02"
    assert ctrl.board_unit_records == {(1, 1): "耶拉", (1, 2): "陨星"}
    assert ctrl._last_posture != "boss_push"

    # 跨回合单帧非 R1 回退（R6 -> R5）同样不得清盘；真 R1 仍应立即重置新局
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = Mock(side_effect=[screen(round_num=5, money=4), screen(round_num=5, money=4)])
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 2})
    assert ctrl.match_map_id == "m02"
    assert ctrl.board_unit_records == {(1, 1): "耶拉", (1, 2): "陨星"}

    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.vision.read_state = Mock(side_effect=[screen(round_num=1, money=4), screen(round_num=1, money=4)])
    ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "map_id": None, "max_actions_per_round": 2})
    assert ctrl._last_turn_round == 1
    assert ctrl.board_unit_records == {}


def test_bench_ghost_slot_pruned_when_detail_panel_does_not_open(game):
    from agent.vision import DetailPanelReading

    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    bench_state = [9, 0]
    ctrl.vision.detect_occupied_bench_slots.side_effect = lambda *a, **kw: list(bench_state)
    ctrl.vision.read_state = Mock(return_value=screen(round_num=1, money=0, remaining_deploy=8))

    def fake_inspect(_ctx, _ctrl, _act, _pt, **kw):
        if kw.get("label") == "整备格#9":
            return DetailPanelReading(name="霜叶", kind="operator", confidence=1.0, panel_opened=True)
        return DetailPanelReading(name=None, kind="operator", confidence=0.0, panel_opened=False)

    ctrl.inspect_point_via_detail = Mock(side_effect=fake_inspect)
    dragged_slots = []

    def fake_deploy(slot, *a, **kw):
        dragged_slots.append(slot)
        if slot in bench_state:
            bench_state.remove(slot)

    # 拦截真实拖拽以验证不会对已剔除的 #0 空槽执行拖拽
    with patch.object(NativeMaaActions, "deploy_from_bench", side_effect=fake_deploy):
        ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "max_actions_per_round": 2})
    assert 0 not in ctrl.live_bench_meta
    assert 0 not in ctrl._last_detected_bench_occ
    assert dragged_slots == [9]
