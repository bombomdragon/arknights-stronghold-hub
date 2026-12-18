"""R1 实盘日志回归。只使用合成画面、离线识别框和假控制器。"""
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from test_controller_sync import _CallbackController
from agent.main import StrongholdAgentController
from agent.onnx_brain import ACT_BUY_START, ACT_END_TURTLE, ACT_REFRESH
from agent.vision import LiveScreenState, OcrBox, ShopSlotReading, extract_ocr_boxes_from_maa_result


@pytest.fixture
def scene(tmp_path):
    core = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    brain = core._get_brain("rule", "rule:auto")
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    # 四张卡有独立的浅色底板，实际间距 162 px，名义间距 147 px。
    for x in (451, 613, 775, 937):
        image[522:696, x:x + 154] = 190
    return core, brain, image


def test_real_shop_boxes_do_not_collide_or_promote_footer_noise(scene):
    core, _, image = scene
    vis = core.vision
    boxes = [
        OcrBox("升级", 363, 644, 46, 27),
        OcrBox("虹彩活血饮料", 484, 665, 102, 21, 0.99978),
        OcrBox("W", 609, 696, 17, 18, 0.176584),
        OcrBox("夏栎", 648, 664, 37, 22, 0.994867),
        OcrBox("镜匠", 808, 664, 39, 23),
        OcrBox("慕斯", 970, 664, 39, 22),
    ]

    def ocr(_, rect):
        if rect == core.geo.roi_top_banner(1280, 720):
            return [OcrBox("回合1休息一下", 490, 35, 170, 30)]
        if rect == core.geo.roi_shop_strip(1280, 720):
            return boxes
        return []

    vis._custom_ocr_fn = ocr
    vis.is_shop_expanded = lambda *a, **kw: True
    state = vis.read_state(None, image, read_shop=True, theme="closure")
    assert [(i, c.name) for i, c in state.shop_cards.items()] == [
        (2, "虹彩活血饮料"), (3, "夏栎"), (4, "镜匠"), (5, "慕斯"),
    ]
    assert state.shop_cards[2].kind == "equipment"
    assert state.shop_cards[3].norm_rect[0] == pytest.approx(613 / 1280, abs=0.0001)
    assert extract_ocr_boxes_from_maa_result({"all": [{"text": "W", "score": 0}]})[0].score == 0
    image[:, 613:767] = 0
    assert set(vis._visible_shop_rects(image, 1.0, "closure")) == {2, 4, 5}
    assert not vis._visible_shop_rects(image, 1.0, "terminal")


def test_desert_shop_missing_bright_span_and_circled_upgrade_cost(scene):
    core, _, image = scene
    vis = core.vision
    image[:, 613:767] = 0  # 深色立绘使卡面分割缺一格，卡名依然清晰
    boxes = [
        OcrBox("升级", 363, 644, 46, 27),
        OcrBox("维式重锤", 482, 665, 73, 21),
        OcrBox("摆渡人", 644, 665, 56, 21),
        OcrBox("地灵", 809, 665, 37, 21),
        OcrBox("幽灵鲨", 969, 665, 54, 21),
    ]

    def ocr(_, rect):
        if rect == core.geo.roi_top_banner(1280, 720):
            return [OcrBox("回合1休息一下", 490, 35, 170, 30)]
        if rect == core.geo.roi_shop_strip(1280, 720):
            return boxes
        if rect.x <= 386 < rect.x + rect.w and rect.y <= 531 < rect.y + rect.h:
            return [OcrBox("⑤", 375, 520, 22, 22)]
        return []

    vis._custom_ocr_fn = ocr
    vis.is_shop_expanded = lambda *a, **kw: True
    state = vis.read_state(object(), image, read_shop=True, theme="closure")
    assert {i: c.name for i, c in state.shop_cards.items()} == {
        2: "维式重锤", 3: "摆渡人", 4: "地灵", 5: "幽灵鲨",
    }
    assert state.shop_cards[3].norm_rect[0] == pytest.approx(613 / 1280, abs=0.002)
    assert state.upgrade_cost == 5
    boxes.pop(2)
    sold = vis.read_state(object(), image, read_shop=True, theme="closure")
    assert set(sold.shop_cards) == {2, 4, 5}


@pytest.mark.parametrize("round_no", [1, 11, 14])
def test_banner_keeps_wave_counter_separate(scene, round_no):
    core, _, image = scene
    top = core.geo.roi_top_banner(1280, 720)
    core.vision._custom_ocr_fn = lambda _, rect: [
        OcrBox("回合", 445, 22, 32, 20), OcrBox(str(round_no), 484, 22, 32, 21),
        OcrBox("4Rr3/5", 646, 19, 38, 19),
    ] if rect == top else []
    assert core.vision.read_state(object(), image, read_shop=False).round_num == round_no


def test_five_dim_cards_level_two_and_false_price(scene):
    core, brain, image = scene
    vis = core.vision
    for x in (289, 451, 613, 775, 937):
        image[522:696, x:x + 154] = 85
    names = ["坚守盾牌", "镜匠", "陨星", "复奏", "幽灵鲨"]

    def ocr(_, rect):
        if rect == core.geo.roi_top_banner(1280, 720):
            return [OcrBox("回合3休息一下", 490, 35, 170, 30)]
        if rect == core.geo.roi_shop_strip(1280, 720):
            return [OcrBox("升级", 201, 644, 46, 27), OcrBox("7", 350, 600, 10, 15, 0.459),
                    OcrBox("8", 213, 520, 22, 22)] + [
                OcrBox(n, 330 + 162 * i, 665, 52, 21) for i, n in enumerate(names)]
        if rect.x <= 224 < rect.x + rect.w and rect.y <= 599 < rect.y + rect.h:
            return [OcrBox("IL", 215, 590, 18, 19)]
        return []

    vis._custom_ocr_fn = ocr
    vis.is_shop_expanded = lambda *a, **kw: True
    st = vis.read_state(object(), image, read_shop=True, theme="closure")
    assert (st.level, st.upgrade_cost) == (2, 8)
    assert {i: c.name for i, c in st.shop_cards.items()} == dict(enumerate(names, 1))
    assert st.shop_cards[1].price is None
    brain.sync_live_state(st)
    core._last_live_state = st
    item = core.build_ai_memory_snapshot()["shop"][1]
    assert item["cost"] == item["synced_price"] == 1


def test_empty_bench_seams_and_textured_units(scene):
    core, _, image = scene
    r = core.geo.roi_hand_area(1280, 720)
    for slot in (2, 4, 5, 7, 8):
        x = r.x + round(slot * r.w / 10) + 14
        image[r.y:r.y + r.h, x:x + 15] = 210  # 高对比灰色地砖接缝
    assert core.vision.detect_occupied_bench_slots(image) == []
    for slot in (0, 9):
        x = r.x + round(slot * r.w / 10) + 10
        image[r.y + 6:r.y + r.h - 6, x:x + 60:4] = 215
    assert core.vision.detect_occupied_bench_slots(image) == [9, 0]


def frame():
    return LiveScreenState(
        width=1280, height=720, is_rest_phase=True, is_ready=False, shop_expanded=True,
        round_num=1, money=4, level=1, hp=25, upgrade_cost=5, remaining_deploy=8,
        shop_cards={i: ShopSlotReading(i, n, "equipment" if i == 2 else "operator")
                    for i, n in enumerate(("虹彩活血饮料", "夏栎", "镜匠", "慕斯"), 2)},
    )


def test_boss_bench_overlay_follows_camera_when_readings_are_cached(scene):
    core, _, image = scene
    core._last_live_state = frame()
    core._last_bench_readings = core.vision.scan_bench_slots(image)
    old = core._last_bench_readings[8].norm_rect
    hand = core.geo.roi_hand_area(1280, 720)
    image[:] = 165
    for i in range(10):
        x = hand.x + round((i + 0.5) * hand.w / 10)
        image[hand.y:hand.y + hand.h, x-2:x+2] = 55
    core.geo.update_viewport_from_image(image)
    slot = core.build_ai_memory_snapshot()["bench_slots"][8]
    assert slot["norm_rect"] != old
    assert slot["norm_rect"] == core.geo.bench_slot_norm_rect(8, 1280, 720)
    x, _, width, _ = slot["norm_rect"]
    assert abs(slot["norm_x"] - x - width / 2) < 0.001


def resume_scene(scene):
    core, brain, image = scene
    brain.set_map("m02")
    core.match_map_id = "m02"
    core.match_strategy_id = "band_amiya"
    brain.set_strategy("band_amiya")
    brain.env.round_num = 3
    rows = [dict(col=x, row=y, name=name, facing="right") for x, y, name in (
        (2, 0, "慕斯"), (1, 2, "慕斯"), (3, 3, "角峰"), (1, 1, "陨星"))]
    brain.apply_memory_override({"board": rows})
    brain.clear_memory_override()
    for r in rows:
        cell = (r["col"], r["row"])
        core.board_unit_records[cell] = r["name"]
        core.occupied_board_cells.add(cell)
        core._set_board_unit_meta(cell, r["name"], source="post_turn_verify", elite=False,
                                  inspect_status="confirmed", uncertain=False, facing="right")
    assert core._save_ai_memory_snapshot(phase="等待休整期", min_interval=0)
    st = frame()
    st.round_num, st.level, st.money, st.hp, st.remaining_deploy = 4, 2, 7, 14, 4
    return st


def new_controller(scene, st, mid="m02"):
    core = StrongholdAgentController(preview_path=scene[0]._preview_path)
    brain = core._get_brain("rule", "rule:auto")
    brain.set_strategy("band_amiya")
    core.vision.recognize_board_map = Mock(return_value=(mid, 10, 5))
    core.vision.read_state = Mock(return_value=st)
    core.vision.detect_occupied_bench_slots = Mock(return_value=[])
    core.vision.detect_occupied_equip_slots = Mock(return_value=[])
    return core, brain


@pytest.mark.parametrize("problem", ["new_game", "round_gap", "map", "cap", "stale", "locked", "bench", "strategy"])
def test_resume_rejects_nonmatching_snapshots(scene, problem):
    st = resume_scene(scene)
    if problem == "stale":
        path = scene[0]._state_path
        data = json.loads(path.read_text(encoding="utf-8"))
        data["ts"] = time.time() - 4000
        path.write_text(json.dumps(data), encoding="utf-8")
    core, brain = new_controller(scene, st, "m01" if problem == "map" else "m02")
    if problem == "new_game":
        st.round_num = 1
    elif problem == "round_gap":
        st.round_num = 5
    elif problem == "cap":
        st.remaining_deploy = 5
    elif problem == "locked":
        core._override_locked_fields.add("board")
    elif problem == "bench":
        core.vision.detect_occupied_bench_slots.return_value = [9]
    elif problem == "strategy":
        brain.set_strategy("band_bonus")
    assert not core._restore_board_candidate(brain, st, scene[2], 1.0)
    assert not core.board_unit_records and not brain.env.board


@pytest.mark.parametrize("wrong", [False, True])
def test_resume_selfcheck_then_auto_revalidates_before_buying(scene, wrong):
    st = resume_scene(scene)
    core, brain = new_controller(scene, st)
    ts = core._resume_board["ts"]
    core.run_screen_self_check(None, scene[2], strategy_id="band_amiya")
    assert len(core.board_unit_records) == 4 and not brain._override_locked_fields
    assert (brain.env.level, brain.env.money, brain.env.hp) == (2, 7, 14)
    core, brain = new_controller(scene, st)
    assert core._resume_board["ts"] == ts
    core.check_rest_phase(None, scene[2])
    fake = _CallbackController(scene[2])
    core.inspect_point_via_detail = Mock(side_effect=[
        SimpleNamespace(name=n, kind="operator", elite=0, equips=[], confidence=1.0)
        for n in (["角峰"] if wrong else ["陨星", "慕斯", "慕斯", "角峰"])])
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    end = frame()
    end.is_rest_phase = False
    core.vision.read_state = Mock(side_effect=[st, end])
    result = core.execute_rest_turn(None, fake, {
        "brain": "rule", "model_path": "rule:auto", "strategy_id": "band_amiya",
    })
    assert not fake.clicks and not fake.swipes and not brain.predict_action.called
    if wrong:
        assert core.read_manual_control()["paused"] and "续局回核失败" in result["reason"]
        assert core.inspect_point_via_detail.call_count == 1
    else:
        assert core.inspect_point_via_detail.call_count == 4
        assert not core._pending_board_verify and not core._resume_board
        assert len(brain.env.board) == 4 and not brain._override_locked_fields


def test_self_check_syncs_prices_and_respects_locks(scene):
    core, brain, image = scene
    core.vision.read_state = Mock(side_effect=lambda *a, **kw: frame())
    core.run_screen_self_check(None, image, strategy_id="band_amiya")
    snap = json.loads(core._state_path.read_text(encoding="utf-8"))
    assert snap["match"]["strategy_id"] == snap["shadow"]["strategy_id"] == "band_amiya"
    assert [(c["bought"], c["cost"]) for c in snap["shop"][2:]] == [
        (False, 1), (False, 2), (False, 2), (False, 2),
    ]
    assert snap["shop"][2]["ocr_price"] is None
    core.apply_memory_override({"money": 17, "strategy_id": "band_bonus", "shop": [
        {"slot": 4, "name": "截云", "cost": 3, "kind": "operator", "bought": False},
    ]})
    core.run_screen_self_check(None, image, strategy_id="band_amiya")
    assert brain.env.strategy_id == "band_bonus"
    assert brain.env.money == 17
    assert brain.env.shop[4].name == "截云"


@pytest.mark.parametrize("second", [ACT_BUY_START + 4, ACT_BUY_START + 5, ACT_REFRESH])
def test_preview_isolated_from_real_board_and_wallet(scene, second):
    core, brain, image = scene
    core.vision.read_state = Mock(return_value=frame())
    fake = _CallbackController(image)
    calls = iter([ACT_BUY_START + 4, second, ACT_END_TURTLE])
    brain.predict_action = lambda: (next(calls), 1.0)
    result = core.execute_rest_turn(None, fake, {
        "brain": "rule", "model_path": "rule:auto", "strategy_id": "band_amiya",
        "dry_run": True, "auto_ready": True,
    })
    preview = result["preview"]
    assert preview["purchased_slots"] == ([4, 5] if second == ACT_BUY_START + 5 else [4])
    assert preview["money"] == (0 if second == ACT_BUY_START + 5 else 2)
    assert core.vision.read_state.call_count == 1
    assert not fake.clicks and not fake.swipes and not core.live_bench_slots
    assert not core.board_unit_records and not core.occupied_board_cells
    assert brain.env.money == 4 and not brain.env.shop[4].bought
    snap = json.loads(core._state_path.read_text(encoding="utf-8"))
    assert snap["preview"] == preview
    assert snap["board"]["live_count"] == 0
    assert snap["ocr"]["remaining_deploy_raw"] == snap["ocr"]["remaining_deploy_eff"] == 8
    assert snap["shadow"]["money"] == snap["ocr"]["money"] == 4
    assert not any(c["live_occupied"] for c in snap["board"]["cells"])
    assert preview["planned"] and any(c["planned_unit"] for c in snap["board"]["cells"])
