"""离线核对实机 OCR 的调用范围、切换阶段保护及悬赏后的商店重试。"""
from unittest.mock import Mock

import numpy as np
import pytest

from test_live_guards import CFG, game, screen
from agent.onnx_brain import ACT_REFRESH
from agent.vision import OcrBox, StrongholdVision


def _vision(game, *, banner="回合3 休整", ready="准备就绪"):
    ctrl, _, fake = game
    vision = StrongholdVision(ctrl.geo, ctrl.vision.data_dir)
    geo = vision.geo
    top = geo.roi_top_banner(1280, 720)
    button = geo.roi_ready_button(1280, 720)
    controls = geo.roi_right_controls(1280, 720)
    collapse = geo.roi_collapse_label(1280, 720)
    def ocr(frame, roi):
        txt = {top: banner, button: ready, controls: "剩余可放置角色：5 刷新", collapse: "收起"}.get(roi)
        return [OcrBox(txt, roi.x, roi.y, roi.w, roi.h)] if txt else []
    vision._custom_ocr_fn = Mock(side_effect=ocr)
    return vision, np.full_like(fake.image, 77), top, button, controls, collapse


@pytest.mark.parametrize("panel", [False, True])
def test_controls_only_limits_ocr_to_requested_regions(game, panel):
    v, frame, top, button, controls, collapse = _vision(game)
    v.read_hp = v.read_covenant_bar = v.read_money = Mock(side_effect=AssertionError("多余的 OCR"))
    st = v.read_state(object(), frame, read_shop=panel, controls_only=True)
    expected = [top, button] + ([controls, collapse, v.geo.roi_shop_strip(1280, 720)] if panel else [])
    assert [c.args[1] for c in v._custom_ocr_fn.call_args_list] == expected
    assert v.ocr_calls == len(expected) and v.ocr_seconds >= 0
    assert st.round_num == 3 and st.is_rest_phase and not st.is_ready and not st.is_battle
    assert st.remaining_deploy == (5 if panel else None)
    assert st.shop_expanded == panel and not st.shop_cards


def test_controls_only_keeps_titleless_promo_guard(game):
    v, frame, *_ = _vision(game, banner="回合10 休息")
    normal_ocr = v._custom_ocr_fn.side_effect
    def promo(image, roi):
        if roi == v.geo.roi_shop_strip(1280, 720):
            return [
                OcrBox("升级", 39, 643, 46, 27), OcrBox("IV", 37, 584, 51, 36),
                OcrBox("no mre", 178, 629, 42, 6), OcrBox("no Iro", 338, 628, 47, 8),
                OcrBox("no Iro", 502, 629, 39, 6), OcrBox("阿米娅", 645, 666, 54, 21),
                OcrBox("贝洛内", 808, 665, 53, 21), OcrBox("Mon3tr", 969, 665, 63, 21),
            ]
        return normal_ocr(image, roi)
    v._custom_ocr_fn.side_effect = promo
    st = v.read_state(object(), frame, controls_only=True)
    assert st.in_promo_pick and st.is_rest_phase and not st.shop_cards
    assert st.remaining_deploy == 5 and st.money is None


@pytest.mark.parametrize("level", ["III", "IV", "V"])
def test_dark_price_tags_in_normal_shop_are_not_free_picks(game, level):
    v, frame, *_ = _vision(game, banner="回合7 休息")
    normal_ocr = v._custom_ocr_fn.side_effect
    def dim_shop(image, roi):
        if roi == v.geo.roi_shop_strip(1280, 720):
            return [
                OcrBox("升级", 200, 643, 46, 27), OcrBox(level, 202, 584, 51, 36),
                OcrBox("no mre", 338, 628, 47, 8), OcrBox("no Iro", 502, 629, 39, 6),
                OcrBox("蛇屠箱", 808, 665, 53, 21), OcrBox("复奏", 969, 665, 63, 21),
            ]
        return normal_ocr(image, roi)
    v._custom_ocr_fn.side_effect = dim_shop
    v.read_money = Mock(return_value=1)
    for quick in [False, True]:
        st = v.read_state(object(), frame, controls_only=quick)
        assert not st.in_promo_pick and st.level in (3, 4, 5)
        if not quick:
            assert {c.name for c in st.shop_cards.values()} == {"蛇屠箱", "复奏"}


@pytest.mark.parametrize("label", ["冻结", "解冻"])
def test_refresh_and_freeze_touch_follow_hud_text_boxes(game, label):
    from agent.actions import NativeMaaActions
    _, _, device = game
    v, frame, _, _, controls, _ = _vision(game)
    normal_ocr = v._custom_ocr_fn.side_effect
    def ocr(image, roi):
        if roi == controls:
            return [OcrBox("刷新", 1182, 440, 47, 26), OcrBox(label, 1041, 444, 46, 26)]
        return normal_ocr(image, roi)
    v._custom_ocr_fn.side_effect = ocr
    st = v.read_state(object(), frame)
    assert st.frozen == (label == "解冻")
    actor = NativeMaaActions(device, v.geo, 1280, 720, prefer_hotkeys=False)
    actor.refresh_shop(shop_expanded=True, button_center=st.refresh_button_center)
    actor.toggle_freeze(shop_expanded=True, button_center=st.freeze_button_center)
    actor.refresh_shop(shop_expanded=True)
    actor.toggle_freeze(shop_expanded=True)
    assert device.clicks == [(1206, 453), (1064, 457), (1216, 458), (1066, 458)]


@pytest.mark.parametrize("text,collapsed", [("展开", True), ("收起", False), ("", False), ("展开收起", False)])
def test_transition_is_not_a_collapsed_shop(game, text, collapsed):
    v, frame, *_ = _vision(game)
    v._custom_ocr_fn.side_effect = lambda _, r: [OcrBox(text, r.x, r.y, r.w, r.h)]
    assert v.is_shop_collapsed(object(), frame) is collapsed


def test_empty_cell_animation_needs_panel_evidence(game):
    v, frame, *_ = _vision(game)
    frame[200:280, 400:460] = 199
    v._detect_detail_diff_roi = Mock(return_value=v.geo.roi_detail_title(1280, 720))
    v._custom_ocr_fn.side_effect = lambda *_: []
    assert v.read_detail_panel(object(), frame, expected_kind="operator").panel_opened is False
    v._custom_ocr_fn.side_effect = lambda *_: [OcrBox("法术抗性", 35, 150, 56, 14)]
    assert v.read_detail_panel(object(), frame, expected_kind="operator").panel_opened is True


@pytest.mark.parametrize("banner,ready,expected", [
    ("回合3 战斗", "准备就绪", "battle"),
    ("回合3 作战", "取消准备", "battle"),
    ("回合3 结算", "准备就绪", "end"),
    ("回合3 休整", "已准备", "ready"),
    ("回合3 休息 晋升", "准备就绪", "promo"),
    ("回合3 休息 选择一名", "准备就绪", "promo"),
])
def test_guard_obeys_transition_before_returning(game, banner, ready, expected):
    v, frame, *_ = _vision(game, banner=banner, ready=ready)
    for quick in [False, True]:
        st = v.read_state(object(), frame, read_shop=False, controls_only=quick)
        assert st.is_rest_phase == (expected in ("ready", "promo"))
        assert st.is_battle == (expected == "battle")
        assert st.is_ready == (expected == "ready")
        assert st.in_promo_pick == (expected == "promo")


def test_ocr_scope_does_not_reuse_across_captures_contexts_or_errors(game):
    v, frame, _, _, _, collapse = _vision(game)
    ctx = object()
    with pytest.raises(RuntimeError):
        with v.same_frame_ocr(ctx, frame):
            assert v.is_shop_expanded(ctx, frame)
            assert not v.is_sell_overlay_visible(ctx, frame)
            assert v.ocr_calls == 2  # 收起标签和方向提示各一次
            v._run_ocr(ctx, frame.copy(), collapse)
            v._run_ocr(object(), frame, collapse)
            assert v.ocr_calls == 4
            raise RuntimeError("本帧中止")
    v._custom_ocr_fn = lambda image, rect: [OcrBox("拖拽至此售出", 1, 1, 1, 1)]
    assert v.is_sell_overlay_visible(ctx, frame)
    assert v.ocr_calls == 5


@pytest.mark.parametrize("sold", [True, False])
def test_confirmed_sold_slot_skips_both_name_reads_and_detail_click(game, sold):
    from agent.geometry import PixelRect

    v, frame, *_ = _vision(game)
    tile = frame[550:694, 940:1056]
    tile[:] = (20, 9, 9)
    tile[16:39, 10:106] = (52, 29, 24)
    if sold:
        tile[42:66, 33:83] = (137, 78, 43)
    v._visible_shop_rects = Mock(return_value={5: PixelRect(940, 550, 116, 144)})
    v.read_hp = Mock(return_value=20)
    v.read_covenant_bar = Mock(return_value={})
    st = v.read_state(object(), frame, theme="closure")
    name_reads = [roi for _, roi in (c.args for c in v._custom_ocr_fn.call_args_list)
                  if 940 <= roi.x < 1056 and roi.y > 640]
    assert len(name_reads) == (0 if sold else 2)
    assert (5 in st.uncertain_shop_slots) is (not sold)
    assert (5 in st.shop_slot_visuals) is (not sold)


@pytest.mark.parametrize("second", ["unknown", "battle", "round", "paused", "recovered", "sold"])
def test_shop_obscured_after_reward_never_blind_refreshes(game, second):
    ctrl, brain, fake = game
    def unreadable():
        return screen(round_num=3, money=6, level=None, shop_cards={}, remaining_deploy=8, raw_ready="准备就绪")
    def read(*a, **kw):
        if ctrl.vision.read_state.call_count == 1:
            return unreadable()
        if ctrl.vision.read_state.call_count > 2 or second == "battle":
            return screen(is_battle=True, is_rest_phase=False)
        if second == "round":
            return screen(round_num=4)
        if second == "paused":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        if second in ("recovered", "sold"):
            st = screen(round_num=3, money=6, level=1, remaining_deploy=8, raw_ready="准备就绪")
            if second == "sold":
                st.shop_cards = {}
            return st
        return unreadable()
    ctrl.vision.read_state = Mock(side_effect=read)
    brain.predict_action = Mock(return_value=(ACT_REFRESH, 1.0))
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(object(), fake, CFG)
    if second in ("recovered", "sold"):
        assert fake.clicks == [(1216, 458)]
        brain.apply_shadow_action.assert_called_once_with(ACT_REFRESH)
    else:
        assert not fake.clicks and not fake.swipes
        brain.predict_action.assert_not_called()
        brain.apply_shadow_action.assert_not_called()
        assert ctrl.vision.read_state.call_count == 2
        if second == "unknown":
            assert "未刷新" in result["reason"] and not ctrl.read_manual_control()["paused"]
