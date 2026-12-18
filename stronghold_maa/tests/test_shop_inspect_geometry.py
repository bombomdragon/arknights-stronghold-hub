"""商店详情查名与名字缓存均须保留本帧实测卡框，离线假控制器不连接设备。"""
from unittest.mock import Mock

import pytest

from test_live_guards import CFG, game, screen
from agent.geometry import PixelPoint, PixelRect
from agent.onnx_brain import ACT_END_TURTLE
from agent.vision import DetailPanelReading, ShopSlotReading


def _state(rect, *, tap=None, visual_only=False):
    normalized = rect.to_norm_rect(1280, 720)
    cards = {} if visual_only else {
        5: ShopSlotReading(5, "折", "operator", tap_point=tap, price=2, confidence=0.65,
                           uncertain=True, norm_rect=normalized)
    }
    return screen(theme="closure", shop_cards=cards, uncertain_shop_slots=[5],
                  shop_slot_visuals={5: {"slot": 5, "norm_rect": normalized, "uncertain": True}})


@pytest.fixture
def inspect_turn(game):
    ctrl, brain, fake = game
    ctrl._write_manual_control({**ctrl.read_manual_control(), "click_inspect_uncertain": True})
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.inspect_point_via_detail = Mock(return_value=DetailPanelReading("折桠", "operator", 0.98))

    def run(state):
        ctrl.vision.read_state = lambda *args, **kwargs: state
        ctrl.execute_rest_turn(None, fake, {**CFG, "auto_ready": False, "max_actions_per_round": 1})
        assert not fake.clicks and not fake.swipes
        return state.shop_cards.get(5)

    return run


@pytest.mark.parametrize("ok", [True, False])
def test_detail_preserves_current_box_and_recomputes_cached_tap(game, inspect_turn, ok):
    ctrl, _, fake = game
    if not ok:
        ctrl.inspect_point_via_detail.return_value = DetailPanelReading(None, None)
    first = PixelRect(937, 522, 154, 192)
    state = _state(first, tap=(989, 636))
    card = inspect_turn(state)
    assert ctrl.inspect_point_via_detail.call_args.args[3] == PixelPoint(989, 636)
    assert card.inspect_status == ("confirmed" if ok else "failed")
    assert card.norm_rect == state.shop_slot_visuals[5]["norm_rect"] == first.to_norm_rect(1280, 720)
    assert ctrl.vision._purchase_card_rect(fake.image, card, 1.0) == first

    # 同一回合换了卡框，旧点击点已经在框外。此时只复用查名结果。
    moved = PixelRect(1000, 542, 132, 155)
    next_state = _state(moved, visual_only=ok)
    next_card = inspect_turn(next_state)
    ctrl.inspect_point_via_detail.assert_called_once()
    assert next_card.inspect_status == card.inspect_status
    assert next_card.name == card.name
    assert next_card.tap_point == (1066, 641)
    assert next_card.norm_rect == next_state.shop_slot_visuals[5]["norm_rect"] == moved.to_norm_rect(1280, 720)
    assert ctrl.vision._purchase_card_rect(fake.image, next_card, 1.0) == moved


@pytest.mark.parametrize("visual_only", [True, False])
def test_missing_name_or_outside_tap_uses_measured_box(game, inspect_turn, visual_only):
    ctrl, _, _ = game
    rect = PixelRect(937, 522, 154, 192)
    state = _state(rect, tap=(750, 635), visual_only=visual_only)
    card = inspect_turn(state)
    assert ctrl.inspect_point_via_detail.call_args.args[3] == PixelPoint(1014, 645)
    assert card.tap_point == (1014, 645)
    assert card.norm_rect == rect.to_norm_rect(1280, 720)


def test_inspection_uses_visual_when_card_rect_invalid_then_theme_fallback(game):
    ctrl, _, fake = game
    rect = PixelRect(937, 522, 154, 192)
    state = _state(rect)
    state.shop_cards[5].norm_rect = [0.7, float("nan"), 0.1, 0.2]
    point, normalized = ctrl._shop_inspect_target(state, fake.image, 5, 1.0)
    assert point == PixelPoint(1014, 645)
    assert normalized == rect.to_norm_rect(1280, 720)
    state.shop_slot_visuals.clear()
    point, normalized = ctrl._shop_inspect_target(state, fake.image, 5, 0.9)
    assert point == ctrl.geo.shop_card_tap(5, 1280, 720, 0.9, theme="closure")
    assert normalized == ctrl.geo.shop_card_norm_rect(5, 1280, 720, 0.9, theme="closure")
