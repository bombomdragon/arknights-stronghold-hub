"""自动托管的异常回放，所有手势发往内存中的假控制器。"""
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from agent.actions import NativeMaaActions
from agent.main import _BoardDeployment, _CardChangedBeforeTouch, _ShopPurchase
from agent.onnx_brain import ACT_BUY_START, ACT_END_TURTLE, ACT_REFRESH
from test_live_guards import CFG, ShopSlotReading, _r3_purchase, game, screen


AUTO = {**CFG, "auto_recover": True}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)


def test_pipeline_only_enables_recovery_for_full_automation():
    path = Path(__file__).resolve().parents[1] / "resource/base/pipeline/stronghold.json"
    pipeline = json.loads(path.read_text(encoding="utf-8"))
    assert pipeline["Stronghold_ExecuteRestTurn"]["custom_action_param"]["auto_recover"]
    assert not pipeline["Stronghold_ExecuteSingleTurn"]["custom_action_param"].get("auto_recover")


def test_unknown_map_can_only_use_shared_cells(game):
    ctrl, brain, device = game
    ctrl._unattended = True
    ctrl.vision.recognize_board_map.return_value = None, 44, 0
    session = _BoardDeployment(ctrl, object(), device, Mock(), brain, screen(), 1, set(), lambda s: True)
    assert session.shared_only and ctrl.match_map_id is None
    assert {(c, r) for c, r, _ in session.shared_candidates("拜松", set())} == {(1, 3), (0, 3)}
    assert {(c, r) for c, r, _ in session.shared_candidates("卡达", {(1, 3)})} == {(0, 3), (4, 1)}
    assert not session._allowed(9, "卡达", (1, 2), False)
    assert not session._allowed(9, "拜松", (4, 1), False)
    assert session._allowed(9, "卡达", (4, 1), False)
    assert not session.shared_candidates("未知", set())
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("recovers", [True, False])
def test_unknown_round_rereads_shop_before_any_gesture(game, recovers):
    ctrl, brain, device = game
    missing = screen(round_num=None, raw_ready="准备就绪", remaining_deploy=8, money=4)
    recovered = screen(round_num=1, raw_ready="准备就绪", remaining_deploy=8, money=4, level=1)
    battle = screen(is_battle=True, is_rest_phase=False)
    ctrl.vision.read_state = Mock(side_effect=[missing, missing, recovered, battle] if recovers else [missing] * 4)
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    result = ctrl.execute_rest_turn(object(), device, AUTO)
    assert not device.clicks and not device.swipes
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()
    assert ctrl.read_manual_control()["paused"] is (not recovers)
    assert all(call.kwargs["read_shop"] for call in ctrl.vision.read_state.call_args_list[:3])
    if recovers:
        brain.predict_action.assert_called_once()
        assert ctrl._last_observed_ocr_round == 1
    else:
        brain.predict_action.assert_not_called()
        assert "人工接管" in result["reason"]


def test_win32_unpaid_changed_card_does_not_ready_or_acknowledge_dialog(game):
    ctrl, brain, device = game
    p, _, selected, _ = _r3_purchase(game, name="摆渡人", slot=4)
    p.state.round_num = ctrl._last_turn_round = 2
    p.card.tap_point = (834, 636)
    selected[540:700, 774:894] = (180, 200, 0)
    device.on_click = lambda sim, xy: setattr(sim, "image", selected)
    ctrl.vision.has_detail_panel = Mock(return_value=False)
    ctrl.vision.purchase_confirm_point = Mock(return_value=None)
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 4, 1.0))
    brain.apply_shadow_action = Mock()
    result = ctrl.execute_rest_turn(p.context, device, AUTO)
    assert "阻止自动就绪" in result["reason"] and ctrl.read_manual_control()["paused"]
    assert device.clicks == [(834, 636)] and not device.swipes
    assert ctrl.vision.read_money.call_count == 3
    for call in ctrl.vision.read_state.call_args_list[-2:]:
        assert call.kwargs["read_shop"] and not call.kwargs.get("controls_only")
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()
    brain.apply_shadow_action.assert_not_called()
    assert not ctrl.live_bench_slots and not ctrl.board_unit_records
    ctrl.execute_rest_turn(p.context, device, AUTO)
    brain.predict_action.assert_called_once()
    assert device.clicks == [(834, 636)]


@pytest.mark.parametrize("collapsed", [True, False])
def test_shop_banner_waits_for_explicit_expand_or_automatic_slide(game, collapsed):
    ctrl, brain, device = game
    waiting = screen(round_num=3, shop_expanded=False, level=None, shop_cards={}, raw_ready="准备就绪")
    opened = screen(round_num=3, remaining_deploy=8, raw_ready="准备就绪")
    battle = screen(is_rest_phase=False, is_battle=True)
    ctrl.vision.read_state = Mock(side_effect=[waiting] * 6 + [opened, battle])
    ctrl.vision.is_shop_collapsed = Mock(side_effect=[False] * 4 + [collapsed])
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.execute_rest_turn(object(), device, AUTO)
    brain.predict_action.assert_called_once()
    expand = ctrl.geo.open_or_close_shop_btn(1280, 720)
    assert device.clicks == ([(expand.x, expand.y)] if collapsed else [])
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("outcome", ["clears", "battle", "manual", "changed", "persistent"])
def test_transient_bounty_toast_only_retries_screenshots(game, outcome):
    from agent.main import _AutoInputStopped
    ctrl, _, device = game
    p, frame, *_ = _r3_purchase(game)
    ctrl.vision.purchase_phase_active.side_effect = [False, False, False, outcome == "clears"]
    def check(*args, **kwargs):
        if outcome == "manual":
            ctrl._write_manual_control({**ctrl.read_manual_control(), "paused": True})
        return screen(round_num=4 if outcome == "changed" else 3, is_battle=outcome == "battle",
                      raw_ready="无法使用调度中心")
    ctrl.vision.read_state.side_effect = check
    if outcome == "clears":
        p._check_phase(frame)
    else:
        with pytest.raises(_AutoInputStopped):
            p._check_phase(frame)
    assert ctrl.vision.purchase_phase_active.call_count == (4 if outcome in ("clears", "persistent") else 1)
    assert not device.clicks and not device.swipes


@pytest.mark.parametrize("scenario", [
    "unknown_round", "empty", "unreadable", "bench", "deployed", "broke", "dim_price", "free_card",
])
def test_recovery_ready_checks_current_hud_and_remaining_options(game, scenario):
    ctrl, _, device = game
    st = screen(round_num=None if scenario == "unknown_round" else 2,
                remaining_deploy={"unreadable": None, "deployed": 7}.get(scenario, 8),
                money=0 if scenario in ("bench", "broke", "dim_price", "free_card") else 5, raw_ready="准备就绪")
    if scenario == "bench":
        ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    if scenario in ("dim_price", "free_card"):
        st.shop_cards[0].price = 0 if scenario == "free_card" else None
    ctrl.vision.read_state = Mock(return_value=st)
    ctrl._run_rest_turn = Mock(side_effect=RuntimeError("操作中断"))
    ctrl.execute_rest_turn(object(), device, AUTO)
    safe = scenario in ("deployed", "broke", "dim_price")
    assert ctrl.read_manual_control()["paused"] is not safe
    assert device.clicks == ([(1200, 103)] if safe else [])
    assert ctrl.vision.read_ready_confirm_dialog.call_count == int(safe)


@pytest.mark.parametrize("handoff", ["before", "paused", "pause_before_ready", "pending_commands", "none"])
def test_user_control_takes_priority_during_ready_confirmation(game, handoff):
    from agent.geometry import PixelPoint
    from agent.main import _AutoInputStopped

    ctrl, _, device = game
    actor = NativeMaaActions(device, ctrl.geo, 1280, 720, prefer_hotkeys=False)
    if handoff == "before":
        ctrl._write_manual_control({**ctrl.read_manual_control(), "pause_before_ready": True})

    def dialog(*_):
        if handoff != "none":
            value = [{"cmd": "skip_shop_round"}] if handoff == "pending_commands" else True
            ctrl._write_manual_control({**ctrl.read_manual_control(), handoff: value})
        return PixelPoint(967, 484)

    ctrl.vision.read_ready_confirm_dialog.side_effect = dialog
    if handoff == "none":
        ctrl._submit_ready(object(), device, actor, 2)
        assert device.clicks == [(1200, 103), (967, 484)]
    else:
        with pytest.raises(_AutoInputStopped):
            ctrl._submit_ready(object(), device, actor, 2)
        assert device.clicks == ([] if handoff == "before" else [(1200, 103)])


def test_auto_ready_rechecks_stale_hud_before_taking_over(game):
    ctrl, brain, device = game
    ctrl._last_turn_round = 1
    current = screen(round_num=1, raw_ready="准备就绪", remaining_deploy=7)
    _one_deployed(ctrl, current)
    lag = screen(round_num=1, raw_ready="准备就绪", remaining_deploy=8)
    checks = iter([lag, current])
    def read(*_, **kw):
        if kw.get("controls_only") and kw.get("read_shop"):
            return next(checks, current)
        return current
    ctrl.vision.read_state = Mock(side_effect=read)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.execute_rest_turn(object(), device, AUTO)
    assert not ctrl.read_manual_control()["paused"]
    assert device.clicks == [(1200, 103)]
    assert next(checks, None) is None


def test_unknown_map_and_bounced_unit_pause_before_empty_battle(game, monkeypatch):
    ctrl, brain, device = game
    ctrl.vision.recognize_board_map.return_value = None, 26, 1
    # 同一局 R1 已完成购买，不能触发开新局的整备记录重置。
    ctrl._last_turn_round = 1
    ctrl.live_bench_slots = [(9, "卡达")]
    ctrl.live_bench_meta[9] = {"name": "卡达", "elite": False}
    ctrl.vision.read_state = Mock(return_value=screen(round_num=1, raw_ready="准备就绪", remaining_deploy=8))
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    drag = Mock()
    monkeypatch.setattr(NativeMaaActions, "deploy_from_bench", drag)
    ctrl._repair_after_board_verify = Mock()
    ctrl.execute_rest_turn(object(), device, {**AUTO, "map_id": ""})
    assert [call.args[:3] for call in drag.call_args_list] == [(9, 1, 3), (9, 0, 3)]
    assert not ctrl.match_map_id and not ctrl.board_unit_records and ctrl.live_bench_slots == [(9, "卡达")]
    ctrl._repair_after_board_verify.assert_not_called()
    assert not device.clicks and ctrl.read_manual_control()["paused"]
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()


def _one_deployed(ctrl, st):
    ctrl.board_unit_records = {(1, 1): "陨星"}
    ctrl.occupied_board_cells = {(1, 1)}
    st.remaining_deploy = 7


@pytest.mark.parametrize("failure", ["ledger", "exception"])
def test_recover_without_double_spending_then_resume_next_round(game, failure):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    _one_deployed(ctrl, purchase.state)
    def fail(*_):
        if failure == "ledger":
            ctrl._pause_for_verification("扣款不明确")
        raise RuntimeError("测试异常")
    brain.predict_action = Mock(side_effect=fail)
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert device.clicks == [(1200, 103)] and not ctrl.read_manual_control()["paused"]
    assert not ctrl._unattended
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert brain.predict_action.call_count == 1
    purchase.state.round_num += 1
    brain.predict_action.side_effect = None
    brain.predict_action.return_value = ACT_END_TURTLE, 1.0
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert brain.predict_action.call_count == 2
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("issue", ["battle", "promo", "ready", "changed", "paused", "obscured", "no_label", "wait"])
def test_no_recovery_gesture_on_ambiguous_frame_or_operator_intent(game, issue):
    ctrl, _, device = game
    st = screen(raw_ready="准备就绪")
    ctrl._last_observed_ocr_round = st.round_num
    if issue == "battle":
        st.is_battle = True
    if issue == "promo":
        st.in_promo_pick = True
    if issue == "ready":
        st.is_ready = True
    if issue == "changed":
        st.round_num += 1
    if issue == "paused":
        ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "paused": True})
    if issue == "wait":
        ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "pause_before_ready": True})
    if issue == "obscured":
        ctrl.vision.is_sell_overlay_visible.return_value = True
    if issue == "no_label":
        st.raw_ready = ""
    ctrl.vision.read_state = Mock(return_value=st)
    ctrl._run_rest_turn = Mock(side_effect=RuntimeError("测试异常"))
    ctrl.execute_rest_turn(object(), device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl.read_manual_control()["paused"] == (issue == "paused")


def test_purchase_preflight_change_does_not_restart_same_purchase_forever(game, monkeypatch):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    preflight = Mock(side_effect=_CardChangedBeforeTouch("选卡前变化"))
    monkeypatch.setattr(_ShopPurchase, "run", preflight)
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert 1 <= preflight.call_count <= 2
    assert not ctrl.live_bench_slots and ctrl.read_manual_control()["paused"]
    assert not device.clicks


def test_promo_resume_cancels_stale_selection_once_before_rereading(game, monkeypatch):
    ctrl, brain, device = game
    dismiss = Mock()
    monkeypatch.setattr(NativeMaaActions, "dismiss_detail_safe", dismiss)
    promo = screen(in_promo_pick=True, raw_ready="准备就绪")
    battle = screen(is_rest_phase=False, is_battle=True)
    ctrl.vision.read_state = Mock(side_effect=[promo, battle])
    ctrl.vision.selected_shop_slot = Mock(return_value=3)
    ctrl.vision.purchase_phase_active = Mock(return_value=True)
    brain.predict_action = Mock()
    ctrl.execute_rest_turn(object(), device, AUTO)
    dismiss.assert_called_once()
    assert ctrl.vision.selected_shop_slot.call_count == 2
    assert ctrl.vision.purchase_phase_active.call_args.kwargs == {"round_num": 5, "promo": True}
    assert ctrl.vision.read_state.call_count == 2 and not device.clicks
    brain.predict_action.assert_not_called()
    assert not ctrl.read_manual_control()["paused"]


def test_close_stuck_detail_then_recheck_instead_of_clicking_through(game, monkeypatch):
    ctrl, _, device = game
    ctrl._run_rest_turn = Mock(side_effect=ValueError("画面读数中断"))
    ctrl.vision.read_state = Mock(return_value=screen(raw_ready="准备就绪"))
    ctrl.vision.has_detail_panel = Mock(side_effect=[True, True, False, False])
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    dismiss = Mock()
    monkeypatch.setattr(NativeMaaActions, "dismiss_detail_safe", dismiss)
    ctrl.execute_rest_turn(object(), device, AUTO)
    dismiss.assert_called_once()
    assert ctrl.vision.read_state.call_count == 4 and device.clicks == [(1200, 103)]


def test_obscured_recovery_does_not_retry_ambiguous_payment(game):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    _one_deployed(ctrl, purchase.state)
    def fault():
        ctrl.vision.is_sell_overlay_visible.return_value = True
        ctrl._pause_for_verification("无法确认是否已付款")
    brain.predict_action = Mock(side_effect=fault)
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert not device.clicks and not ctrl.read_manual_control()["paused"]
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    brain.predict_action.assert_called_once()
    assert device.clicks == [(1200, 103)]


def test_fifteen_rest_rounds_survive_injected_faults_and_reach_settlement(game):
    ctrl, brain, device = game
    ctrl.vision.has_detail_panel = Mock(return_value=False)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    failed = set()
    def predict():
        if st.round_num in (2, 6, 13):
            failed.add(st.round_num)
            raise RuntimeError("模拟模型异常")
        return ACT_END_TURTLE, 1.0
    brain.predict_action = Mock(side_effect=predict)
    ctrl._last_turn_round = 1
    for rnd in range(1, 16):
        st = screen(round_num=rnd, raw_ready="准备就绪")
        _one_deployed(ctrl, st)
        ctrl.vision.read_state = Mock(return_value=st)
        ctrl.execute_rest_turn(object(), device, AUTO)
        assert device.clicks == [(1200, 103)] * rnd
        assert not ctrl.read_manual_control()["paused"]
    assert failed == {2, 6, 13}
    ctrl._read_settlement_result = Mock(return_value="模拟完成")
    outcome = ctrl.execute_match_flow(object(), device, {"step": "settlement", "auto_next": False})
    assert outcome["reason"] == "report_kept" and ctrl._matches_finished == 1
    assert ctrl._finish_only_round is None and not ctrl._unattended


@pytest.mark.parametrize("step", ["select", "confirm"])
@pytest.mark.parametrize("banner", ["回合3战斗中", "回合4休整", "回合3特殊招募", "回合3结算"])
def test_stale_shop_card_does_not_allow_touch_after_phase_change(game, step, banner):
    """OCR 期间已切换阶段，下一帧仍有原卡和就绪按钮。"""
    from agent.geometry import PixelPoint
    from agent.main import _AutoInputStopped
    from agent.vision import OcrBox

    ctrl, _, device = game
    purchase, normal, selected, _ = _r3_purchase(game)
    watched = normal if step == "select" else selected
    changed = watched.copy()
    changed[:30] = 91
    device.on_click = lambda sim, xy: setattr(sim, "image", selected)
    del ctrl.vision.purchase_phase_active  # 真实判断回合与阶段，只替换 OCR 输入。
    ctrl.vision.purchase_confirm_point.side_effect = lambda ctx, img, card, **kw: (
        PixelPoint(668, 666) if img is selected or (step == "confirm" and img is changed) else None
    )

    def read(frame, rect):
        if frame is watched:
            device.image = changed
        text = "准备就绪"
        if rect == ctrl.geo.roi_top_banner(1280, 720):
            text = banner if frame is changed else "回合3休整"
        return [OcrBox(text, rect.x, rect.y, rect.w, rect.h)]

    ctrl.vision._custom_ocr_fn = read
    with pytest.raises(_AutoInputStopped):
        purchase._select_and_confirm()
    assert device.clicks == ([(666, 636)] if step == "confirm" else [])
    assert not device.swipes and not purchase.committed


@pytest.mark.parametrize("noisy", [13, 4, 2, 1])
def test_same_round_transaction_lock_survives_one_bad_read(game, noisy):
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    frames = iter([replace(p.state, round_num=noisy)])
    ctrl.vision.read_state.side_effect = lambda *_a, **_kw: next(frames, p.state)
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl._finish_only_round == 3
    assert ctrl._last_observed_ocr_round == 3
    brain.predict_action.assert_not_called()


@pytest.mark.parametrize("bad_frame", [
    None,
    np.zeros((0, 0, 3), np.uint8),
    np.zeros((540, 960, 3), np.uint8),
])
def test_round_change_verification_keeps_lock_on_capture_failure(game, bad_frame):
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    r4 = replace(p.state, round_num=4)

    def read_once(*_a, **_kw):
        device.image = bad_frame
        return r4

    ctrl.vision.read_state.side_effect = read_once
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl._finish_only_round == 3
    assert ctrl._last_observed_ocr_round == 3
    assert not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_not_called()


@pytest.mark.parametrize("second_changes", [
    {"round_num": 4, "is_battle": True, "is_rest_phase": False},
    {"round_num": 4, "is_battle": True},
    {"round_num": 4, "is_ready": True},
    {"round_num": 4, "is_rest_phase": False},
    {"round_num": 4, "in_promo_pick": True},
])
def test_round_change_verification_keeps_lock_on_battle_or_phase_exit(game, second_changes):
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    first = replace(p.state, round_num=4)
    second = replace(p.state, **second_changes)
    ctrl.vision.read_state.side_effect = [first, second]
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl._finish_only_round == 3
    assert ctrl._last_observed_ocr_round == 3
    assert not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_not_called()


def test_round_change_uses_confirmed_fresh_frame_and_state(game):
    ctrl, brain, device = game
    p, normal, *_ = _r3_purchase(game)
    _one_deployed(ctrl, p.state)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    fresh_img = normal.copy()
    fresh_img[100:120, 100:120] = 200
    stale_st = replace(
        p.state,
        round_num=4,
        money=9,
        shop_cards={3: ShopSlotReading(3, "截云", "operator", tap_point=(666, 636), price=2)},
    )
    fresh_st = replace(
        p.state,
        round_num=4,
        money=4,
        shop_cards={3: ShopSlotReading(3, "折桠", "operator", tap_point=(666, 636), price=2)},
    )

    def read_state(_ctx, img, **_kw):
        if img is normal:
            device.image = fresh_img
            return stale_st
        assert img is fresh_img
        return fresh_st

    ctrl.vision.read_state.side_effect = read_state
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    observed = {}

    def predict():
        observed["money"] = brain.env.money
        observed["slot3"] = brain.env.shop[3].name
        return ACT_END_TURTLE, 1.0

    brain.predict_action = Mock(side_effect=predict)
    ctrl.execute_rest_turn(p.context, device, {**AUTO, "strategy_id": ""})
    brain.predict_action.assert_called_once()
    assert observed == {"money": 4, "slot3": "折桠"}
    assert ctrl.vision.read_active_strategy_portrait.call_args.args[0] is fresh_img
    assert device.clicks == [(1200, 103)]
    assert ctrl._finish_only_round == 4
    assert ctrl._last_observed_ocr_round == 4
    assert not ctrl.read_manual_control()["paused"]


def test_next_round_resumes_normal_trading_after_noisy_read(game):
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    _one_deployed(ctrl, p.state)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    r4 = replace(p.state, round_num=4)

    # 单帧误读 R4 后复核仍为 R3，必须保持同一回合锁且不触发交易或误暂停。
    noisy_frames = iter([r4])
    ctrl.vision.read_state.side_effect = lambda *_a, **_kw: next(noisy_frames, p.state)
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl._finish_only_round == 3
    assert ctrl._last_observed_ocr_round == 3
    assert not ctrl.read_manual_control()["paused"]
    brain.predict_action.assert_not_called()

    # 下一回合稳定出现两帧 R4 后，清除旧锁并恢复正常决策与就绪。
    ctrl.vision.read_state.side_effect = lambda *_a, **_kw: r4
    ctrl.execute_rest_turn(p.context, device, AUTO)
    brain.predict_action.assert_called_once()
    assert device.clicks == [(1200, 103)]
    assert ctrl._finish_only_round == 4
    assert ctrl._last_observed_ocr_round == 4
    assert not ctrl.read_manual_control()["paused"]


@pytest.mark.parametrize("control_patch", [
    {"paused": True},
    {"pending_commands": [{"cmd": "skip_shop_round"}]},
])
@pytest.mark.parametrize("trigger_on", [1, 2])
def test_round_change_verification_respects_manual_control(game, control_patch, trigger_on):
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    _one_deployed(ctrl, p.state)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    r4 = replace(p.state, round_num=4)
    calls = 0

    def read_with_manual(*_a, **_kw):
        nonlocal calls
        calls += 1
        if calls == trigger_on:
            ctrl._write_manual_control({**ctrl.read_manual_control(), **control_patch})
        return r4

    ctrl.vision.read_state.side_effect = read_with_manual
    brain.predict_action = Mock(return_value=(ACT_BUY_START + 3, 1.0))
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert not device.clicks and not device.swipes
    assert ctrl._finish_only_round == 3
    assert ctrl._last_observed_ocr_round == 3
    brain.predict_action.assert_not_called()
    mc = ctrl.read_manual_control()
    for key, expected in control_patch.items():
        assert mc[key] == expected



@pytest.mark.parametrize("observed", [2, 13])
def test_two_matching_new_frames_keep_the_confirmed_round(game, observed):
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    ctrl._finish_only_round = ctrl._last_observed_ocr_round = 3
    ctrl.vision.read_state.side_effect = lambda *_a, **_kw: replace(p.state, round_num=observed)
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    decision_rounds = []

    def choose():
        decision_rounds.append(brain.env.round_num)
        return ACT_END_TURTLE, 1.0

    brain.predict_action = Mock(side_effect=choose)
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert decision_rounds == [observed]
    assert ctrl._last_turn_round == observed


def test_round_glitch_does_not_clear_finish_only_or_replay_payment(game):
    ctrl, brain, device = game
    purchase, *_ = _r3_purchase(game)
    purchase.state.round_num = ctrl._last_turn_round = 6
    _one_deployed(ctrl, purchase.state)
    real = purchase.state
    glitch = screen(
        round_num=15, remaining_deploy=7, raw_ready="准备就绪",
        money=3, level=1, shop_cards=real.shop_cards,
    )
    # 步骤 0 正常读 R6，步骤 1 单帧误读 R15 纠偏后出现模糊扣款与遮罩；
    # 重入首帧再次单帧误读 R15 时，仍必须锁定 R6 恢复就绪，绝不能清空恢复锁重放付费。
    reads = iter([real, replace(glitch), real, real, real, real, glitch, real, real])
    ctrl.vision.read_state = Mock(side_effect=lambda *a, **kw: next(reads, real))

    def predict():
        if brain.predict_action.call_count == 1:
            return ACT_REFRESH, 1.0
        ctrl.vision.is_sell_overlay_visible.return_value = True
        ctrl._pause_for_verification("无法确认是否已付款")

    brain.predict_action = Mock(side_effect=predict)
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert ctrl._last_observed_ocr_round == 6
    assert ctrl._finish_only_round == 6
    assert not ctrl.read_manual_control()["paused"]
    assert device.clicks == [(1216, 458)]

    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert ctrl._finish_only_round == 6 and ctrl._last_observed_ocr_round == 6
    assert brain.predict_action.call_count == 2
    assert device.clicks == [(1216, 458)]  # 两帧冲突，连就绪也要等回合稳定。
    ctrl.execute_rest_turn(purchase.context, device, AUTO)
    assert brain.predict_action.call_count == 2
    assert device.clicks == [(1216, 458), (1200, 103)]
    assert not ctrl.read_manual_control()["paused"]


def test_question_round_after_numbered_round_plays_and_locks_recovery(game):
    ctrl, brain, device = game
    ctrl._last_turn_round = 15
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    r15 = screen(round_num=15, raw_ready="准备就绪", remaining_deploy=7, money=5)
    _one_deployed(ctrl, r15)
    ctrl.vision.read_state = Mock(return_value=r15)
    brain.predict_action = Mock(return_value=(ACT_END_TURTLE, 1.0))
    ctrl.execute_rest_turn(object(), device, AUTO)
    assert ctrl._finish_only_round == 15 and device.clicks == [(1200, 103)]

    # R15 就绪后进入「?」回合：不得沿用 R15 恢复锁直接跳过整回合就绪。
    q_round = screen(round_num=None, is_question_round=True, raw_ready="准备就绪", remaining_deploy=7, money=5)
    ctrl.vision.read_state = Mock(return_value=q_round)

    def fault_in_q():
        ctrl.vision.is_sell_overlay_visible.return_value = True
        ctrl._pause_for_verification("无法确认是否已付款")

    brain.predict_action = Mock(side_effect=fault_in_q)
    ctrl.execute_rest_turn(object(), device, AUTO)
    brain.predict_action.assert_called_once()
    assert ctrl._finish_only_round == "?"
    assert device.clicks == [(1200, 103)] and not ctrl.read_manual_control()["paused"]

    # 遮罩消失后重入同一「?」回合，只能恢复就绪，绝不重放推理或付费。
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.execute_rest_turn(object(), device, AUTO)
    brain.predict_action.assert_called_once()
    assert device.clicks == [(1200, 103), (1200, 103)]
    assert not ctrl.read_manual_control()["paused"]


def test_recovery_ready_blocks_empty_board_when_shop_is_collapsed(game):
    ctrl, _, device = game
    collapsed = screen(
        round_num=2, remaining_deploy=8, money=0,
        shop_expanded=False, shop_cards={}, raw_ready="准备就绪",
    )
    ctrl.vision.read_state = Mock(return_value=collapsed)
    ctrl.vision.detect_occupied_bench_slots.return_value = [9]
    ctrl._run_rest_turn = Mock(side_effect=RuntimeError("操作中断"))
    result = ctrl.execute_rest_turn(object(), device, AUTO)
    assert ctrl.read_manual_control()["paused"]
    assert "阻止自动就绪" in result["reason"]
    assert not device.clicks and not device.swipes
    ctrl.vision.read_ready_confirm_dialog.assert_not_called()


@pytest.mark.parametrize("question_first", [True, False])
def test_number_and_question_cannot_swap_during_one_transaction(game, question_first):
    """同一次休整中若数字与问号来回跳变，不能在重入时重做刚才的交易。"""
    ctrl, brain, device = game
    p, *_ = _r3_purchase(game)
    ctrl._last_turn_round = ctrl._last_observed_ocr_round = 15
    _one_deployed(ctrl, p.state)
    numbered = replace(p.state, round_num=15)
    question = replace(p.state, round_num=None, is_question_round=True)
    first, glitch = (question, numbered) if question_first else (numbered, question)
    expected = "?" if question_first else 15
    frames = iter([first, replace(glitch, money=3)])
    ctrl.vision.read_state.side_effect = lambda *_a, **_kw: next(frames, first)

    brain.predict_action = Mock(return_value=(ACT_REFRESH, 1.0))
    ctrl.vision.is_sell_overlay_visible.return_value = True
    ctrl.execute_rest_turn(p.context, device, AUTO)
    assert ctrl._finish_only_round == expected
    assert ctrl._current_round_token() == expected
    brain.predict_action.assert_called_once()
    assert device.clicks == [(1216, 458)]
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.execute_rest_turn(p.context, device, AUTO)
    brain.predict_action.assert_called_once()
    assert device.clicks == [(1216, 458), (1200, 103)]
