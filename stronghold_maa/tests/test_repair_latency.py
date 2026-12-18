"""回合末自修使用同帧整备区和人数，覆盖可信空、漏扫与锁定状态。"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.main import StrongholdAgentController, _AutoInputStopped
from agent.vision import LiveScreenState


@pytest.fixture
def repair(tmp_path):
    ctrl = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    ctrl.read_manual_control = Mock(return_value={"paused": False, "click_inspect_uncertain": False})
    frame = np.full((720, 1280, 3), 54, np.uint8)
    frame[:100] = 120
    actor = Mock(dry_run=False, w=1280, h=720)
    brain = Mock(_override_locked_fields=set())
    state = LiveScreenState(1280, 720, round_num=3, is_rest_phase=True, shop_expanded=True, remaining_deploy=3)
    ctrl.vision.read_state = Mock(return_value=state)
    ctrl.vision.is_sell_overlay_visible = Mock(return_value=False)
    ctrl._scan_bench_slots_safe = Mock(return_value=[])
    capture, scan, place = Mock(return_value=frame.copy()), Mock(return_value=(True, [])), Mock()

    def run(**options):
        cfg = dict(verify_stats={}, chosen_posture="blue_turtle", focus_fac=None,
                   safe_fallback_cells=[], shop_expanded=True, round_num=3, capture_fn=capture,
                   initial_frame=frame, ensure_expanded_and_scan_fn=scan, place_fn=place)
        return ctrl._repair_after_board_verify(object(), None, actor, brain, **{**cfg, **options})

    return SimpleNamespace(ctrl=ctrl, actor=actor, brain=brain, frame=frame, capture=capture,
                           state=state, scan=scan, place=place, run=run)


def _stale_bench(ctrl):
    ctrl._last_detected_bench_occ = [9, 8]
    ctrl.live_bench_slots = [(9, "折桠")]
    ctrl.live_bench_meta = {9: {"name": "折桠"}, 8: {"name": "召唤物"}}
    ctrl.live_bench_summon_slots = {8: {"name": "召唤物"}}


def test_no_repair_reuses_untouched_frame_for_controls_and_bench(repair):
    stats, expanded, slots = repair.run()
    assert expanded and slots == [] and stats["triggered"] == 0
    repair.capture.assert_not_called()
    repair.scan.assert_not_called()
    repair.ctrl._scan_bench_slots_safe.assert_called_once_with(repair.frame, shop_expanded=True, k=1.0)
    hud = repair.ctrl.vision.read_state
    assert hud.call_count == 1 and hud.call_args.args[1] is repair.frame
    assert hud.call_args.kwargs["controls_only"] is True
    repair.brain.plan_board_deployment.assert_not_called()


def test_confirmed_empty_never_redeploys_stale_operator(repair):
    _stale_bench(repair.ctrl)
    stats, _, slots = repair.run(verify_stats={"emptied": 1})
    assert slots == [] and stats["triggered"] == 0
    assert repair.capture.call_count == 1 and repair.ctrl._scan_bench_slots_safe.call_count == 2
    assert repair.ctrl._last_detected_bench_occ == [] and not repair.ctrl.live_bench_slots
    assert not repair.ctrl.live_bench_meta and not repair.ctrl.live_bench_summon_slots
    repair.place.assert_not_called()


@pytest.mark.parametrize("reason", ["paused", "locked", "already_done", "black", "overlay",
                                    "collapsed", "missing_recheck", "transient_empty"])
def test_untrusted_or_skipped_scan_preserves_bench(repair, reason):
    ctrl = repair.ctrl
    _stale_bench(ctrl)
    if reason == "paused":
        ctrl.read_manual_control.return_value["paused"] = True
    elif reason == "locked":
        ctrl._override_locked_fields.add("board")
    elif reason == "already_done":
        ctrl._board_repair_done_round = 3
    elif reason == "black":
        repair.frame.fill(0)
    elif reason == "overlay":
        ctrl.vision.is_sell_overlay_visible.return_value = True
    elif reason == "collapsed":
        repair.state.shop_expanded = False
    elif reason == "missing_recheck":
        repair.capture.return_value = None
    else:
        ctrl._scan_bench_slots_safe.side_effect = [[], [9]]
    stats, _, slots = repair.run()
    assert slots is None and stats["triggered"] == 0
    assert ctrl._last_detected_bench_occ == [9, 8] and ctrl.live_bench_slots == [(9, "折桠")]
    assert 8 in ctrl.live_bench_summon_slots and 9 in ctrl.live_bench_meta
    repair.place.assert_not_called()


def test_locked_bench_uses_explicit_slots(repair):
    _stale_bench(repair.ctrl)
    repair.ctrl._override_locked_fields.add("bench")
    repair.state.remaining_deploy = 0
    _, _, slots = repair.run()
    assert slots == [9] and repair.ctrl.live_bench_slots == [(9, "折桠")]
    repair.ctrl._scan_bench_slots_safe.assert_not_called()


@pytest.mark.parametrize("change", [{"round_num": 4}, {"is_ready": True},
                                    {"is_battle": True}, {"in_promo_pick": True}])
def test_changed_phase_aborts_before_any_repair(repair, change):
    _stale_bench(repair.ctrl)
    for key, val in change.items():
        setattr(repair.state, key, val)
    with pytest.raises(_AutoInputStopped):
        repair.run(verify_stats={"emptied": 1})
    assert repair.ctrl._last_detected_bench_occ == [9, 8]
    repair.ctrl._scan_bench_slots_safe.assert_not_called()
    repair.place.assert_not_called()


def test_missing_sale_receipt_keeps_original_cell(repair):
    ctrl = repair.ctrl
    cell = (1, 2)
    ctrl.board_unit_records = {cell: "角峰"}
    ctrl.occupied_board_cells = {cell}
    ctrl.live_bench_slots = [(9, "折桠")]
    ctrl._last_verify_issues = {"restored": [{"op_kind": "vacate", "cell": cell}]}
    ctrl._scan_bench_slots_safe.return_value = [9]
    ctrl._unit_deploy_priority = Mock(side_effect=[1, 99])
    repair.state.remaining_deploy = 0
    spec = SimpleNamespace(is_melee=True, is_healer=False)
    repair.brain.env.catalog.operators = {"角峰": spec, "折桠": spec}
    repair.brain.env.deploy_cap = 1
    repair.capture.return_value = None
    ctrl._pause_for_verification = Mock(side_effect=_AutoInputStopped("售出待核"))
    with pytest.raises(_AutoInputStopped, match="售出待核"):
        repair.run(verify_stats={"restored": 1})
    repair.actor.sell_board_unit.assert_called_once()
    assert ctrl.board_unit_records == {cell: "角峰"} and cell in ctrl.occupied_board_cells
    repair.brain.remove_shadow_unit.assert_not_called()
    repair.place.assert_not_called()
