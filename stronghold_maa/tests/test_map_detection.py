"""棋盘识别、模型地形与部署前复核。仅使用内存截图和假设备。"""
import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import run_live
from agent.main import StrongholdAgentController, _AutoInputStopped, _BoardDeployment
from agent.vision import LiveScreenState
from test_controller_sync import _CallbackController
from test_vision_roi_ledger import _make_board_image_from_ref
from web_ui import StrongholdWebController


@pytest.fixture
def core(tmp_path):
    return StrongholdAgentController(preview_path=tmp_path / "debug" / "frame.png")


def tinted_board(core, mid, expanded=True):
    frame = _make_board_image_from_ref(core.data_dir, mid, shop_expanded=expanded)
    # 本次冰面实机帧对参考图的 RGB 中位偏移约为 (+12, +19, +25)。
    return cv2.add(frame, (25, 19, 12, 0))


def test_all_reference_cameras_with_renderer_color_shift(core):
    refs = json.loads((core.data_dir / "garrison_board_refs.json").read_text(encoding="utf-8"))
    for mid, cameras in refs["maps"].items():
        for camera in cameras:
            expanded = camera == "expanded"
            frame = tinted_board(core, mid, expanded)
            assert core.vision.recognize_board_map(frame, shop_expanded=expanded)[0] == mid, (mid, camera)


def test_missing_map_still_stops_before_drag(core):
    ice = tinted_board(core, "m11")
    hidden = tinted_board(core, "m09")
    for image in (cv2.addWeighted(ice, 0.5, hidden, 0.5, 0), ice[:, ::-1].copy(),
                  cv2.add(ice, (45, 45, 45, 0)), np.zeros_like(ice)):
        assert core.vision.recognize_board_map(image)[0] is None
    core.vision.is_shop_expanded = Mock(return_value=True)
    brain = core._get_brain("rule", "rule:auto")
    device = _CallbackController(np.zeros_like(ice))
    actor = Mock()
    state = LiveScreenState(1280, 720, round_num=1, shop_expanded=True)
    with pytest.raises(_AutoInputStopped, match="未能锁定地图"):
        _BoardDeployment(core, object(), device, actor, brain, state, 1.0, set(), lambda _: True)
    actor.deploy_from_bench.assert_not_called()
    assert not device.clicks and not device.swipes and core.read_manual_control()["paused"]
    snap = json.loads(core._state_path.read_text(encoding="utf-8"))
    assert not snap["match"]["map_locked"] and not snap["match"]["map_id"]
    assert all(not c["deployable"] and c["terrain_kind"] == "unknown" for c in snap["board"]["cells"])


def test_deployment_rechecks_ice_and_plans_distinct_cells_for_duplicate_units(core):
    from env import UnitInst

    ice = tinted_board(core, "m11")
    device = _CallbackController(ice)
    brain = core._get_brain("rule", "rule:auto")
    brain.set_map("m02")
    brain.env.board = []
    brain.env.bench = [UnitInst(spec=brain.env.catalog.operators["卡达"], elite=False) for _ in range(2)]
    state = LiveScreenState(1280, 720, round_num=1, shop_expanded=True, remaining_deploy=8)
    core.vision.is_shop_expanded = Mock(return_value=True)
    _BoardDeployment(core, object(), device, Mock(), brain, state, 1.0, set(), lambda _: True)
    assert core.match_map_id == brain.env.map_data.map_id == "m11"
    plan = brain.plan_board_deployment()
    assert len(plan) == 2
    used = set()
    for _ in range(2):
        col, row, _ = core._build_unit_candidate_cells(brain, "卡达", plan, used, [])[0]
        assert (col, row) not in used and core._operator_tile_allowed(brain, "卡达", (col, row))
        used.add((col, row))
    assert used == {(p.col, p.row) for p in plan}
    snap = core.build_ai_memory_snapshot()
    assert snap["match"]["map_locked"] and snap["match"]["map_id"] == "m11"
    cells = {(c["col"], c["row"]): c for c in snap["board"]["cells"]}
    assert cells[1, 2]["terrain_kind"] == "high" and not cells[2, 2]["deployable"]


def test_correcting_money_does_not_lock_legacy_fallback_map(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    web.ai_state_file.parent.mkdir(parents=True, exist_ok=True)
    state = {"match": {"map_id": "m02", "map_locked": False}, "ocr": {"round": 1, "money": 4}}
    web.ai_state_file.write_text(json.dumps(state), encoding="utf-8")
    ok, _, response = web.apply_ai_memory_patch({"ocr": {"money": 2}})
    assert ok and response["ai_memory"]["ocr"]["money"] == 2
    assert not response["ai_memory"]["match"]["map_locked"]
    ok, _, response = web.apply_ai_memory_patch({"match": {"map_id": "m11"}})
    assert ok and response["ai_memory"]["match"]["map_locked"]
    assert response["ai_memory"]["match"]["map_id"] == "m11"


def test_offline_runtime_does_not_start_emulator_helpers(monkeypatch):
    from maa.toolkit import Toolkit

    probe = Mock(return_value=[])
    monkeypatch.setattr(Toolkit, "find_adb_devices", probe)
    monkeypatch.setattr(Toolkit, "find_desktop_windows", probe)
    assert run_live._discover_targets(init_toolkit=False) == ([], [])
    probe.assert_not_called()
