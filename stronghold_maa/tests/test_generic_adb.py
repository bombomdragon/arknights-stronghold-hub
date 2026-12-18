"""用模拟的 ADB 列表、作业和截图验证通用通道，不连接真实设备。"""
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from maa.controller import MaaAdbInputMethodEnum as Input, MaaAdbScreencapMethodEnum as Shot

import run_live
from agent import generic_adb as adb
from agent.actions import NativeMaaActions
from agent.geometry import PixelPoint
from web_ui import StrongholdWebController


@pytest.fixture
def fake_adb(monkeypatch, tmp_path):
    binary = tmp_path / "test adb.exe"
    binary.touch()
    monkeypatch.setenv("STRONGHOLD_ADB_PATH", str(binary))
    monkeypatch.delenv("STRONGHOLD_TEST_NO_DEVICES")
    with patch("agent.generic_adb.subprocess.run") as execute, patch("maa.controller.AdbController") as create:
        execute.return_value = Mock(returncode=0, stdout="")
        monkeypatch.setattr(adb.time, "sleep", lambda _: None)
        yield execute, create


def test_no_device_mode_blocks_all_discovery_and_connection():
    with patch("agent.generic_adb.subprocess.run") as execute, patch("maa.controller.AdbController") as create:
        assert not adb.scan([], "5555")[0]
        assert adb.connect(Mock()) is None
        execute.assert_not_called()
        create.assert_not_called()


@pytest.mark.parametrize("invalid", ["0", "65536", "emulator-0", "host:5555", "--help", "5555 & more", "5555\n5556"])
def test_address_must_be_local(invalid, fake_adb):
    with pytest.raises(ValueError):
        adb.scan([], invalid)
    fake_adb[0].assert_not_called()


def test_scan_accepts_only_online_emulators_and_deduplicates(fake_adb):
    execute, _ = fake_adb
    execute.return_value.stdout = (
        "List of devices attached\nemulator-5554\tdevice\n127.0.0.1:62001\tdevice\n"
        "localhost:62001\tdevice\n127.0.0.1:5555\toffline\nUSB_SERIAL\tdevice\n"
    )
    known = [SimpleNamespace(name="雷电", address="emulator-5554"), SimpleNamespace(name="旧实例", address="127.0.0.1:5555")]
    devices, _ = adb.scan(known)
    assert [(d.name, adb.local_address(d.address)) for d in devices] == [
        ("雷电", "emulator-5554"), ("安卓模拟器", "127.0.0.1:62001")]
    assert execute.call_count == 1 and execute.call_args.args[0][1:] == ["devices"]


def test_manual_port_is_connected_and_verified_only_on_request(fake_adb):
    execute, _ = fake_adb
    execute.side_effect = [Mock(returncode=0, stdout=text) for text in (
        "emulator-5554\tdevice", "connected", "emulator-5554\tdevice\n127.0.0.1:62001\tdevice")]
    devices, _ = adb.scan([], "62001")
    assert [d.address for d in devices] == ["127.0.0.1:62001"]
    assert [c.args[0][1:] for c in execute.call_args_list] == [
        ["devices"], ["connect", "127.0.0.1:62001"], ["devices"]]


@pytest.mark.parametrize("state", ["offline", "unauthorized", "missing", "timeout"])
def test_unavailable_instance_never_falls_through_to_another_device(state, fake_adb):
    execute, create = fake_adb
    execute.return_value.stdout = "emulator-5554\tdevice\n"
    if state == "timeout":
        execute.side_effect = subprocess.TimeoutExpired("adb", 6)
    elif state != "missing":
        execute.return_value.stdout += "127.0.0.1:62001\t" + state
    known = [SimpleNamespace(name="旧实例", address="127.0.0.1:62001")]
    assert run_live._connect_target("adb-generic", [1], known, "62001")[1:] == (None, 2)
    create.assert_not_called()


def controller(frame=True):
    ctrl = Mock()
    ctrl.post_connection.return_value.wait.return_value.succeeded = True
    job = ctrl.post_screencap.return_value.wait.return_value
    job.succeeded = True
    job.get.return_value = np.full((72, 128, 3), int(frame), dtype=np.uint8)
    return ctrl


def test_multiple_devices_require_selection_then_connect_only_selected(fake_adb):
    execute, create = fake_adb
    execute.return_value.stdout = "emulator-5554\tdevice\n127.0.0.1:62001\tdevice\n"
    for kind in ("adb-generic", "auto", "adb"):
        assert run_live._connect_target(kind, [1], [Mock(address="emulator-5554"), Mock(address="127.0.0.1:62001")])[2] == 2
    create.assert_not_called()
    create.return_value = controller()
    assert run_live._connect_target("adb-generic", [1], [], "62001") == ("adb-generic", create.return_value, 0)
    opts = create.call_args.kwargs
    assert opts["address"] == "127.0.0.1:62001"
    assert opts["config"]["command"]["KillServer"] == ["{ADB}", "-s", "{ADB_SERIAL}", "get-state"]
    assert opts["screencap_methods"] & Shot.Encode and not opts["screencap_methods"] & Shot.EmulatorExtras
    assert opts["input_methods"] & Input.Maatouch and not opts["input_methods"] & Input.EmulatorExtras


@pytest.mark.parametrize("failure", ["connect", "black", "capture", "constructor"])
def test_compatibility_retry_stays_on_same_target(failure, fake_adb):
    _, create = fake_adb
    first, second = controller(frame=False), controller()
    if failure == "connect":
        first.post_connection.return_value.wait.return_value.succeeded = False
    if failure == "capture":
        first.post_screencap.return_value.wait.return_value.succeeded = False
    create.side_effect = [RuntimeError() if failure == "constructor" else first, second]
    assert adb.connect(adb.AdbTarget("test", "adb", "emulator-5554")) is second
    assert [c.kwargs["address"] for c in create.call_args_list] == ["emulator-5554"] * 2
    assert create.call_args.kwargs["input_methods"] == Input.AdbShell
    if failure == "capture":
        first.post_screencap.return_value.wait.return_value.get.assert_not_called()


def test_native_adb_black_screen_retries_generic_with_same_address(fake_adb):
    execute, create = fake_adb
    execute.return_value.stdout = "emulator-5554\tdevice\nemulator-5556\tdevice"
    create.return_value = controller()
    target = SimpleNamespace(name="test", address="emulator-5556")
    with patch("run_live._build_controller", return_value=controller(frame=False)):
        assert run_live._connect_target("auto", [1], [target]) == ("adb-generic", create.return_value, 0)
    assert create.call_args.kwargs["address"] == target.address


def test_failed_touch_down_falls_back_to_one_swipe():
    ctrl = Mock()
    ctrl.post_touch_down.return_value.succeeded = False
    actor = NativeMaaActions(ctrl, Mock(), 1280, 720)
    actor.drag_with_hold(PixelPoint(10, 20), PixelPoint(30, 40), move_ms=360)
    ctrl.post_swipe.assert_called_once_with(10, 20, 30, 40, 360)
    ctrl.post_touch_move.assert_not_called()
    ctrl.post_touch_up.assert_not_called()


def test_cli_address_implies_generic(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_live.py", "--mode", "check", "--adb-address", "62001"])
    with patch("run_live.run_task", return_value=0) as run:
        assert run_live.main() == 0
        assert run.call_args.kwargs["prefer_device"] == "adb-generic"
        assert run.call_args.kwargs["adb_address"] == "127.0.0.1:62001"


def test_web_capture_passes_validated_instance_to_child(tmp_path):
    web = StrongholdWebController(root_dir=tmp_path)
    web._job_guard = Mock()
    with patch("web_ui.subprocess.Popen") as start, patch("web_ui.threading.Thread"):
        assert not web.capture_frame("adb-generic", "host:5555")[0]
        assert not web.capture_frame("win32", "5555")[0]
        start.assert_not_called()
        start.return_value.poll.return_value = None
        assert web.capture_frame("adb-generic", "62001")[0]
        args = start.call_args.args[0]
        assert args[args.index("--device") + 1] == "adb-generic"
        assert args[args.index("--adb-address") + 1] == "127.0.0.1:62001"
