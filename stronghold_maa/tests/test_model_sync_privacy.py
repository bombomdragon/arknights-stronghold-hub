"""模型同步只使用测试配置和模拟的 scp，不连接真实训练机。"""
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from web_ui import StrongholdWebController


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.delenv("STRONGHOLD_MODEL_SOURCE", raising=False)
    web = StrongholdWebController(root_dir=tmp_path)
    web._job_guard = Mock()
    web.append_log = Mock()
    return web


def run_sync(web):
    with patch("web_ui.threading.Thread") as thread:
        ok, message = web.sync_model_from_5090()
        assert ok, message
        thread.return_value.start.assert_called_once()
        thread.call_args.kwargs["target"]()
    assert not web._syncing and web._sync_proc is None
    return message + str(web.append_log.call_args_list)


@pytest.mark.parametrize("source", ["", "-bad:/runs", "private-host:/runs\nextra"])
def test_missing_or_invalid_source_never_starts_sync(controller, monkeypatch, source):
    monkeypatch.setenv("STRONGHOLD_MODEL_SOURCE", source)
    with patch("web_ui.threading.Thread") as thread:
        ok, message = controller.sync_model_from_5090()
        assert not ok and not controller._syncing
        assert "private-host" not in message
        thread.assert_not_called()


def test_local_source_and_fallback_are_private(controller, tmp_path):
    config = tmp_path / "config" / "model_source.local.txt"
    config.parent.mkdir(exist_ok=True)
    config.write_text("private-host:/private-dir/runs/\n", encoding="utf-8")
    controller.inspect_model = Mock(return_value={"arch_label": "test", "size_mb": 1})
    calls = []

    def transfer(cmd, **kwargs):
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        assert cmd[-2].startswith("private-host:/private-dir/runs/v")
        calls.append(cmd[-2])
        if len(calls) == 1:
            return Mock(returncode=1)
        Path(cmd[-1]).write_bytes(b"model")
        return Mock(returncode=0)

    with patch("web_ui.subprocess.Popen", side_effect=transfer):
        logs = run_sync(controller)
    assert calls[0] != calls[1]
    assert len(list(controller.model_path.parent.glob("*.onnx"))) == 12
    assert "private-host" not in logs and "private-dir" not in logs


def test_environment_override_and_sync_errors_are_private(controller, tmp_path, monkeypatch):
    config = tmp_path / "config" / "model_source.local.txt"
    config.parent.mkdir(exist_ok=True)
    config.write_text("unused:/runs", encoding="utf-8")
    source = "private-host:/private-dir/runs"
    monkeypatch.setenv("STRONGHOLD_MODEL_SOURCE", source)
    proc = Mock(returncode=1)
    proc.wait.side_effect = [subprocess.TimeoutExpired(source, 90), 1]
    with patch("web_ui.subprocess.Popen", side_effect=[proc, OSError(source)]) as start:
        logs = run_sync(controller)
    assert start.call_args.args[0][-2].startswith(source + "/")
    proc.kill.assert_called_once()
    assert "超时" in logs and "OSError" in logs
    assert "private-host" not in logs and "private-dir" not in logs
