"""本地任务和 AgentServer 的画面自检均须向调用方报告截屏失败。"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_live
from agent import main


@pytest.fixture(params=["local", "agent_server"])
def self_check(request, monkeypatch):
    core = main.StrongholdAgentController()
    registry = Mock()
    actions = {}
    registry.custom_action.side_effect = lambda name: lambda cls: actions.setdefault(name, cls)
    if request.param == "local":
        monkeypatch.setattr("maa.resource.Resource", lambda: registry)
        run_live._register_local_resource(core)
    else:
        monkeypatch.setattr(main, "StrongholdAgentController", lambda: core)
        monkeypatch.setattr("maa.agent.agent_server.AgentServer", registry)
        main._register_maa_agent()
    ctx = Mock()
    argv = SimpleNamespace(custom_action_param='{"ui_scale": 0.9, "strategy_id": "band_amiya"}')
    action = actions["Stronghold_ScreenSelfCheck"]()
    job = ctx.tasker.controller.post_screencap.return_value.wait.return_value
    job.succeeded = True
    return core, ctx, job, lambda: action.run(ctx, argv).success


@pytest.mark.parametrize("image", [None, np.empty((0, 1280, 3), dtype=np.uint8)])
def test_empty_frame_fails_without_publishing_preview(self_check, image, capsys):
    core, _, job, run = self_check
    job.get.return_value = image
    core._save_live_preview = Mock()
    assert run() is False
    core._save_live_preview.assert_not_called()
    assert "自检失败" in capsys.readouterr().out


def test_failed_capture_does_not_use_a_cached_frame(self_check):
    core, _, job, run = self_check
    job.succeeded = False
    core.run_screen_self_check = Mock()
    assert run() is False
    job.get.assert_not_called()
    core.run_screen_self_check.assert_not_called()


@pytest.mark.parametrize("stage", ["post", "wait", "get"])
def test_capture_exception_fails_without_escaping_callback(self_check, stage, capsys):
    core, ctx, job, run = self_check
    post = ctx.tasker.controller.post_screencap
    target = {"post": post, "wait": post.return_value.wait, "get": job.get}[stage]
    target.side_effect = RuntimeError("capture unavailable")
    core.run_screen_self_check = Mock()
    assert run() is False
    core.run_screen_self_check.assert_not_called()
    assert "capture unavailable" in capsys.readouterr().out


def test_self_check_keeps_success_and_configuration(self_check):
    core, ctx, job, run = self_check
    image = np.full((720, 1280, 3), 128, dtype=np.uint8)
    job.get.return_value = image
    core.run_screen_self_check = Mock(return_value={"resolution": "1280x720"})
    assert run() is True
    core.run_screen_self_check.assert_called_once_with(ctx, image, ui_scale=0.9, strategy_id="band_amiya")
    ctx.tasker.controller.post_click.assert_not_called()
