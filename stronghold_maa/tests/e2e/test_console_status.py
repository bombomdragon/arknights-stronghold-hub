"""本地页面回归，设备发现和任务执行均与实机隔离。"""
import json
import shutil

from .harness import MAA_ROOT


def test_console_badge_and_self_check_readings(tmp_path, live_server_factory, qt_browser, monkeypatch):
    ui = tmp_path / "ui"
    ui.mkdir()
    shutil.copy2(MAA_ROOT / "ui" / "index.html", ui)
    server = live_server_factory(tmp_path)
    ctrl = server["controller"]
    monkeypatch.setattr(ctrl, "discover_devices", lambda: {"adb": [], "win32": []})
    ctrl._live_metrics.update(round="9", money="30", level="4")
    snapshot = {
        "ts": 1, "phase": "画面自检", "board": {}, "shop": [],
        "ocr": {"unrecognized_check": True, "round": None, "money": None, "level": None},
        "shadow": {"round": 1, "money": 4, "level": 1, "hp": 18},
    }
    ctrl.ai_state_file.write_text(json.dumps(snapshot), encoding="utf-8")
    assert qt_browser.open(server["base_url"] + "/")
    qt_browser.wait_for("document.getElementById('memSummaryBar').textContent.includes('未识别到局内数据')")
    qt_browser.pump_events(750)
    read = "id => document.getElementById(id).textContent"
    assert qt_browser.eval_js(f"['manualBadge','kpiRound','kpiMoney'].map({read})") == [
        "待命中", "-", "- 金 / - 本",
    ]
    assert "已买" not in qt_browser.eval_js("document.getElementById('memShopGrid').textContent")
    for status, mode, paused, expected in (
        ("idle", "auto", False, "待命中"),
        ("stopping", "auto", True, "停止中…"),
        ("running", "check", False, "画面自检中"),
        ("running", "dry", False, "演练预览中"),
        ("running", "single", False, "单回合辅助中"),
        ("running", "auto", True, "人工接管暂停中"),
        ("running", "auto", False, "自动托管中"),
    ):
        args = json.dumps([status, mode, {"paused": paused}])
        assert qt_browser.eval_js(f"manualBadgeState(...{args})[0]") == expected
    assert qt_browser.eval_js(
        "(() => {renderLiveCounters({round: 3, money: 0, level: 2});"
        "return document.getElementById('kpiMoney').textContent;})()"
    ) == "0 金 / 2 本"
    assert not qt_browser.console_errors
