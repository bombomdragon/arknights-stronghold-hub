"""本地无代理端到端 HTTP API 契约测试与路径安全边界测试。"""

import json
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_log_visualizer.server import create_server


@pytest.fixture(scope="module")
def live_server_url():
    srv = create_server(ROOT, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    srv.server_close()


def _opener():
    # 严禁走本机系统代理，直连 127.0.0.1
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_json(url: str):
    with _opener().open(url, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_health_meta_sessions_and_session_detail(live_server_url):
    health = _get_json(f"{live_server_url}/api/health")
    assert health["ok"] is True

    meta = _get_json(f"{live_server_url}/api/meta")
    assert len(meta["maps"]) >= 10
    assert len(meta["operators"]) >= 210

    listing = _get_json(f"{live_server_url}/api/sessions")
    default_id = listing["default_session_id"]
    assert default_id
    assert listing["counts"]["total"] >= 5

    q = urllib.parse.urlencode({"id": default_id})
    detail = _get_json(f"{live_server_url}/api/session?{q}")
    assert detail["session_id"] == default_id
    assert len(detail["events"]) >= 50
    assert len(detail["decision_series"]) >= 50


def test_avatar_frame_and_security_boundaries(live_server_url):
    q = urllib.parse.urlencode({"name": "烈夏", "elite": "0"})
    with _opener().open(f"{live_server_url}/api/avatar?{q}", timeout=10) as resp:
        assert resp.status == 200
        raw = resp.read()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    # 路径穿越防护
    for bad_url in [
        f"{live_server_url}/api/avatar?name=../server.py",
        f"{live_server_url}/api/frame?key=../README.md",
        f"{live_server_url}/ui/../server.py",
        f"{live_server_url}/api/session?id=nonexistent_id",
    ]:
        with pytest.raises(urllib.error.HTTPError) as exc:
            _opener().open(bad_url, timeout=10)
        assert exc.value.code in (400, 403, 404)


def test_upload_and_live_endpoint(live_server_url):
    live = _get_json(f"{live_server_url}/api/live")
    assert live["has_live_log"] is True
    assert live["live_memory"] is not None

    payload = json.dumps(
        {
            "filename": "custom_demo.log",
            "content": "[2026-12-14 22:10:00][info] [Step 01] R1 钱=4 本=1(升费=5) 商店=[#2:烈夏(2金)] 满手牌=False -> 买商店卡位#2 (V=18.20)",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{live_server_url}/api/upload",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with _opener().open(req, timeout=10) as resp:
        assert resp.status == 200
        res = json.loads(resp.read().decode("utf-8"))
    assert len(res["sessions"]) == 1
    up_id = res["sessions"][0]["session_id"]

    q = urllib.parse.urlencode({"id": up_id})
    got = _get_json(f"{live_server_url}/api/session?{q}")
    assert got["kpis"]["total_steps"] == 1


def test_windows_launcher_bat_is_ascii_crlf_and_runs_under_cmd():
    import subprocess

    bat = ROOT / "一键启动实机日志可视化演示.bat"
    assert bat.is_file()
    raw = bat.read_bytes()
    assert raw.count(b"\r\n") >= 8
    assert raw.count(b"\n") == raw.count(b"\r\n")
    assert all(b < 128 for b in raw), "批处理脚本正文必须为纯 ASCII，避免 chcp 65001 切换后 cmd.exe 偏移错乱"

    if sys.platform == "win32":
        proc = subprocess.run(
            ["cmd.exe", "/c", str(bat), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            timeout=20,
        )
        out = proc.stdout.decode("utf-8", errors="replace") + proc.stderr.decode("utf-8", errors="replace")
        assert proc.returncode == 0, out
        assert "实机日志可视化演示台" in out
        assert "不是内部或外部命令" not in out
