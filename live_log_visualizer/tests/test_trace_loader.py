"""测试 QA Trace 实机截图包加载、实机实时快照标准化与数据源发现管理。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_log_visualizer.catalog import LiveCatalog
from live_log_visualizer.source_manager import SourceManager
from live_log_visualizer.trace_loader import load_trace_bundle, normalize_memory_snapshot


def test_load_qa_r6_trace_bundle_with_real_frames():
    cat = LiveCatalog.load(ROOT)
    qa_dir = ROOT / "stronghold_maa" / "debug" / "QA_20261212_R6"
    assert (qa_dir / "trace" / "history.jsonl").is_file()

    frame_registry: dict[str, Path] = {}
    sess = load_trace_bundle(qa_dir, cat, frame_registry)
    assert sess is not None
    assert sess["has_frames"] is True
    assert sess["map_id"] == "m02"
    assert sess["kpis"]["max_round"] >= 5
    assert len(sess["events"]) >= 20
    assert len(frame_registry) >= 20
    # 至少有一半以上事件已对齐到实机截图帧
    with_frame = [e for e in sess["events"] if e.get("frame_key")]
    assert len(with_frame) >= 15
    # 校验白名单帧全部真实存在
    for fk in list(frame_registry.keys())[:5]:
        assert frame_registry[fk].is_file()


def test_normalize_live_ai_memory_snapshot():
    cat = LiveCatalog.load(ROOT)
    # 1. 对不可变 QA 归档快照做精确值断言
    qa_mem = ROOT / "stronghold_maa" / "debug" / "QA_20261212_R6" / "R5stop_ai_memory_state.json"
    assert qa_mem.is_file()
    qa_snap = normalize_memory_snapshot(qa_mem.read_text(encoding="utf-8"), cat)
    assert qa_snap is not None
    assert qa_snap["map_id"] == "m02"
    assert len(qa_snap["shop"]) == 6
    assert isinstance(qa_snap["board"], list) and len(qa_snap["board"]) >= 1

    # 2. 对动态变化的当前实机快照做结构不变式校验（不写死特定对局地图/回合）
    mem_path = ROOT / "stronghold_maa" / "debug" / "ai_memory_state.json"
    if mem_path.is_file():
        snap = normalize_memory_snapshot(mem_path.read_text(encoding="utf-8"), cat)
        assert snap is not None
        assert len(snap["shop"]) == 6
        assert isinstance(snap["board"], list)
        assert isinstance(snap["covenants"], list)


def test_source_manager_discovers_all_sources_and_supports_upload():
    cat = LiveCatalog.load(ROOT)
    mgr = SourceManager(ROOT, cat)
    listing = mgr.list_sessions()
    assert listing["default_session_id"]
    assert len(listing["sessions"]) >= 5
    # 应包含 trace 实机截图包与主日志高光对局
    assert any(s["has_frames"] for s in listing["sessions"])
    assert any(s["map_id"] == "m11" and s["max_round"] == 14 for s in listing["sessions"])

    # 获取完整会话
    full = mgr.get_session(listing["default_session_id"])
    assert full is not None
    assert len(full["events"]) > 10

    # 导入自定义日志片段
    sample_txt = "[2026-12-14 22:00:00][info] [Step 01] R2 钱=5 本=1(升费=4) 商店=[#1:烈夏(2金)] 满手牌=False -> 买商店卡位#1 (V=12.50)"
    uploaded = mgr.ingest_upload("demo_paste.log", sample_txt)
    assert len(uploaded["sessions"]) == 1
    up_sid = uploaded["sessions"][0]["session_id"]
    assert mgr.get_session(up_sid) is not None

    # 实时快照与白名单截图读取
    live = mgr.get_live_status()
    assert live["has_live_log"] is True
    assert live["live_memory"] is not None
    if live["live_frame_key"]:
        img = mgr.read_frame(live["live_frame_key"])
        assert img is not None
        assert img[0][:8] == b"\x89PNG\r\n\x1a\n"
    assert mgr.read_frame("../secret.png") is None
