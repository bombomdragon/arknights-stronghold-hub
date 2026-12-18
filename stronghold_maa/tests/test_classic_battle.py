"""经典主题在开战动画和战斗中只显示图标或计数，右上可能残留休整按钮。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, StrongholdVision


@pytest.fixture
def vision():
    data = resolve_data_dir()
    return StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)


def _battle(preparing=False):
    frame = np.full((720, 1280, 3), 24, np.uint8)
    frame[24:43, 778:790] = (140, 180, 0)
    amber = (26, 125, 204)
    cv2.rectangle(frame, (565, 12), (714, 48), amber, 2)
    if preparing:
        frame[17:42, 609:670] = amber
    else:
        frame[19:42, 590:604] = amber
        cv2.putText(frame, "0/4", (640, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.56, amber, 2)
    return frame


@pytest.mark.parametrize("height", [360, 540, 720, 1080])
@pytest.mark.parametrize("preparing", [True, False])
def test_classic_icon_overrides_stale_ready_button(vision, height, preparing):
    frame = cv2.resize(_battle(preparing), (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    ready = vision.geo.roi_ready_button(w, h)
    vision._custom_ocr_fn = lambda _, r: [OcrBox("准备就绪", r.x, r.y, r.w, r.h)] if r == ready else []
    assert vision.detect_shop_theme(frame, default="unknown") == "terminal"
    state = vision.read_state(None, frame, controls_only=True)
    assert state.theme == "terminal" and state.is_battle
    assert not state.is_rest_phase and not state.is_ready and not state.shop_expanded
    assert vision.ocr_calls == 2


def test_classic_icon_needs_orange_frame_and_green_tower(vision):
    frame = _battle(True)
    frame[44:52] = 24
    assert not vision.read_state(None, frame, theme="terminal").is_battle
    frame = _battle()
    frame[24:43, 778:790] = (210, 185, 0)
    assert not vision.read_state(None, frame, theme="terminal").is_battle
    frame[16:47, 748:835] = 135
    frame[24:43, 778:790] = (140, 180, 0)
    assert not vision.read_state(None, frame, theme="terminal").is_battle


@pytest.mark.parametrize("theme,color", [
    ("closure", (210, 110, 40)), ("ursus", (35, 80, 210)), ("terminal", (110, 185, 65)),
])
def test_other_headers_are_not_classic_battle(vision, theme, color):
    frame = _battle()
    frame[:57, 420:860] = color
    frame[24:43, 778:790] = (140, 180, 0)
    state = vision.read_state(None, frame)
    assert state.theme == theme and not state.is_battle


def _closure_countdown():
    """可露希尔的青色回合牌、右侧耐久塔和中间金色计数器（模拟，不包含实机素材）。"""
    frame = np.full((720, 1280, 3), 24, np.uint8)
    frame[23:44, 485:515] = (218, 202, 0)
    frame[22:42, 779:789] = (210, 185, 0)
    amber = (0, 176, 245)
    cv2.rectangle(frame, (560, 4), (720, 55), amber, 1)
    frame[5:12, 663:718] = amber
    cv2.ellipse(frame, (606, 29), (15, 8), 0, 0, 360, amber, -1)
    cv2.putText(frame, "0", (642, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, amber, 2)
    cv2.putText(frame, "/8", (655, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 230, 230), 2)
    return frame


@pytest.mark.parametrize("height", [360, 540, 720, 1080])
def test_closure_countdown_overrides_stale_ready(vision, height):
    frame = cv2.resize(_closure_countdown(), (height * 16 // 9, height), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    top = vision.geo.roi_top_banner(w, h)
    vision._custom_ocr_fn = lambda _, r: [
        OcrBox("回合4" if r == top else "准备就绪", r.x, r.y, r.w, r.h)
    ]
    assert not vision.purchase_phase_active(object(), frame, round_num=4)
    state = vision.read_state(None, frame, read_shop=False, controls_only=True)
    assert state.is_battle and not state.is_rest_phase
    assert state.theme == "closure"


@pytest.mark.parametrize("missing", ["plate", "tower", "gold", "icon", "counter", "solid"])
def test_closure_battle_requires_the_complete_banner(vision, missing):
    frame = _closure_countdown()
    if missing == "plate":
        frame[20:47, 481:518] = 24
    elif missing == "tower":
        frame[16:47, 775:802] = 24
    elif missing == "gold":
        frame[:58, 560:721] = 24
    elif missing == "icon":
        frame[12:45, 582:630] = 24
    elif missing == "counter":
        frame[15:41, 640:662] = 24
    elif missing == "solid":
        frame[:58, 560:721] = (0, 176, 245)
    assert not vision.read_state(None, frame, read_shop=False, controls_only=True).is_battle
