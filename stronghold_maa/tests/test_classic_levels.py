"""经典主题的升级牌和右对齐商店。合成帧不依赖模拟器或外部样图。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent import classic_shop
from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, StrongholdVision


ROMAN = ("I", "II", "III", "IV", "V", "VI")
SLOTS = (4, 5, 5, 6, 6, 6)
NAMES = ("角峰", "源石溶剂", "坚守盾牌", "地灵", "镜匠", "地灵")
TEAL = (153, 174, 31)


def _draw_numeral(image, ux, roman, scale):
    # 1080p / 90% 的灰底等级窗。V 的两条斜笔在底部相交。
    window = np.full((68, 102, 3), 55, np.uint8)
    widths = [12 if letter == "I" else 48 for letter in roman]
    x = (102 - sum(widths) - 10 * (len(roman) - 1)) // 2
    for letter, width in zip(roman, widths):
        if letter == "I":
            window[10:58, x:x + width] = 165
        else:
            v = np.array([(0, 0), (12, 0), (24, 33), (35, 0), (47, 0), (30, 47), (17, 47)])
            cv2.fillPoly(window, [v + (x, 10)], (165, 165, 165))
        x += width + 10
    patch = cv2.resize(window, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = patch.shape[:2]
    y = image.shape[0] - round(190 * scale)
    image[y:y + height, ux - width // 2:ux - width // 2 + width] = patch


def _shop(level, k, *, numeral=True, anchor=True):
    # 独立给定两套实测位置，避免用待测的 shop_card_rect 生成预期结果。
    if k == 1.0:
        w, h, scale = 1280, 720, 0.74
        centers = (204, 366, 528, 690, 852, 1014)
        upgrades = {4: 386, 5: 224, 6: 62}
        panel = (1100, 519), (1274, 713)
    else:
        w, h, scale = 1920, 1080, 1.0
        centers = (467, 686, 904, 1123, 1341, 1560)
        upgrades = {4: 713, 5: 495, 6: 276}
        panel = (1676, 808), (1911, 1071)
    count = SLOTS[level - 1]
    first, ux = 6 - count, upgrades[count]
    image = np.full((h, w, 3), 35, np.uint8)
    cv2.rectangle(image, *panel, TEAL, 2)
    y = h - round(266 * scale)
    image[y:h - 10, ux - round(75 * scale):ux + round(75 * scale)] = 82
    if numeral:
        _draw_numeral(image, ux, ROMAN[level - 1], scale)
    labels = []
    if anchor:
        labels.append(OcrBox("LEVEL", ux - 20, h - round(200 * scale), 40, 12))
    else:
        labels.append(OcrBox(ROMAN[level - 1], ux - 12, h - round(170 * scale), 24, 22))
    for slot in range(first, 6):
        cx = centers[slot]
        half = round(104 * scale)
        cv2.rectangle(image, (cx - half, y), (cx + half, h - 10), TEAL, 2)
        labels.append(OcrBox(NAMES[slot], cx - 42, h - round(58 * scale), 60, 16))

    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)

    def ocr(frame, rect):
        if frame.shape != image.shape:
            return []
        if rect == geo.roi_top_banner(w, h):
            return [OcrBox("回合 8 休息一下", w // 2 - 80, 12, 160, 22)]
        if rect == geo.roi_collapse_label(w, h):
            return [OcrBox("收起", w - 110, h - 54, 44, 22)]
        if rect == geo.roi_shop_strip(w, h):
            # 缺锚点时，首张商品同时漏字，必须按实际等级决定哪些槽值得重读。
            return labels if anchor else labels[:1] + labels[2:]
        if not anchor and rect.y > h * 0.9 and rect.x <= centers[first] < rect.x + rect.w:
            return [labels[1]]
        return []

    vision = StrongholdVision(geo, data, ocr_fn=ocr)
    assert classic_shop.panel_scale(image, geo) == k
    if numeral:
        assert classic_shop.read_level(image, ux, h, scale) == level
    # 刻意传入相反缩放，验证实测面板对实际读卡流程生效。
    state = vision.read_state(object(), image, k=0.9 if k == 1.0 else 1.0)
    assert state.theme == "terminal" and state.shop_expanded and not state.in_promo_pick
    assert state.level == level
    if anchor:
        assert state.shop_capacity == count
    expected = {s: NAMES[s] for s in range(first, 6)}
    assert {s: card.name for s, card in state.shop_cards.items()} == expected
    assert state.shop_slot_visuals.keys() == expected.keys()
    assert not state.uncertain_shop_slots
    for slot, card in state.shop_cards.items():
        x, _, width, _ = card.norm_rect
        assert (x + width / 2) * w == pytest.approx(centers[slot], abs=2)
        assert x * w > ux


@pytest.mark.parametrize("k", [0.9, 1.0])
@pytest.mark.parametrize("level", range(1, 7), ids=ROMAN)
def test_classic_level_glyph_and_right_aligned_cards(level, k):
    _shop(level, k)


@pytest.mark.parametrize("level", [1, 2, 4])
def test_missing_numeral_uses_lower_bound_for_visible_slots(level):
    _shop(level, 1.0, numeral=False)


@pytest.mark.parametrize("level", [2, 4])
def test_missing_upgrade_anchor_still_rereads_first_card(level):
    _shop(level, 1.0, anchor=False)


def test_16_10_shop_distinguishes_full_height_from_letterbox():
    geo = StrongholdGeometry(resolve_data_dir(), roi_config_path=None)
    shop = np.full((1080, 1920, 3), 48, np.uint8)
    cv2.rectangle(shop, (1676, 808), (1911, 1071), TEAL, 2)
    for top, viewport in [(120, (0, 0, 1920, 1200)), (60, (0, 60, 1920, 1080))]:
        image = np.zeros((1200, 1920, 3), np.uint8)
        image[top:top + 1080] = shop
        assert geo.update_viewport_from_image(image) == viewport
        assert classic_shop.panel_scale(image, geo) == 0.9
        assert geo.shop_card_rect(0, 1920, 1200, 0.9).y == top + 814
