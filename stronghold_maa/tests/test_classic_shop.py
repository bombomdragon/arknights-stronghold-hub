"""经典主题商店的交易核验。合成图仅绘制识别所需的几何特征。"""
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

MAA_ROOT = Path(__file__).resolve().parents[1]
if str(MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(MAA_ROOT))

from agent import classic_shop
from agent.geometry import StrongholdGeometry
from agent.onnx_brain import resolve_data_dir
from agent.vision import OcrBox, ShopSlotReading, StrongholdVision


@pytest.fixture
def vision():
    data = resolve_data_dir()
    return StrongholdVision(StrongholdGeometry(data, roi_config_path=None), data)


def _shop():
    frame = np.full((720, 1280, 3), 33, np.uint8)
    cv2.rectangle(frame, (1100, 519), (1274, 713), (153, 174, 31), 2)
    for cx in (62, 204, 366, 528, 690, 852, 1014):
        frame[527:539, cx - 3:cx + 3] = (0, 206, 250)
        frame[676:692, cx - 20:cx + 20] = 200
    return frame


def test_price_row_preserves_physical_slots_and_rejects_conflicts(vision):
    img = _shop()
    cards = [vision.geo.shop_card_rect(i, 1280, 720) for i in range(6)]
    pitch = classic_shop.TAG_PITCH

    def prices(strip, roi):
        assert strip.shape == (66, 7 * pitch, 3)
        assert all(patch.max() >= 200 for patch in np.hsplit(strip, 7))
        return [OcrBox(text, int((i + 0.5) * pitch) - 12, 11, 24, 43)
                for i, text in enumerate(("12", "1", "3", "2", "2", "9", "1"))] + [
            OcrBox("3", pitch * 2, 10, pitch + 1, 40),
            OcrBox("1", pitch * 3 + 51, 11, 24, 43),
            OcrBox("0", pitch * 4 + 51, 11, 24, 43, 0.67),
        ]

    vision._custom_ocr_fn = Mock(side_effect=prices)
    strip = classic_shop.tag_strip(img, cards, 62, 720, 20 / 27)
    result = vision._classic_prices(object(), strip)
    assert result == {-1: 12, 0: 1, 1: 3, 3: 2, 5: 1}
    assert vision._custom_ocr_fn.call_count == 1


def test_promo_requires_three_zero_rings_and_no_left_prices():
    pitch = classic_shop.TAG_PITCH
    strip = np.zeros((66, 7 * pitch, 3), np.uint8)
    for i in (4, 5, 6):
        assert not classic_shop.free_pick(strip)
        cv2.ellipse(strip, (i * pitch + pitch // 2, 33), (15, 17), 0, 0, 360, (191, 247, 35), 3)
    assert classic_shop.free_pick(strip)
    strip[10:50, 3 * pitch + 60:3 * pitch + 64] = 255
    assert not classic_shop.free_pick(strip)


@pytest.mark.parametrize("split", [False, True])
def test_deploy_count_does_not_borrow_refresh_icon_on_next_row(vision, split):
    frame = _shop()
    geo = vision.geo

    def ocr(image, rect):
        if rect == geo.roi_top_banner(1280, 720):
            return [OcrBox("回合7休息一下", 550, 10, 160, 22)]
        if rect == geo.roi_right_controls(1280, 720, 1.0):
            # 实机 OCR 顺序，刷新图标紧跟在漏读数字的标签后面。
            label = [OcrBox("剩余可放置角色：", 1108, 380, 135, 21)]
            if split:
                label = [OcrBox("剩余可放置", 1108, 380, 90, 21),
                         OcrBox("角色：", 1198, 380, 45, 21)]
            row = label + [OcrBox("2", 1135, 446, 29, 25), OcrBox("刷新", 1194, 446, 46, 26)]
            return row + [OcrBox("0", 1252, 380, 16, 21)] if split else row
        if rect.x >= 1238 and 374 <= rect.y <= 380:
            return [OcrBox("O", 1252, 380, 16, 21)]
        return []

    vision._custom_ocr_fn = ocr
    assert vision.read_state(object(), frame, controls_only=True).remaining_deploy == 0


@pytest.mark.parametrize("word", ["确认购买", "无法购买", "确认出售"])
def test_classic_purchase_requires_exact_text_in_original_slot(vision, word):
    frame = _shop()
    frame[667:705, 775:929] = (126, 160, 20)
    frame[675:691, 820:886:4] = 245
    card = ShopSlotReading(4, "镜匠", "operator")
    vision._custom_ocr_fn = lambda *_: [OcrBox(word, 810, 673, 80, 20)]
    point = vision.purchase_confirm_point(object(), frame, card)
    if word == "确认购买":
        assert abs(point.x - 852) <= 2 and abs(point.y - 683) <= 2
    else:
        assert point is None
    assert vision.purchase_confirm_point(object(), frame, ShopSlotReading(3, "地灵", "operator")) is None
    assert vision.purchase_confirm_point(None, frame, card) is None


def test_sold_requires_watermark_and_previous_stock(vision):
    before = _shop()
    after = before.copy()
    after[522:711, 612:768] = 32
    card = ShopSlotReading(3, "地灵", "operator")
    assert not vision.purchase_card_vacated(before, after, card)
    after[610:619, 658:723:5] = 95
    assert vision.purchase_card_vacated(before, after, card)
    assert not vision.purchase_card_vacated(after, after, card)
    assert not vision.purchase_card_vacated(before, after, ShopSlotReading(5, "地灵", "operator"))
    after[526:539, 686:692] = 210
    assert not vision.purchase_card_vacated(before, after, card)


def test_gold_ring_rejects_six_nine_and_two_digit_amount(vision):
    frame = _shop()
    gold = (0, 194, 255)
    rect = vision.geo.roi_money_box(1280, 720)
    crop = vision._crop_rect(frame, rect)
    vision._custom_ocr_fn = Mock(return_value=[OcrBox("9", 1192, 520, 14, 16)])
    crop[:] = 15
    cv2.ellipse(crop, (18, 15), (7, 8), 0, 0, 360, gold, 1)
    assert vision.read_money(object(), frame) == 0
    crop[8:22, 3:5] = gold
    assert not classic_shop.is_zero_balance(crop)
    for cy in (12, 18):
        crop[:] = 15
        cv2.circle(crop, (18, cy), 5, gold, 1)
        crop[8:23, 13 if cy == 18 else 23] = gold
        assert not classic_shop.is_zero_balance(crop)


def test_classic_promo_without_names_does_not_fall_into_normal_shop(vision):
    """晋升三选一漏扫卡名时只保留 3–5 号 0 金兜底槽，不得落入普通 6 槽逻辑污染左三空槽。"""
    frame = np.full((720, 1280, 3), 33, np.uint8)
    cv2.rectangle(frame, (1100, 519), (1274, 713), (153, 174, 31), 2)
    geo = vision.geo
    for slot in (0, 1, 2):
        r = geo.shop_card_rect(slot, 1280, 720, 1.0, theme="terminal")
        frame[r.y:r.y + r.h, r.x:r.x + r.w] = 180

    reocr_calls = 0
    top_roi = geo.roi_top_banner(1280, 720)
    ready_roi = geo.roi_ready_button(1280, 720)
    collapse_roi = geo.roi_collapse_label(1280, 720)
    strip_roi = geo.roi_shop_strip(1280, 720)
    controls_roi = geo.roi_right_controls(1280, 720, 1.0)
    money_roi = geo.roi_money_box(1280, 720, 1.0)
    hp_roi = geo.roi_hp_box(1280, 720)

    def ocr(image, rect):
        nonlocal reocr_calls
        if rect == top_roi:
            return [OcrBox("回合5休息一下", 550, 10, 160, 22)]
        if rect == ready_roi:
            return [OcrBox("请选择奖励", 1140, 90, 100, 26)]
        if rect == collapse_roi:
            return [OcrBox("收起", 1150, 660, 60, 22)]
        if rect in (strip_roi, controls_roi, money_roi, hp_roi):
            return []
        reocr_calls += 1
        return [OcrBox("折桠", rect.x + 8, rect.y + 4, 40, 18, 0.95)]

    vision._custom_ocr_fn = ocr
    st = vision.read_state(object(), frame)
    assert st.in_promo_pick is True
    assert reocr_calls == 0
    assert set(st.shop_cards) == {3, 4, 5}
    assert all(card.price == 0 for card in st.shop_cards.values())
    assert st.uncertain_shop_slots == [3, 4, 5]
    assert not ({0, 1, 2} & set(st.shop_slot_visuals))


@pytest.mark.parametrize("lv_boxes, expected", [
    ([], 4),
    ([OcrBox("IV", 50, 585, 28, 22)], 4),
    ([OcrBox("V", 52, 585, 22, 22)], 4),
    ([OcrBox("VI", 48, 585, 30, 22)], 5),
])
def test_classic_upgrade_pending_respects_capacity_floor(vision, lv_boxes, expected):
    """确认升级时先折算下一级再套用槽位下界，避免 6 槽经典店漏字/错字被扣成 3 本。"""
    frame = _shop()
    geo = vision.geo
    top_roi = geo.roi_top_banner(1280, 720)
    ready_roi = geo.roi_ready_button(1280, 720)
    collapse_roi = geo.roi_collapse_label(1280, 720)
    strip_roi = geo.roi_shop_strip(1280, 720)
    controls_roi = geo.roi_right_controls(1280, 720, 1.0)

    def ocr(image, rect):
        if rect == top_roi:
            return [OcrBox("回合6休息一下", 550, 10, 160, 22)]
        if rect == ready_roi:
            return [OcrBox("准备就绪", 1140, 90, 100, 26)]
        if rect == collapse_roi:
            return [OcrBox("收起", 1150, 660, 60, 22)]
        if rect == strip_roi:
            return [OcrBox("LEVEL", 42, 560, 40, 16), OcrBox("确认升级", 22, 675, 80, 20)]
        if rect == controls_roi:
            return []
        return list(lv_boxes)

    vision._custom_ocr_fn = ocr
    st = vision.read_state(object(), frame, controls_only=True)
    assert st.upgrade_pending is True
    assert st.shop_capacity == 6
    assert st.level == expected


def test_classic_sold_and_upgrade_slots_never_become_buyable_cards(vision):
    """经典主题 5 槽商店：升级卡槽 0 与已售 [NO INFO] 槽 3 均不得入账为可买卡，未落框文本按最近有效槽落位。"""
    frame = _shop()
    # 槽 3 改为已售罄 [NO INFO] 空槽
    frame[522:711, 612:768] = 32
    frame[610:619, 658:723:5] = 95
    geo = vision.geo
    top_roi = geo.roi_top_banner(1280, 720)
    ready_roi = geo.roi_ready_button(1280, 720)
    collapse_roi = geo.roi_collapse_label(1280, 720)
    strip_roi = geo.roi_shop_strip(1280, 720)

    def ocr(image, rect):
        if rect == top_roi:
            return [OcrBox("回合3休息一下", 550, 10, 160, 22)]
        if rect == ready_roi:
            return [OcrBox("准备就绪", 1140, 90, 100, 26)]
        if rect == collapse_roi:
            return [OcrBox("收起", 1150, 660, 60, 22)]
        if rect == strip_roi:
            return [
                OcrBox("LEVEL", 184, 560, 40, 16),
                OcrBox("升级", 184, 675, 40, 20),
                OcrBox("耶拉", 184, 676, 40, 16, 0.92),  # 落于升级卡槽 0 的误识别噪声
                OcrBox("地灵", 670, 676, 40, 16, 0.92),  # 落于已售空槽 3 的误识别噪声
                OcrBox("折桠", 832, 498, 40, 16, 0.92),  # 略高于卡框的未落框文本，靠近槽 4
                OcrBox("镜匠", 994, 676, 40, 16, 0.95),  # 正常在售槽 5
            ]
        return []

    vision._custom_ocr_fn = ocr
    st = vision.read_state(object(), frame)
    assert st.shop_capacity == 5
    assert 0 not in st.shop_cards and 0 not in st.uncertain_shop_slots
    assert 3 not in st.shop_cards and 3 not in st.uncertain_shop_slots
    assert st.shop_cards[4].name == "折桠"
    assert st.shop_cards[5].name == "镜匠"


def test_unmapped_name_in_sold_column_cannot_move_to_a_neighbour(vision):
    """即使 OCR 纵坐标越界，售罄列的字也不能变成旁边在售的干员。"""
    frame = _shop()
    frame[522:711, 612:768] = 32
    frame[610:619, 658:723:5] = 95
    geo = vision.geo
    boxes = {
        geo.roi_top_banner(1280, 720): [OcrBox("回合3休息一下", 550, 10, 160, 22)],
        geo.roi_ready_button(1280, 720): [OcrBox("准备就绪", 1140, 90, 100, 26)],
        geo.roi_collapse_label(1280, 720): [OcrBox("收起", 1150, 660, 60, 22)],
        geo.roi_shop_strip(1280, 720): [
            OcrBox("LEVEL", 184, 560, 40, 16), OcrBox("升级", 184, 675, 40, 20),
            OcrBox("地灵", 670, 498, 40, 16), OcrBox("镜匠", 994, 676, 40, 16),
        ],
    }
    vision._custom_ocr_fn = lambda image, rect: boxes.get(rect, [])
    st = vision.read_state(object(), frame)
    assert {slot: card.name for slot, card in st.shop_cards.items()} == {5: "镜匠"}


@pytest.mark.parametrize("k,left", [(0.9, 1117), (1.0, 1100)])
def test_classic_free_prices_block_only_normal_purchases(vision, k, left):
    frame = np.full((720, 1280, 3), 24, np.uint8)
    cv2.rectangle(frame, (left, 519), (1274, 713), (153, 174, 31), 2)
    geo = vision.geo
    top = geo.roi_top_banner(1280, 720)
    vision._custom_ocr_fn = lambda _, r: [
        OcrBox("回合5休整" if r == top else "准备就绪", r.x, r.y, r.w, r.h)
    ]
    y = round(720 - 253 * geo.base_scale(1280, 720) * k / 0.9)
    for slot in (3, 4, 5):
        assert vision.purchase_phase_active(object(), frame, round_num=5)
        x = geo.shop_card_rect(slot, 1280, 720, k).center.x
        cv2.ellipse(frame, (x, y), (4, 5), 0, 0, 360, (191, 247, 35), 1)
    assert not vision.purchase_phase_active(object(), frame, round_num=5)
    assert vision.purchase_phase_active(object(), frame, round_num=5, promo=True)
