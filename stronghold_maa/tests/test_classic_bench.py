"""经典主题沙漠地图的整备区木纹与干员占位。"""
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
from agent.vision import StrongholdVision


@pytest.mark.parametrize("w,h", [(960, 540), (1280, 720), (1920, 1080)])
def test_wood_grain_does_not_mask_a_new_unit(w, h):
    data = resolve_data_dir()
    geo = StrongholdGeometry(data, roi_config_path=None)
    vision = StrongholdVision(geo, data)
    image = np.full((h, w, 3), (112, 183, 235), np.uint8)

    # 横纹与靠近边缘的竖接缝可同时存在，单看梯度总量会误报这三格。
    for slot in (4, 7, 9):
        r = geo.bench_slot_rect(slot, w, h)
        cell = image[r.y:r.y + r.h, r.x:r.x + r.w]
        cell[::max(3, round(r.h * 0.12))] = (45, 84, 127)
        seam = round(r.w * 0.19)
        cell[:, seam:seam + 2] = (45, 84, 127)
    assert vision.detect_occupied_bench_slots(image) == []
    assert vision.detect_occupied_equip_slots(image) == []

    before = image.copy()
    for slot in (9, 4):
        r = geo.bench_slot_rect(slot, w, h)
        cell = image[r.y:r.y + r.h, r.x:r.x + r.w]
        cv2.circle(cell, (r.w // 2, r.h // 3), r.h // 4, (20, 35, 42), -1)
        cell[r.h // 2:r.h * 4 // 5, r.w // 3:r.w * 2 // 3] = (25, 30, 35)
        cell[r.h // 4:r.h * 2 // 5, r.w // 3:r.w * 2 // 3] = (195, 210, 245)
        assert vision.find_hand_change_slot(before, image) == (
            slot, geo.bench_slot_point(slot, w, h, shop_expanded=True),
        )
        before = image.copy()
    assert vision.detect_occupied_bench_slots(image) == [9, 4]
    assert [s.slot for s in vision.scan_bench_slots(image) if s.occupied] == [4, 9]
