"""经典主题（terminal）的企鹅面板、升级牌、价签与售罄标记。"""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .geometry import PixelRect, StrongholdGeometry


def panel_scale(image: np.ndarray, geo: StrongholdGeometry, *, full_frame: bool = False) -> float | None:
    """用右下角青色细框的三条边区分 90% 和 100% UI。纯色块和其他皮肤不命中。"""
    if image.ndim != 3 or image.shape[2] < 3:
        return None
    h, w = image.shape[:2]
    x, y, vw, vh = (0, 0, w, h) if full_frame else geo.resolve_viewport(w, h)
    side = round(300 * geo.base_scale(vw, vh))
    if side < 64 or side > min(vw, vh):
        return None
    corner = image[y + vh - side:y + vh, x + vw - side:x + vw, :3]
    b, g, r = cv2.split(cv2.resize(corner, (300, 300)).astype(np.int16))
    teal = (g > r + 18) & (b > r + 15) & (g > b - 10) & (g > 60)
    columns = teal[83:235].mean(axis=0)
    if (columns[285:297].max() < 0.75 or teal[264:295, 90:247].mean(axis=1).max() < 0.75
            or teal[82:220, 90:247].mean() > 0.25):
        return None
    large = columns[24:35].max() >= 0.75
    small = columns[51:61].max() >= 0.75
    if large == small:
        return None
    return 1.0 if large else 0.9


def read_level(image: np.ndarray, ux: int, bottom: int, scale: float) -> int | None:
    """仅在 LEVEL 下方匹配居中的 I 和 V。确认升级时这里显示的是下一级。"""
    left, right = round(ux - 51 * scale), round(ux + 51 * scale)
    y1, y2 = round(bottom - 190 * scale), round(bottom - 122 * scale)
    if not (0 <= left < right <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
        return None
    gray = cv2.cvtColor(image[y1:y2, left:right], cv2.COLOR_BGR2GRAY)
    glyph = cv2.resize(gray, (102, 68))
    if np.ptp(glyph) < 55:
        return None
    _, ink = cv2.threshold(glyph, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = sorted(cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 50)
    if not 1 <= len(parts) <= 3:
        return None
    right_edge = parts[-1][0] + parts[-1][2]
    if abs((parts[0][0] + right_edge) / 2 - 51) > 6:
        return None
    roman = ""
    for x, y, width, height in parts:
        if not 42 <= height <= 52 or not 6 <= y <= 15:
            return None
        mask = ink[y:y + height, x:x + width] > 0
        if 9 <= width <= 14 and mask.mean() >= 0.85:
            roman += "I"
        elif (42 <= width <= 52 and 0.32 <= mask.mean() <= 0.68
              and mask[:10, 19:24].mean() < 0.1 and mask[-10:, 19:24].mean() > 0.85):
            roman += "V"
        else:
            return None
    return {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}.get(roman)


def is_zero_balance(crop: np.ndarray) -> bool:
    """单个 0 是空心金环。排除币框、两位数以及 6/8/9 的小孔。"""
    h, w = crop.shape[:2]
    if w < 30 or h < 14:
        return False
    mask = cv2.inRange(crop, (0, 108, 180), (145, 255, 255))
    return _single_zero(mask, 0.25)


def _single_zero(mask: np.ndarray, center: float) -> bool:
    h, w = mask.shape
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    digits = []
    for i, contour in enumerate(contours):
        x, y, cw, ch = cv2.boundingRect(contour)
        if (tree[0, i, 3] < 0 and 0.35 * h <= ch <= 0.75 * h
                and 0 < y and y + ch < h and x + cw < w):
            digits.append((i, x, y, cw, ch))
    if len(digits) != 1:
        return False
    i, x, outer_y, cw, ch = digits[0]
    child = tree[0, i, 2]
    if (abs((x + cw / 2) / w - center) > 0.05 or not 0.73 <= cw / ch <= 1.02
            or child < 0 or tree[0, child, 0] >= 0):
        return False
    _, inner_y, _, inner_h = cv2.boundingRect(contours[child])
    return (inner_h >= 0.73 * ch and abs(inner_y + inner_h / 2 - outer_y - ch / 2) < 0.1 * ch
            and cv2.contourArea(contours[child]) > 0.50 * cv2.contourArea(contours[i]))


TAG_PITCH = 124


def free_pick(strip: np.ndarray) -> bool:
    """无标题晋升三选一的右三张都是青色 0 金。单张打折卡和左侧有货时不成立。"""
    if strip[:, TAG_PITCH:4 * TAG_PITCH].any():
        return False
    for patch in np.hsplit(strip[:, 4 * TAG_PITCH:], 3):
        b, g, r = cv2.split(patch.astype(np.int16))
        mask = (b > r + 55) & (g > r + 65) & (g > 150)
        if not _single_zero(mask.astype(np.uint8), 0.5):
            return False
    return True


def tag_strip(image: np.ndarray, cards: list[PixelRect], ux: int | None,
              bottom: int, scale: float) -> np.ndarray:
    """发灰或冻结的卡仍有价签。隔开数字后批量 OCR，左起为升级费、0～5 号槽。"""
    strip = np.zeros((66, 7 * TAG_PITCH, 3), np.uint8)
    centers = [ux] + [r.center.x for r in cards]
    for index, cx in enumerate(centers):
        if cx is None or (index and ux is not None and cx <= ux + 65 * scale):
            continue
        radius = 11 if index else 16
        cy = bottom - (254 if index else 253) * scale
        x1, x2 = round(cx - radius * scale), round(cx + radius * scale)
        y1, y2 = round(cy - 12 * scale), round(cy + 12 * scale)
        if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
            continue
        patch = image[y1:y2, x1:x2]
        # 空槽的斜纹与纯色遮罩不得送入识别器。
        if patch.max() < 135 or np.ptp(patch.max(axis=2)) < 70:
            continue
        center = index * TAG_PITCH + TAG_PITCH // 2
        strip[9:57, center - 2 * radius:center + 2 * radius] = cv2.resize(
            patch, (4 * radius, 48), interpolation=cv2.INTER_CUBIC,
        )
    return strip


def is_empty(tile: np.ndarray) -> bool:
    """116×144 标准卡框。空槽应有居中的 [NO INFO] 细字，且没有价签、头像和卡名。"""
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    if (gray[:17, 44:72].max() >= 135 or gray[101:133, 10:106].max() >= 78
            or gray[18:58, 10:106].max() >= 105):
        return False
    label = gray[58:84, 24:92]
    ink = label > float(np.median(label)) + 24
    x, y, w, h = cv2.boundingRect(ink.astype(np.uint8))
    return bool(39 <= w <= 54 and 5 <= h <= 11 and abs(x + w / 2 - 34) <= 5
                and abs(y + h / 2 - 13) <= 4 and 32 <= ink.sum() <= 175
                and all(part.any() for part in np.array_split(ink[:, x:x+w], 4, axis=1)))
