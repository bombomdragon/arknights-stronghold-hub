"""实机难例帧归档与离线回归管理（吸纳 ArkHarness samples/debug-captures 离线回归工作流）。

支持两种归档目录：
- `debug/hard_cases/`：实机异常暂停时自动留存的环形缓存（不随 Git 提交，最多保留 25 条）；
- `tests/regression_cases/`：经确认后提升为离线单元测试回归样本的脱敏目录（仅保存画面与结构化预期，不含本机绝对路径）。
"""
from __future__ import annotations

import datetime as _dt
import json
import re
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_MAA_ROOT = Path(__file__).resolve().parents[1]
_SAFE_TAG_RE = re.compile(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+")


def _sanitize_tag(tag: str) -> str:
    cleaned = _SAFE_TAG_RE.sub("_", str(tag or "case").strip()).strip("_")
    return (cleaned or "case")[:48]


def _default_dir(root: Path, *, permanent: bool) -> Path:
    if permanent:
        return root / "tests" / "regression_cases"
    return root / "debug" / "hard_cases"


def _prune_ring(base_dir: Path, max_cases: int) -> None:
    if max_cases <= 0 or not base_dir.exists():
        return
    dirs = sorted([p for p in base_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    while len(dirs) > max_cases:
        victim = dirs.pop(0)
        shutil.rmtree(victim, ignore_errors=True)


def archive_hard_case(
    *,
    root: Path | None = None,
    image: np.ndarray | None = None,
    image_path: str | Path | None = None,
    tag: str = "ocr_case",
    observed: dict[str, Any] | None = None,
    expected: dict[str, Any] | None = None,
    note: str = "",
    permanent: bool = False,
    max_cases: int = 25,
) -> dict[str, Any]:
    """将当前帧与 OCR 观测/预期脱敏归档，便于复现与写入离线单元测试。"""
    base_root = Path(root or _MAA_ROOT)
    target_root = _default_dir(base_root, permanent=permanent)
    target_root.mkdir(parents=True, exist_ok=True)

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
    case_id = f"{ts}_{_sanitize_tag(tag)}"
    case_dir = target_root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    has_image = False
    img_shape: list[int] | None = None
    dst_img = case_dir / "frame.png"

    if image is not None and isinstance(image, np.ndarray) and image.size > 0:
        if cv2.imwrite(str(dst_img), image):
            has_image = True
            img_shape = [int(x) for x in image.shape[:2]]
    else:
        src = Path(image_path) if image_path else (base_root / "debug" / "last_self_check.png")
        if src.exists() and src.is_file():
            shutil.copy2(src, dst_img)
            arr = cv2.imread(str(dst_img))
            has_image = True
            if arr is not None:
                img_shape = [int(x) for x in arr.shape[:2]]

    manifest = {
        "schema_version": 1,
        "case_id": case_id,
        "created_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "tag": _sanitize_tag(tag),
        "permanent": bool(permanent),
        "has_frame": has_image,
        "frame_file": "frame.png" if has_image else None,
        "image_hw": img_shape,
        "note": str(note or "").strip()[:400],
        "observed": observed if isinstance(observed, dict) else {},
        "expected": expected if isinstance(expected, dict) else {},
    }
    (case_dir / "case.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if not permanent:
        _prune_ring(target_root, max_cases=max_cases)

    try:
        rel_dir = str(case_dir.relative_to(base_root))
    except ValueError:
        rel_dir = case_dir.name

    return {
        "ok": True,
        "case_id": case_id,
        "relative_dir": rel_dir,
        "has_frame": has_image,
        "manifest": manifest,
    }


def list_regression_cases(*, root: Path | None = None, permanent: bool = True) -> list[dict[str, Any]]:
    base_root = Path(root or _MAA_ROOT)
    target_root = _default_dir(base_root, permanent=permanent)
    if not target_root.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(target_root.iterdir(), key=lambda x: x.name, reverse=True):
        meta = p / "case.json"
        if not meta.exists():
            continue
        try:
            doc = json.loads(meta.read_text(encoding="utf-8"))
            doc["relative_dir"] = str(p.relative_to(base_root))
            out.append(doc)
        except Exception:
            continue
    return out
