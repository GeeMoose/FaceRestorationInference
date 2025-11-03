from __future__ import annotations

from typing import Iterable, Tuple

import cv2
import numpy as np

from ..core import BoundingBox


def clamp_bbox(bbox: BoundingBox, width: int, height: int) -> BoundingBox:
    x1 = max(0.0, min(float(width - 1), bbox.x1))
    y1 = max(0.0, min(float(height - 1), bbox.y1))
    x2 = max(0.0, min(float(width), bbox.x2))
    y2 = max(0.0, min(float(height), bbox.y2))
    return BoundingBox(x1, y1, x2, y2)


def extract_roi(image: np.ndarray, bbox: BoundingBox, margin: float = 0.0) -> np.ndarray:
    width, height = image.shape[1], image.shape[0]
    w = bbox.width
    h = bbox.height
    cx = bbox.x1 + w / 2.0
    cy = bbox.y1 + h / 2.0
    mw = w * (1.0 + margin)
    mh = h * (1.0 + margin)
    x1 = max(0, int(round(cx - mw / 2.0)))
    y1 = max(0, int(round(cy - mh / 2.0)))
    x2 = min(width, int(round(cx + mw / 2.0)))
    y2 = min(height, int(round(cy + mh / 2.0)))
    return image[y1:y2, x1:x2]


def paste_roi(
    base_image: np.ndarray,
    roi: np.ndarray,
    bbox: BoundingBox,
    mask: np.ndarray | None = None,
    feather: int = 15,
) -> np.ndarray:
    result = base_image.copy()
    x1, y1, x2, y2 = map(int, bbox.as_tuple())
    h, w = y2 - y1, x2 - x1
    if h <= 0 or w <= 0:
        return result
    roi_resized = cv2.resize(roi, (w, h), interpolation=cv2.INTER_LINEAR)

    if mask is None:
        if feather > 0:
            mask = create_feather_mask((h, w), feather)
        else:
            mask = np.ones((h, w), dtype=np.float32)
    else:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        if mask.ndim == 3:
            mask = mask[..., 0]

    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
        mask = np.clip(mask, 0.0, 1.0)

    for c in range(result.shape[2]):
        result[y1:y2, x1:x2, c] = (
            mask * roi_resized[..., c] + (1.0 - mask) * result[y1:y2, x1:x2, c]
        )
    return result


def create_feather_mask(shape: Tuple[int, int], feather: int) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(mask, (feather, feather), (w - feather, h - feather), 1, -1)
    mask = cv2.GaussianBlur(mask, (feather | 1, feather | 1), 0)
    mask = np.clip(mask, 0.0, 1.0)
    return mask


def convert_color_space(image: np.ndarray, from_space: str, to_space: str) -> np.ndarray:
    if from_space == to_space:
        return image
    conversion_map: dict[Tuple[str, str], int] = {
        ("BGR", "RGB"): cv2.COLOR_BGR2RGB,
        ("RGB", "BGR"): cv2.COLOR_RGB2BGR,
    }
    key = (from_space.upper(), to_space.upper())
    if key not in conversion_map:
        raise ValueError(f"Unsupported color conversion {from_space}->{to_space}")
    return cv2.cvtColor(image, conversion_map[key])


def ensure_three_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3:
        raise ValueError("ensure_three_channel expects HxWxC image")
    if image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def normalize_points(points: Iterable[Tuple[float, float]]) -> np.ndarray:
    pts = np.array(list(points), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("normalize_points expects Nx2 array")
    return pts
