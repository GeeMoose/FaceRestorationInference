from __future__ import annotations

from typing import Iterable, List

import numpy as np

from ..core import BoundingBox, Face, VisionFrame
from ..utils.image import clamp_bbox


def create_faces(
    vision_frame: VisionFrame,
    bounding_boxes: Iterable[BoundingBox],
    scores: Iterable[float],
    landmarks_5: Iterable[np.ndarray],
) -> List[Face]:
    faces: List[Face] = []
    for bbox, score, lm in zip(bounding_boxes, scores, landmarks_5):
        clamped_bbox = clamp_bbox(bbox, vision_frame.width, vision_frame.height)
        face = Face(clamped_bbox, float(score))
        face.add_landmarks("5/68", np.asarray(lm, dtype=np.float32))
        faces.append(face)
    return faces
