from __future__ import annotations

from typing import List, Sequence

from ..core import Face, VisionFrame
from ..face_detection.detector import detect_faces
from .face_analyser import create_faces


def get_many_faces(frames: Sequence[VisionFrame]) -> List[List[Face]]:
    all_faces: List[List[Face]] = []
    for vision_frame in frames:
        bounding_boxes, scores, landmarks = detect_faces(vision_frame)
        faces = create_faces(vision_frame, bounding_boxes, scores, landmarks)
        all_faces.append(faces)
    return all_faces


def select_faces(reference_frame: VisionFrame | None, target_frame: VisionFrame) -> List[Face]:
    target_faces = get_many_faces([target_frame])[0]
    if reference_frame is None:
        return target_faces
    reference_faces = get_many_faces([reference_frame])[0]
    if not reference_faces or not target_faces:
        return target_faces

    # Simple heuristic: match by nearest bounding box center.
    matched_faces: List[Face] = []
    for ref_face in reference_faces:
        ref_center = _bbox_center(ref_face.bounding_box)
        target = min(
            target_faces,
            key=lambda face: _distance(ref_center, _bbox_center(face.bounding_box)),
        )
        matched_faces.append(target)
    return matched_faces


def _bbox_center(bbox) -> tuple[float, float]:
    return bbox.x1 + bbox.width / 2.0, bbox.y1 + bbox.height / 2.0


def _distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5
