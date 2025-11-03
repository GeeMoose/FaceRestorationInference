from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np

from ..core import BoundingBox, VisionFrame
from ..utils.image import convert_color_space


@dataclass
class DetectionResult:
    bounding_boxes: List[BoundingBox]
    scores: List[float]
    landmarks_5: List[np.ndarray]


class MediapipeFaceDetector:
    def __init__(self, model_selection: int = 1, min_confidence: float = 0.5) -> None:
        self._model_selection = model_selection
        self._min_confidence = min_confidence
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=self._model_selection,
            min_detection_confidence=self._min_confidence,
        )

    def detect(self, frame: VisionFrame) -> DetectionResult:
        rgb = convert_color_space(frame.data, frame.color_space, "RGB")
        results = self._detector.process(rgb)
        if not results.detections:
            return DetectionResult([], [], [])
        bounding_boxes: List[BoundingBox] = []
        scores: List[float] = []
        landmarks_5: List[np.ndarray] = []
        height, width = frame.height, frame.width
        for detection in results.detections:
            score = float(detection.score[0])
            loc = detection.location_data
            relative_bbox = loc.relative_bounding_box
            x1 = max(0.0, relative_bbox.xmin * width)
            y1 = max(0.0, relative_bbox.ymin * height)
            w = max(0.0, relative_bbox.width * width)
            h = max(0.0, relative_bbox.height * height)
            bbox = BoundingBox(x1, y1, x1 + w, y1 + h)
            keypoints = self._extract_landmarks(loc, width, height)
            if keypoints is None:
                continue
            bounding_boxes.append(bbox)
            scores.append(score)
            landmarks_5.append(keypoints)
        return DetectionResult(bounding_boxes, scores, landmarks_5)

    @staticmethod
    def _extract_landmarks(location_data, width: int, height: int) -> np.ndarray | None:
        if not location_data.relative_keypoints:
            return None
        # Mediapipe returns six keypoints; we take a subset matching FaceFusion's 5-point layout.
        keypoint_indices: Tuple[int, ...] = (0, 1, 2, 3, 4)
        collected = []
        for index in keypoint_indices:
            if index >= len(location_data.relative_keypoints):
                return None
            kp = location_data.relative_keypoints[index]
            collected.append([kp.x * width, kp.y * height])
        return np.array(collected, dtype=np.float32)


_detector: MediapipeFaceDetector | None = None


def get_face_detector() -> MediapipeFaceDetector:
    global _detector
    if _detector is None:
        _detector = MediapipeFaceDetector()
    return _detector


def detect_faces(frame: VisionFrame) -> Tuple[List[BoundingBox], List[float], List[np.ndarray]]:
    detector = get_face_detector()
    result = detector.detect(frame)
    return result.bounding_boxes, result.scores, result.landmarks_5
