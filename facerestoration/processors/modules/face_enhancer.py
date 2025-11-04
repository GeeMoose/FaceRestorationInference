from __future__ import annotations

from typing import Dict, Iterable, Tuple

import cv2
import numpy as np

from ...core import FaceEnhancerInputs, VisionFrame
from ...face_analysis import select_faces
from ...utils.image import ensure_three_channel, extract_roi, paste_roi
from ...inference.manager import get_inference_manager


_DEFAULT_FACE_MARGIN = 0.15
_DEFAULT_FEATHER = 25


def process_frame(inputs: FaceEnhancerInputs) -> VisionFrame:
    """Enhance faces inside the target frame following the FaceFusion-style flow."""
    target_frame = inputs.target_frame
    if target_frame.data.size == 0:
        raise ValueError("Target frame is empty")

    working_frame = target_frame.clone()
    working_image = ensure_three_channel(working_frame.data)

    faces = select_faces(inputs.reference_frame, target_frame)
    if not faces:
        return working_frame

    inference_manager = get_inference_manager()
    pool = inference_manager.get_inference_pool(__name__, ["face_enhancer"])
    model = pool.models["face_enhancer"]

    for face in faces:
        bbox = face.bounding_box
        roi = extract_roi(working_image, bbox, margin=_DEFAULT_FACE_MARGIN)
        if roi.size == 0:
            continue

        prepared = _prepare_face(roi, inputs.model_size)
        enhanced = model.run(
            {"face": face},
            {"image": prepared, "weight": inputs.face_enhancer_weight},
        )
        if enhanced is None:
            continue

        restored_roi = _restore_face(enhanced, roi.shape[:2])
        working_image = paste_roi(
            working_image,
            restored_roi,
            bbox,
            mask=None,
            feather=_DEFAULT_FEATHER,
        )

    working_frame.data[:] = working_image
    return working_frame


def _prepare_face(roi: np.ndarray, model_size: Tuple[int, int]) -> np.ndarray:
    face_image = ensure_three_channel(roi)
    width, height = model_size
    resized = cv2.resize(face_image, (width, height), interpolation=cv2.INTER_CUBIC)
    return resized


def _restore_face(enhanced: np.ndarray, original_shape: Tuple[int, int]) -> np.ndarray:
    height, width = original_shape
    restored = cv2.resize(enhanced, (width, height), interpolation=cv2.INTER_CUBIC)
    restored = np.clip(restored, 0, 255).astype(np.uint8)
    return restored


class SimpleFaceEnhancerModel:
    """Placeholder face enhancer model blending bilateral filtering for smoothing."""

    def run(self, _inputs_meta: Dict, inputs: Dict[str, np.ndarray | float]) -> np.ndarray | None:
        image = inputs.get("image")
        if image is None:
            return None
        weight = float(inputs.get("weight", 0.5))
        image = ensure_three_channel(image)
        filtered = cv2.bilateralFilter(image, 9, 75, 75)
        alpha = np.clip(weight, 0.0, 1.0)
        blended = cv2.addWeighted(image, 1.0 + alpha, filtered, -alpha, 0)
        return np.clip(blended, 0, 255).astype(np.uint8)


__all__ = ["process_frame", "SimpleFaceEnhancerModel"]
