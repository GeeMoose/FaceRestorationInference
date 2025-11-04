from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from ...core import FrameEnhancerInputs, VisionFrame
from ...utils.image import ensure_three_channel
from ...inference.manager import get_inference_manager


def process_frame(inputs: FrameEnhancerInputs) -> VisionFrame:
    """Apply full-frame enhancement such as upscaling to the provided frame."""
    base_frame = inputs.frame
    if base_frame.data.size == 0:
        raise ValueError("Input frame is empty")

    image = ensure_three_channel(base_frame.data)

    inference_manager = get_inference_manager()
    pool = inference_manager.get_inference_pool(__name__, ["frame_enhancer"])
    model = pool.models["frame_enhancer"]

    enhanced = model.run(
        {"scale": inputs.model_scale, "size": inputs.model_size},
        {"image": image},
    )
    if enhanced is None:
        return base_frame.clone()

    enhanced = ensure_three_channel(enhanced)
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    return VisionFrame(enhanced, color_space=base_frame.color_space, name=base_frame.name)


class SimpleFrameEnhancerModel:
    """Placeholder frame enhancer performing basic upscale via bicubic interpolation."""

    def run(self, inputs_meta: Dict, inputs: Dict[str, np.ndarray]) -> np.ndarray | None:
        image = inputs.get("image")
        if image is None:
            return None
        image = ensure_three_channel(image)
        scale = int(inputs_meta.get("scale", 1)) if inputs_meta else 1
        scale = max(1, min(scale, 4))
        height, width = image.shape[:2]
        new_size = (width * scale, height * scale)
        return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)


__all__ = ["process_frame", "SimpleFrameEnhancerModel"]
