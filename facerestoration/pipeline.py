from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .core import FaceEnhancerInputs, FrameEnhancerInputs, VisionFrame
from .processors.modules.face_enhancer import process_frame as process_face_frame
from .processors.modules.frame_enhancer import process_frame as process_full_frame


@dataclass
class FaceRestorationConfig:
    face_enhancer_weight: float = 0.5
    face_model_size: Tuple[int, int] = (512, 512)
    enable_face_enhancer: bool = True

    frame_model_scale: int = 1
    frame_model_size: Tuple[int, int, int] = (128, 128, 3)
    enable_frame_enhancer: bool = False


class FaceRestorationPipeline:
    """High-level pipeline aligning with FaceFusion-style face enhancement flow."""

    def __init__(self, config: FaceRestorationConfig | None = None) -> None:
        self.config = config or FaceRestorationConfig()

    def __call__(
        self,
        target_frame: VisionFrame,
        reference_frame: VisionFrame | None = None,
    ) -> VisionFrame:
        return self.run(target_frame, reference_frame)

    def run(
        self,
        target_frame: VisionFrame,
        reference_frame: VisionFrame | None = None,
    ) -> VisionFrame:
        if target_frame.data.size == 0:
            raise ValueError("Target frame is empty")

        result_frame = target_frame.clone()

        if self.config.enable_face_enhancer:
            face_inputs = FaceEnhancerInputs(
                reference_frame=reference_frame,
                target_frame=result_frame,
                face_enhancer_weight=self.config.face_enhancer_weight,
                model_size=self.config.face_model_size,
            )
            result_frame = process_face_frame(face_inputs)

        if self.config.enable_frame_enhancer and self.config.frame_model_scale > 1:
            frame_inputs = FrameEnhancerInputs(
                frame=result_frame,
                model_scale=self.config.frame_model_scale,
                model_size=self.config.frame_model_size,
            )
            result_frame = process_full_frame(frame_inputs)

        return result_frame


__all__ = ["FaceRestorationPipeline", "FaceRestorationConfig"]
