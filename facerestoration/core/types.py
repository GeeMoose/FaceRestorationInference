from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class VisionFrame:
    """Container for image frames used across the pipeline."""

    data: np.ndarray
    color_space: str = "BGR"
    name: Optional[str] = None

    def __post_init__(self) -> None:
        if self.data.ndim != 3 or self.data.shape[2] not in (1, 3, 4):
            raise ValueError("VisionFrame expects an HxWxC image array")
        if self.data.dtype != np.uint8:
            raise ValueError("VisionFrame expects uint8 image data")

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def channels(self) -> int:
        return int(self.data.shape[2])

    def clone(self) -> "VisionFrame":
        return VisionFrame(self.data.copy(), color_space=self.color_space, name=self.name)


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class Face:
    bounding_box: BoundingBox
    score: float
    landmark_set: Dict[str, np.ndarray] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None

    def add_landmarks(self, key: str, landmarks: np.ndarray) -> None:
        self.landmark_set[key] = landmarks


@dataclass
class FaceEnhancerInputs:
    reference_frame: Optional[VisionFrame]
    target_frame: VisionFrame
    face_enhancer_weight: float = 0.5
    model_size: Tuple[int, int] = (512, 512)


@dataclass
class FrameEnhancerInputs:
    frame: VisionFrame
    model_scale: int = 2
    model_size: Tuple[int, int, int] = (128, 128, 3)
