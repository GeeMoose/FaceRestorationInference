from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


class InferenceModel:
    """Base interface for inference models."""

    def run(self, _inputs_meta, inputs):
        raise NotImplementedError


@dataclass
class InferencePool:
    models: Dict[str, InferenceModel] = field(default_factory=dict)


class InferenceManager:
    """Simple registry mimicking FaceFusion's inference pool manager."""

    def __init__(self) -> None:
        self._pools: Dict[str, InferencePool] = {}

    def get_inference_pool(self, namespace: str, model_names, _model_source_set=None) -> InferencePool:
        key = f"{namespace}:{','.join(model_names)}"
        if key not in self._pools:
            pool = InferencePool()
            for model_name in model_names:
                pool.models[model_name] = self._create_model(model_name)
            self._pools[key] = pool
        return self._pools[key]

    def _create_model(self, model_name: str) -> InferenceModel:
        if model_name == "face_enhancer":
            from ..processors.modules.face_enhancer import SimpleFaceEnhancerModel

            return SimpleFaceEnhancerModel()
        if model_name == "frame_enhancer":
            from ..processors.modules.frame_enhancer import SimpleFrameEnhancerModel

            return SimpleFrameEnhancerModel()
        raise KeyError(f"Unknown model {model_name}")


def get_inference_manager() -> InferenceManager:
    global _INFERENCE_MANAGER
    try:
        manager = _INFERENCE_MANAGER
    except NameError:
        manager = _INFERENCE_MANAGER = InferenceManager()
    return manager
