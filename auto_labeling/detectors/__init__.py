"""Detectors: every one returns Detection objects (box, score, class_id), so they are interchangeable."""
from __future__ import annotations

from .base import Detection, Detector

DETECTOR_NAMES = ("grounding_dino", "florence2", "qwen_vl", "yolo")


def build_detector(name: str, cfg) -> Detector:
    """Create a detector by its config name. Each model library is imported only when it is needed."""
    if name == "grounding_dino":
        from .grounding_dino import GroundingDinoDetector

        return GroundingDinoDetector(cfg)
    if name == "florence2":
        from .florence2 import Florence2Detector

        return Florence2Detector(cfg)
    if name == "qwen_vl":
        from .qwen_vl import QwenVLDetector

        return QwenVLDetector(cfg)
    if name == "yolo":
        from .yolo import YoloDetector

        return YoloDetector(cfg)
    raise ValueError(f"Unknown detector {name!r}. Choose one of {list(DETECTOR_NAMES)}")


__all__ = ["Detection", "Detector", "DETECTOR_NAMES", "build_detector"]
