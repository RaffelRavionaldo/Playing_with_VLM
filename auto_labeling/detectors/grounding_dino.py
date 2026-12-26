"""Grounding DINO: detects objects from a text query ("person."). Not a VLM, but it gives confidence scores."""
from __future__ import annotations

import inspect

from . import loading
from .base import Detection, Detector


class GroundingDinoDetector(Detector):
    name = "grounding_dino"
    has_scores = True

    def __init__(self, cfg):
        super().__init__(cfg)
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = loading.resolve_device(cfg)
        print(f"Loading {cfg.GROUNDING_DINO_MODEL} on {self.device}")
        self.processor = AutoProcessor.from_pretrained(cfg.GROUNDING_DINO_MODEL)
        self.model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(cfg.GROUNDING_DINO_MODEL)
            .to(self.device)
            .eval()
        )
        # The name of the box threshold argument changed between transformers versions.
        params = inspect.signature(self.processor.post_process_grounded_object_detection).parameters
        self._threshold_arg = "threshold" if "threshold" in params else "box_threshold"

    @property
    def model_id(self) -> str:
        return self.cfg.GROUNDING_DINO_MODEL

    def detect(self, image, class_names, min_score):
        import torch

        width, height = image.size
        detections: list[Detection] = []
        for class_id, label in enumerate(class_names):
            query = label.lower().strip().rstrip(".") + "."  # Grounding DINO wants lowercase text ending with "."
            inputs = self.processor(images=image, text=query, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                outputs = self.model(**inputs)
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                **{self._threshold_arg: float(min_score)},
                text_threshold=float(self.cfg.GDINO_TEXT_THRESHOLD),
                target_sizes=[(height, width)],
            )[0]
            for box, score in zip(results["boxes"].tolist(), results["scores"].tolist()):
                detections.append(Detection(tuple(box), float(score), class_id))
        return detections

    def close(self) -> None:
        self.model = None
        self.processor = None
