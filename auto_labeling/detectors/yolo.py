"""YOLO (Ultralytics) trained on COCO: the closed-vocabulary baseline. It gives confidence scores."""
from __future__ import annotations

from . import loading
from .base import Detection, Detector


class YoloDetector(Detector):
    name = "yolo"
    has_scores = True

    def __init__(self, cfg):
        super().__init__(cfg)
        from ultralytics import YOLO

        self.device = loading.resolve_device(cfg)
        print(f"Loading {cfg.YOLO_MODEL} on {self.device}")
        self.model = YOLO(cfg.YOLO_MODEL)
        self._name_to_id = {str(name).lower(): idx for idx, name in self.model.names.items()}

    @property
    def model_id(self) -> str:
        return self.cfg.YOLO_MODEL

    def detect(self, image, class_names, min_score):
        # YOLO has a fixed list of classes: map the requested names to its own ids.
        wanted: dict[int, int] = {}  # yolo class id -> index in class_names
        for class_id, label in enumerate(class_names):
            yolo_id = self._name_to_id.get(label.lower().strip())
            if yolo_id is None:
                print(f"  [yolo] '{label}' is not a class of {self.cfg.YOLO_MODEL}; it is skipped")
            else:
                wanted[yolo_id] = class_id
        if not wanted:
            return []

        results = self.model.predict(
            image,
            conf=float(min_score),
            iou=float(self.cfg.NMS_IOU_THRESHOLD or 0.7),
            classes=list(wanted),
            imgsz=int(self.cfg.YOLO_IMAGE_SIZE),
            device=0 if self.device == "cuda" else "cpu",
            verbose=False,
        )[0]
        detections = []
        boxes = results.boxes
        for xyxy, score, yolo_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            detections.append(Detection(tuple(xyxy), float(score), wanted[int(yolo_id)]))
        return detections

    def close(self) -> None:
        self.model = None
