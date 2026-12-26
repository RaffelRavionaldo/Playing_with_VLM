"""Counting outputs: the point that stands for each object, a COCO json and counts.csv."""
from __future__ import annotations

import csv
import json
from pathlib import Path

COUNT_POINTS = ("center", "top_center")


def count_point(box, mode: str) -> tuple[float, float]:
    """The point that represents one object (see COUNT_POINT in config.py)."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    if mode == "center":
        return cx, (y1 + y2) / 2
    if mode == "top_center":
        return cx, y1 + (y2 - y1) / 6
    raise ValueError(f"COUNT_POINT must be one of {list(COUNT_POINTS)}, got {mode!r}")


class CocoCollector:
    """Collects detections of all images into one COCO-style json (with an extra "point" field)."""

    def __init__(self, class_names: list[str], has_scores: bool):
        self.class_names = class_names
        self.has_scores = has_scores
        self.images: list[dict] = []
        self.annotations: list[dict] = []

    def add_image(self, file_name: str, width: int, height: int, detections, polygons, areas, points) -> None:
        image_id = len(self.images) + 1
        self.images.append({"id": image_id, "file_name": file_name, "width": width, "height": height})
        for det, polygon, area, point in zip(detections, polygons, areas, points):
            x1, y1, x2, y2 = det.box
            annotation = {
                "id": len(self.annotations) + 1,
                "image_id": image_id,
                "category_id": det.class_id + 1,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": float(area),
                "iscrowd": 0,
                "segmentation": [[float(v) for v in polygon.reshape(-1)]] if polygon is not None else [],
                "point": [round(point[0], 2), round(point[1], 2)],
            }
            if self.has_scores:
                annotation["score"] = round(det.score, 4)
            self.annotations.append(annotation)

    def save(self, path: Path) -> None:
        data = {
            "images": self.images,
            "annotations": self.annotations,
            "categories": [{"id": i + 1, "name": name} for i, name in enumerate(self.class_names)],
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")


def write_counts_csv(path: Path, rows: list[dict], class_names: list[str]) -> None:
    """rows: [{"image": name, "counts": {class_id: n}}] -> one csv row per image and class."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "class", "count"])
        for row in rows:
            for class_id, name in enumerate(class_names):
                writer.writerow([row["image"], name, row["counts"].get(class_id, 0)])
