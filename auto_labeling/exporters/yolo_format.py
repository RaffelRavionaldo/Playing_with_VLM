"""YOLO label files: detection (class cx cy w h) and segmentation (class x1 y1 x2 y2 ...), all values 0-1."""
from __future__ import annotations

from pathlib import Path


def write_bbox_labels(path: Path, detections, width: int, height: int) -> None:
    lines = []
    for det in detections:
        x1, y1, x2, y2 = det.box
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        w, h = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{det.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_seg_labels(path: Path, class_ids, polygons, width: int, height: int) -> None:
    """One line per object; objects without a polygon (empty mask) are skipped."""
    lines = []
    for class_id, polygon in zip(class_ids, polygons):
        if polygon is None:
            continue
        coords = []
        for x, y in polygon:
            coords.append(f"{min(max(x / width, 0.0), 1.0):.6f}")
            coords.append(f"{min(max(y / height, 0.0), 1.0):.6f}")
        lines.append(f"{class_id} " + " ".join(coords))
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
