"""Reads a dataset in YOLO format:  <dataset>/images/**/*.jpg  with  <dataset>/labels/**/*.txt  at the same
relative path (class cx cy w h, 0-1), and optionally <dataset>/ignore/*.txt with crowd / ignore regions (same format; predictions that land
inside them are not counted as false positives)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    image_path: Path
    key: str            # path of the image inside images/ (unique even when sub-folders repeat file names)
    width: int
    height: int
    gt: list = field(default_factory=list)       # [(class_id, (x1, y1, x2, y2)), ...] in pixels
    ignore: list = field(default_factory=list)   # [(x1, y1, x2, y2), ...] in pixels


def _read_boxes(path: Path, width: int, height: int) -> list[tuple[int, tuple]]:
    """Parse a YOLO label file. Segmentation lines (class x1 y1 x2 y2 ...) are turned into their bounding box."""
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        values = [float(v) for v in parts[1:]]
        if len(values) == 4:
            cx, cy, w, h = values
            x1, y1, x2, y2 = (cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height
        else:
            xs, ys = values[0::2], values[1::2]
            x1, y1, x2, y2 = min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height
        boxes.append((class_id, (x1, y1, x2, y2)))
    return boxes


def load_yolo_dataset(dataset_dir: Path, limit: int | None = None) -> list[Sample]:
    images_dir = dataset_dir / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"{images_dir} not found. Point BENCHMARK_DATASET_DIR to a dataset in YOLO format "
            "(a folder with images/ and labels/)."
        )
    paths = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No images in {images_dir}")

    samples = []
    for path in paths:
        with Image.open(path) as image:
            width, height = image.size
        relative = path.relative_to(images_dir)   # images/val/x.jpg  ->  labels/val/x.txt
        sample = Sample(path, relative.as_posix(), width, height)
        sample.gt = _read_boxes(dataset_dir / "labels" / relative.with_suffix(".txt"), width, height)
        sample.ignore = [
            box for _, box in _read_boxes(dataset_dir / "ignore" / relative.with_suffix(".txt"), width, height)
        ]
        samples.append(sample)
    return samples
