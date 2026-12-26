"""Small box helpers shared by the detectors, the exporters and the benchmark. All boxes are xyxy in pixels."""
from __future__ import annotations

import numpy as np


def box_iou(boxes_a, boxes_b) -> np.ndarray:
    """IoU matrix of shape (len(a), len(b))."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    inter = _intersection(a, b)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def box_ioa(boxes, regions) -> np.ndarray:
    """Intersection over the area of `boxes` (not the union). Used for crowd / ignore regions."""
    a = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(regions, dtype=np.float64).reshape(-1, 4)
    inter = _intersection(a, b)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area_a[:, None], 1e-9)


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)


def nms_indices(boxes, scores, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression. Returns the indices to keep, best score first."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break
        ious = box_iou(boxes[best], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return keep


def clip_box(box, width: int, height: int, min_size: float = 2.0):
    """Clip a box to the image. Returns None when it is (almost) empty or invalid."""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(width), x2), min(float(height), y2)
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return (x1, y1, x2, y2)


def make_tiles(width: int, height: int, grid: tuple, overlap: float) -> list[tuple]:
    """Cut an image into grid = (columns, rows) tiles that overlap by the fraction `overlap`.
    Returns (x1, y1, x2, y2) in whole pixels; together the tiles cover the whole image."""
    cols, rows = int(grid[0]), int(grid[1])

    def spans(size: int, count: int) -> list[tuple]:
        if count <= 1:
            return [(0, size)]
        tile = size / (count - (count - 1) * overlap)
        step = tile * (1 - overlap)
        return [(int(round(i * step)), min(size, int(round(i * step + tile)))) for i in range(count)]

    return [(x1, y1, x2, y2) for (y1, y2) in spans(height, rows) for (x1, x2) in spans(width, cols)]


def drop_group_boxes(boxes, scores, class_ids, min_inside: int, inner_min_score: float,
                     inside_ioa: float = 0.8, max_inner_ratio: float = 0.5) -> np.ndarray:
    """Find "group boxes": one box that wraps several others of the same class (a crowd boxed as a whole).

    A box is a group box when at least `min_inside` other boxes lie (>= inside_ioa of their area) inside it,
    are clearly smaller (area <= max_inner_ratio of its area) and have a score of at least `inner_min_score`.
    Returns a boolean array: True = keep the box, False = it is a group box.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    class_ids = np.asarray(class_ids)
    keep = np.ones(len(boxes), dtype=bool)
    if not min_inside or len(boxes) <= min_inside:
        return keep
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inside = (
        (box_ioa(boxes, boxes) >= inside_ioa)                       # [i, j]: box i lies inside box j
        & (area[:, None] <= max_inner_ratio * area[None, :])
        & (class_ids[:, None] == class_ids[None, :])
        & (scores[:, None] >= inner_min_score)
    )
    np.fill_diagonal(inside, False)
    return inside.sum(axis=0) < min_inside
