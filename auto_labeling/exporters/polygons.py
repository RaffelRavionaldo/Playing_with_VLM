"""Mask -> one simple polygon per object (the YOLO-seg format allows exactly one line per object).

Adapted from mask_to_yolo_polygons() / merge_contours() in sam2_pose_segment.py: holes and separate
pieces are joined into a single outline with a thin "keyhole" bridge between the nearest points.
Compared with that version, tiny noise pieces are dropped first and the nearest-point search is
vectorized with numpy, so it stays fast for big masks.
"""
from __future__ import annotations

import cv2
import numpy as np


def _bridge(base: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Insert polygon `other` into polygon `base` through their closest pair of points."""
    diff = base[:, None, :].astype(np.int64) - other[None, :, :].astype(np.int64)
    dist = (diff ** 2).sum(axis=2)
    i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
    rotated = np.concatenate([other[j:], other[:j], other[j:j + 1]])
    return np.concatenate([base[:i + 1], base[i:i + 1], rotated, base[i:]])


def _merge(polygons: list[np.ndarray]) -> np.ndarray:
    polygons = sorted(polygons, key=lambda p: cv2.contourArea(p.reshape(-1, 1, 2)), reverse=True)
    result = polygons[0]
    for other in polygons[1:]:
        result = _bridge(result, other)
    return result


def mask_to_polygon(mask: np.ndarray, epsilon_ratio: float = 0.002, min_part_ratio: float = 0.01,
                    min_area: float = 20.0):
    """Boolean HxW mask -> int array (N, 2) of x, y pixel coordinates, or None for an empty mask.

    - holes (RETR_CCOMP children) are bridged into their outer outline, so they stay visible after
      rasterizing the polygon again;
    - outer pieces smaller than `min_part_ratio` of the biggest piece are dropped as noise;
    - the outline is simplified with approxPolyDP (`epsilon_ratio` of the perimeter).
    """
    mask_u8 = np.asarray(mask).astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hierarchy = hierarchy[0]  # per contour: [next, previous, first_child, parent]

    outer = [i for i, h in enumerate(hierarchy) if h[3] == -1 and cv2.contourArea(contours[i]) >= min_area]
    if not outer:
        return None
    biggest = max(cv2.contourArea(contours[i]) for i in outer)
    outer = [i for i in outer if cv2.contourArea(contours[i]) >= min_part_ratio * biggest]

    parts: list[np.ndarray] = []
    for oi in outer:
        pieces = [_simplify(contours[oi], epsilon_ratio)]
        for i, h in enumerate(hierarchy):
            if h[3] == oi and cv2.contourArea(contours[i]) >= min_area:
                pieces.append(_simplify(contours[i], epsilon_ratio))
        parts.append(_merge(pieces) if len(pieces) > 1 else pieces[0])

    polygon = _merge(parts) if len(parts) > 1 else parts[0]
    return polygon if len(polygon) >= 3 else None


def _simplify(contour: np.ndarray, epsilon_ratio: float) -> np.ndarray:
    epsilon = epsilon_ratio * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 3:
        approx = contour
    return approx.reshape(-1, 2)
