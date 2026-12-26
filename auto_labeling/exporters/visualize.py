"""Draw the result on an image: masks, boxes, labels, the counting point and the count per class."""
from __future__ import annotations

import cv2
import numpy as np

# BGR colors, one per object (cycled)
PALETTE = [
    (255, 144, 30), (0, 200, 0), (0, 165, 255), (255, 0, 200), (0, 220, 220), (200, 120, 0),
    (80, 80, 255), (180, 105, 255), (50, 205, 154), (255, 200, 0), (0, 128, 255), (150, 0, 150),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_result(image_bgr, detections, masks, points, class_names, show_scores: bool) -> np.ndarray:
    """Returns a new image. `masks` is a list of boolean masks (same order as detections) or None."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    scale = max(0.4, min(width, height) / 1000)
    thickness = max(1, int(round(scale * 2)))

    if masks:
        overlay = canvas.copy()
        for i, mask in enumerate(masks):
            overlay[mask] = PALETTE[i % len(PALETTE)]
        canvas = cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0)

    for i, (det, point) in enumerate(zip(detections, points)):
        color = PALETTE[i % len(PALETTE)]
        x1, y1, x2, y2 = (int(round(v)) for v in det.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = class_names[det.class_id]
        if show_scores:
            label += f" {det.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, scale * 0.6, 1)
        top = max(0, y1 - th - 6)
        cv2.rectangle(canvas, (x1, top), (x1 + tw + 6, top + th + 6), color, -1)
        cv2.putText(canvas, label, (x1 + 3, top + th + 1), FONT, scale * 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, (int(round(point[0])), int(round(point[1]))), max(3, int(scale * 5)), (0, 0, 255), -1)
        cv2.circle(canvas, (int(round(point[0])), int(round(point[1]))), max(3, int(scale * 5)), (255, 255, 255), 1)

    lines = []
    for class_id, name in enumerate(class_names):
        count = sum(1 for d in detections if d.class_id == class_id)
        lines.append(f"{name}: {count}")
    line_h = int(28 * scale) + 8
    panel_w = max(cv2.getTextSize(t, FONT, scale * 0.9, thickness)[0][0] for t in lines) + 20
    cv2.rectangle(canvas, (0, 0), (panel_w, line_h * len(lines) + 8), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(canvas, text, (10, line_h * (i + 1)), FONT, scale * 0.9, (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas
