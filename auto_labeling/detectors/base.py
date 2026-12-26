"""Common detector interface: every detector returns the same Detection objects."""
from __future__ import annotations

from dataclasses import dataclass

from geometry import clip_box, drop_group_boxes, make_tiles, nms_indices


@dataclass
class Detection:
    box: tuple          # (x1, y1, x2, y2) in pixels of the original image
    score: float        # confidence; 1.0 for detectors that do not give one (see Detector.has_scores)
    class_id: int       # index into the CLASSES list of config.py


class Detector:
    """Base class. Subclasses implement detect(); callers use run()."""

    name = "detector"
    has_scores = True   # False for Florence-2 and Qwen2.5-VL: they output boxes without confidence

    def __init__(self, cfg):
        self.cfg = cfg

    @property
    def model_id(self) -> str:
        return ""

    def detect(self, image, class_names: list[str], min_score: float) -> list[Detection]:
        """Raw detections for one PIL RGB image. `min_score` is a hint for detectors with scores."""
        raise NotImplementedError

    def _gather(self, image, class_names, detect_min: float) -> list[Detection]:
        """Raw detections of the whole image, or of its tiles when TILE_GRID is not (1, 1)."""
        grid = tuple(getattr(self.cfg, "TILE_GRID", (1, 1)))
        if grid == (1, 1):
            return list(self.detect(image, class_names, detect_min))

        width, height = image.size
        raw: list[Detection] = []
        if getattr(self.cfg, "TILE_FULL_IMAGE", True):
            raw += self.detect(image, class_names, detect_min)    # big persons that no tile contains whole
        for x1, y1, x2, y2 in make_tiles(width, height, grid, getattr(self.cfg, "TILE_OVERLAP", 0.2)):
            tile_w, tile_h = x2 - x1, y2 - y1
            tol_x, tol_y = max(2.0, 0.01 * tile_w), max(2.0, 0.01 * tile_h)
            for det in self.detect(image.crop((x1, y1, x2, y2)), class_names, detect_min):
                bx1, by1, bx2, by2 = det.box
                # A box that touches a border shared with another tile is a person cut in two:
                # the neighbouring tile (they overlap) sees that person whole.
                if ((x1 > 0 and bx1 <= tol_x) or (x2 < width and bx2 >= tile_w - tol_x)
                        or (y1 > 0 and by1 <= tol_y) or (y2 < height and by2 >= tile_h - tol_y)):
                    continue
                raw.append(Detection((bx1 + x1, by1 + y1, bx2 + x1, by2 + y1), det.score, det.class_id))
        return raw

    def run(self, image, class_names, min_score, nms_iou=None, max_detections=None,
            apply_group_filter=True) -> list[Detection]:
        """detect() (on the whole image or its tiles) followed by the same clean-up for every model:
        clip boxes to the image, remove duplicates (NMS), remove group boxes (GROUP_BOX_MIN_INSIDE),
        drop low scores, sort, cap.

        apply_group_filter=False keeps the group boxes (the benchmark filters its saved predictions later)."""
        width, height = image.size
        min_inside = getattr(self.cfg, "GROUP_BOX_MIN_INSIDE", None) if apply_group_filter else None
        inner_min = float(getattr(self.cfg, "GROUP_BOX_INNER_MIN_SCORE", 0.15))
        # the boxes inside a group box often have lower scores than min_score, so ask the model for them too
        detect_min = min(min_score, inner_min) if min_inside else min_score

        cleaned: list[Detection] = []
        for det in self._gather(image, class_names, detect_min):
            box = clip_box(det.box, width, height)
            if box is not None:
                cleaned.append(Detection(box, float(det.score), int(det.class_id)))

        if nms_iou and nms_iou < 1.0 and len(cleaned) > 1:
            cleaned = _class_wise_nms(cleaned, nms_iou)
        if min_inside and cleaned:
            keep = drop_group_boxes([d.box for d in cleaned], [d.score for d in cleaned],
                                    [d.class_id for d in cleaned], min_inside, inner_min)
            cleaned = [d for d, k in zip(cleaned, keep) if k]
        if self.has_scores:
            cleaned = [d for d in cleaned if d.score >= min_score]
        cleaned.sort(key=lambda d: -d.score)
        if max_detections:
            cleaned = cleaned[:max_detections]
        return cleaned

    def close(self) -> None:
        """Release the model (the caller then frees GPU memory)."""


def _class_wise_nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    kept: list[Detection] = []
    for class_id in sorted({d.class_id for d in detections}):
        group = [d for d in detections if d.class_id == class_id]
        keep = nms_indices([d.box for d in group], [d.score for d in group], iou_threshold)
        kept.extend(group[i] for i in keep)
    return kept
