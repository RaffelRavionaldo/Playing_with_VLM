"""Detection metrics: AP50 / mAP50 (COCO-style 101-point AP), precision, recall, F1.

How a prediction is judged
- predictions are sorted by score; each one is matched to the not-yet-matched ground-truth box (same class)
  with the highest IoU, and counts as a true positive when that IoU >= iou_threshold, else a false positive;
- a false positive that sits inside an "ignore" region (crowd area) is dropped instead of counted;
- AP is the area under the precision-recall curve; mAP50 is the mean AP over the classes that have ground truth.

Detectors without scores (Florence-2, Qwen2.5-VL) give every box score 1.0, so their "curve" is a single
point and their AP50 is about precision x recall. Compare those numbers with care.
"""
from __future__ import annotations

import numpy as np

from geometry import box_ioa, box_iou


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style AP: the precision envelope sampled at 101 recall points (0, 0.01, ..., 1), averaged.
    A perfect detector gives exactly 1.0."""
    if len(recall) == 0:
        return 0.0
    envelope = np.maximum.accumulate(precision[::-1])[::-1]   # best precision at this recall or higher
    points = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    sampled = np.zeros(101)
    valid = points < len(envelope)
    sampled[valid] = envelope[points[valid]]
    return float(sampled.mean())


def match_image(gt_boxes: np.ndarray, ignore, class_preds, iou_threshold: float, ignore_ioa: float = 0.5) -> list[str]:
    """Judge the predictions of ONE image and ONE class.

    gt_boxes:    (N, 4) ground-truth boxes of the class
    ignore:      list of ignore boxes (may be empty)
    class_preds: list of (class_id, score, (x1, y1, x2, y2)), already sorted by score (high first)
    Returns one label per prediction, in the same order: "tp", "fp", or "ignored" (a miss inside an ignore region).
    """
    if not class_preds:
        return []
    pred_boxes = np.array([p[2] for p in class_preds], dtype=np.float64).reshape(-1, 4)
    ious = box_iou(pred_boxes, gt_boxes) if len(gt_boxes) else np.zeros((len(pred_boxes), 0))
    in_ignore = (
        (box_ioa(pred_boxes, ignore).max(axis=1) >= ignore_ioa)
        if ignore else np.zeros(len(pred_boxes), dtype=bool)
    )
    taken = np.zeros(len(gt_boxes), dtype=bool)
    labels: list[str] = []
    for k in range(len(class_preds)):
        best = -1
        if len(gt_boxes):
            candidates = np.where(taken, -1.0, ious[k])
            j = int(np.argmax(candidates))
            if candidates[j] >= iou_threshold:
                best = j
        if best >= 0:
            taken[best] = True
            labels.append("tp")
        elif in_ignore[k]:
            labels.append("ignored")
        else:
            labels.append("fp")
    return labels


def match_predictions(samples, predictions, class_id: int, iou_threshold: float, ignore_ioa: float = 0.5):
    """Greedy matching for one class over the whole dataset.

    samples:     list of Sample (see yolo_dataset.py)
    predictions: list (same order as samples) of lists of (class_id, score, (x1, y1, x2, y2))
    Returns (scores, is_tp, n_gt): numpy arrays for every counted prediction, sorted by score (high first).
    """
    scores: list[float] = []
    flags: list[bool] = []
    n_gt = 0
    for sample, preds in zip(samples, predictions):
        gt_boxes = np.array([b for c, b in sample.gt if c == class_id], dtype=np.float64).reshape(-1, 4)
        n_gt += len(gt_boxes)
        class_preds = sorted((p for p in preds if p[0] == class_id), key=lambda p: -p[1])
        for pred, label in zip(class_preds, match_image(gt_boxes, sample.ignore, class_preds, iou_threshold, ignore_ioa)):
            if label != "ignored":
                scores.append(pred[1])
                flags.append(label == "tp")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    return (
        np.asarray(scores, dtype=np.float64)[order],
        np.asarray(flags, dtype=bool)[order],
        n_gt,
    )


def evaluate(samples, predictions, class_ids, iou_threshold: float = 0.5, score_threshold: float = 0.35) -> dict:
    """All metrics for one detector.

    Returns a dict with: AP50 (mean over classes with ground truth), per_class_AP50, precision / recall / f1
    at `score_threshold`, best_f1 with its threshold, number of ground-truth boxes and counted predictions.
    """
    per_class_ap: dict[int, float] = {}
    all_scores, all_tp = [], []
    total_gt = 0
    for class_id in class_ids:
        scores, is_tp, n_gt = match_predictions(samples, predictions, class_id, iou_threshold)
        total_gt += n_gt
        all_scores.append(scores)
        all_tp.append(is_tp)
        if n_gt == 0:
            continue
        tp_cum = np.cumsum(is_tp)
        fp_cum = np.cumsum(~is_tp)
        # Boxes with the same score are one threshold: take the curve only after the last of them.
        # (Detectors without scores give everything 1.0, so their curve is a single point.)
        last = np.r_[scores[1:] != scores[:-1], True] if len(scores) else np.zeros(0, dtype=bool)
        recall = tp_cum[last] / n_gt
        precision = tp_cum[last] / np.maximum(tp_cum[last] + fp_cum[last], 1)
        per_class_ap[class_id] = average_precision(recall, precision)

    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    is_tp = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    scores, is_tp = scores[order], is_tp[order]

    def prf(tp: int, fp: int) -> tuple[float, float, float]:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / total_gt if total_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1

    keep = scores >= score_threshold
    precision, recall, f1 = prf(int(is_tp[keep].sum()), int((~is_tp[keep]).sum()))

    best_f1, best_threshold = 0.0, None
    if len(scores):
        tp_cum = np.cumsum(is_tp)
        fp_cum = np.cumsum(~is_tp)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1)
        rec = tp_cum / max(total_gt, 1)
        f1_curve = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
        # Several boxes can share a score: only cut where the score really changes.
        last_of_score = np.r_[scores[1:] != scores[:-1], True]
        f1_curve = np.where(last_of_score, f1_curve, -1.0)
        best = int(np.argmax(f1_curve))
        best_f1, best_threshold = float(f1_curve[best]), float(scores[best])

    return {
        "AP50": float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0,
        "per_class_AP50": per_class_ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "best_f1": best_f1,
        "best_f1_threshold": best_threshold,
        "gt_boxes": total_gt,
        "counted_predictions": int(len(scores)),
    }
