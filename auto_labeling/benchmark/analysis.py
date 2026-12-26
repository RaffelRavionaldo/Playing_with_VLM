"""Which images does each detector get right, and why? Simple per-image analysis of a benchmark run.

For every detector and every image (at the analysis threshold, see ANALYSIS_THRESHOLD):
  - TP / FP / FN, precision, recall, F1 of that image and the count error (predicted - real number of persons);
  - how many persons the image really has (gt_count) and how big they are (median GT box, in pixels and as a
    percentage of the image height);
  - success or fail (F1 >= ANALYSIS_SUCCESS_F1).

Files written to <BENCHMARK_OUTPUT_DIR>:
  per_image/<detector>.csv    one row per image for one detector
  per_image_all.csv           all detectors side by side (sort it to find images that every model fails)
  analysis_summary.csv        success rate, precision, recall, F1 and count ratio per group of images:
                              by number of persons and by size of the persons
  failures/<detector>/        the worst images drawn with GT and predictions (only with --worst N)
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import match_image
from inputs.images import load_image

# COCO size groups by box area in pixels: small < 32^2, medium < 96^2, large otherwise.
SMALL_AREA, MEDIUM_AREA = 32 ** 2, 96 ** 2

IMAGE_COLUMNS = [
    "image", "gt_count", "pred_count", "tp", "fp", "fn", "precision", "recall", "f1", "count_error",
    "count_group", "median_person_height_px", "median_person_height_pct", "size_group", "status",
]


def count_groups(edges: list[int]) -> list[str]:
    """[5, 15, 30] -> ['1-5', '6-15', '16-30', '31+']"""
    names, low = [], 1
    for edge in edges:
        names.append(f"{low}-{edge}")
        low = edge + 1
    names.append(f"{low}+")
    return names


def count_group(n: int, edges: list[int]) -> str:
    if n == 0:
        return "0"
    names = count_groups(edges)
    for name, edge in zip(names, edges):
        if n <= edge:
            return name
    return names[-1]


def size_group(median_area: float | None) -> str:
    if median_area is None:
        return "none"
    if median_area < SMALL_AREA:
        return "small"
    return "medium" if median_area < MEDIUM_AREA else "large"


def judge_image(sample, preds, class_ids, iou_threshold: float, score_threshold: float) -> dict:
    """Match the predictions of one image (at the operating threshold) against its ground truth.

    Returns the counts plus the boxes with their label, which the drawing code needs.
    """
    tp = fp = n_gt = 0
    judged = []   # (box, score, "tp" | "fp")
    for class_id in class_ids:
        gt = np.array([b for c, b in sample.gt if c == class_id], dtype=np.float64).reshape(-1, 4)
        n_gt += len(gt)
        class_preds = sorted(
            (p for p in preds if p[0] == class_id and p[1] >= score_threshold), key=lambda p: -p[1]
        )
        for pred, label in zip(class_preds, match_image(gt, sample.ignore, class_preds, iou_threshold)):
            if label == "ignored":
                continue
            judged.append((pred[2], pred[1], label))
            tp += label == "tp"
            fp += label == "fp"
    return {"tp": tp, "fp": fp, "fn": n_gt - tp, "gt_count": n_gt, "judged": judged}


def analyze_detector(samples, predictions, class_ids, iou_threshold, score_threshold, success_f1, count_edges):
    """Returns (rows, details): one dict per image for the CSV, and the matching boxes for drawing."""
    rows, details = [], []
    for sample, preds in zip(samples, predictions):
        result = judge_image(sample, preds, class_ids, iou_threshold, score_threshold)
        tp, fp, fn, n_gt = result["tp"], result["fp"], result["fn"], result["gt_count"]
        # F1 = 2TP / (2TP + FP + FN); an image with nothing to find and nothing found is a perfect image
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0

        boxes = np.array([b for c, b in sample.gt if c in class_ids], dtype=np.float64).reshape(-1, 4)
        if len(boxes):
            heights = boxes[:, 3] - boxes[:, 1]
            areas = heights * (boxes[:, 2] - boxes[:, 0])
            median_h, median_area = float(np.median(heights)), float(np.median(areas))
        else:
            median_h = median_area = None
        rows.append({
            "image": sample.key,
            "gt_count": n_gt,
            "pred_count": tp + fp,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else "",
            "recall": round(tp / n_gt, 4) if n_gt else "",
            "f1": round(f1, 4),
            "count_error": tp + fp - n_gt,
            "count_group": count_group(n_gt, count_edges),
            "median_person_height_px": round(median_h, 1) if median_h is not None else "",
            "median_person_height_pct": round(100 * median_h / sample.height, 1) if median_h is not None else "",
            "size_group": size_group(median_area),
            "status": "success" if f1 >= success_f1 else "fail",
        })
        details.append(result["judged"])
    return rows, details


def _summary_row(model: str, group_type: str, group: str, rows: list[dict]) -> dict:
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    n_gt = tp + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / n_gt if n_gt else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    fmt = lambda v: "" if v is None else round(v, 4)
    return {
        "model": model, "group_type": group_type, "group": group, "images": len(rows), "gt_boxes": n_gt,
        "precision": fmt(precision), "recall": fmt(recall), "f1": fmt(f1),
        "success_rate": round(sum(r["status"] == "success" for r in rows) / len(rows), 4),
        "count_ratio": fmt((tp + fp) / n_gt if n_gt else None),   # predicted persons / real persons (<1: too few)
    }


def summarize(model: str, rows: list[dict], count_edges: list[int]) -> list[dict]:
    out = [_summary_row(model, "all", "all images", rows)]
    for name in ["0"] + count_groups(count_edges):
        subset = [r for r in rows if r["count_group"] == name]
        if subset:
            out.append(_summary_row(model, "persons per image", name, subset))
    for name in ("small", "medium", "large", "none"):
        subset = [r for r in rows if r["size_group"] == name]
        if subset:
            out.append(_summary_row(model, "person size", name, subset))
    return out


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_analysis(out_dir: Path, per_model: dict, count_edges: list[int]) -> None:
    """per_model: {detector name: rows from analyze_detector}. Writes the three CSV files."""
    for name, rows in per_model.items():
        _write_csv(out_dir / "per_image" / f"{name}.csv", IMAGE_COLUMNS, rows)

    names = list(per_model)
    first = per_model[names[0]]
    wide, columns = [], ["image", "gt_count", "count_group", "median_person_height_px", "size_group"]
    columns += [f"f1_{n}" for n in names] + [f"pred_count_{n}" for n in names] + ["n_failed", "failed_by"]
    for i, base in enumerate(first):
        row = {k: base[k] for k in columns[:5]}
        failed = []
        for n in names:
            row[f"f1_{n}"] = per_model[n][i]["f1"]
            row[f"pred_count_{n}"] = per_model[n][i]["pred_count"]
            if per_model[n][i]["status"] == "fail":
                failed.append(n)
        row["n_failed"], row["failed_by"] = len(failed), ";".join(failed)
        wide.append(row)
    _write_csv(out_dir / "per_image_all.csv", columns, wide)

    summary = [r for n in names for r in summarize(n, per_model[n], count_edges)]
    _write_csv(out_dir / "analysis_summary.csv",
               ["model", "group_type", "group", "images", "gt_boxes", "precision", "recall", "f1",
                "success_rate", "count_ratio"], summary)


# ---- drawing the worst images ---------------------------------------------------------------------
GREEN, BLUE, RED, GRAY = (0, 200, 0), (255, 140, 0), (0, 0, 255), (160, 160, 160)   # BGR


def draw_failure(sample, judged, row: dict, model: str) -> np.ndarray:
    """GT green, correct predictions blue, false positives red, ignore regions gray.
    A green box with no blue box on it is a missed person."""
    canvas = cv2.cvtColor(np.asarray(load_image(sample.image_path, fix_exif=False)), cv2.COLOR_RGB2BGR)
    scale = max(0.5, min(canvas.shape[:2]) / 900)
    thick = max(1, int(round(scale * 1.5)))
    for x1, y1, x2, y2 in sample.ignore:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), GRAY, thick)
    for _, (x1, y1, x2, y2) in sample.gt:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, thick + 1)
    for (x1, y1, x2, y2), _, label in judged:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), BLUE if label == "tp" else RED, thick)
    text = f"{model}  F1 {row['f1']:.2f}  real {row['gt_count']}  found {row['tp']}  false {row['fp']}  missed {row['fn']}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale * 0.6, 1)
    cv2.rectangle(canvas, (0, 0), (tw + 12, th + 14), (0, 0, 0), -1)
    cv2.putText(canvas, text, (6, th + 6), font, scale * 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_worst(out_dir: Path, model: str, samples, rows, details, n: int) -> int:
    """Save the n lowest-F1 images (ties: more real persons first) to failures/<model>/. Returns how many."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["f1"], -rows[i]["gt_count"]))
    folder = out_dir / "failures" / model
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.jpg"):    # a new run replaces the old pictures
        old.unlink()
    saved = 0
    for rank, i in enumerate(order[:n], 1):
        if rows[i]["status"] != "fail":
            break
        name = samples[i].key.replace("/", "__")
        stem = name.rsplit(".", 1)[0]
        cv2.imwrite(str(folder / f"{rank:02d}_{stem}.jpg"), draw_failure(samples[i], details[i], rows[i], model))
        saved += 1
    return saved
