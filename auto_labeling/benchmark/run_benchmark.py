"""Run every detector in BENCHMARK_DETECTORS on the YOLO-format dataset and write results.csv.

For each detector the raw predictions are saved to <BENCHMARK_OUTPUT_DIR>/predictions/<detector>.json,
so metrics can be recomputed (for example with another SCORE_THRESHOLD) without running the models again.
"""
from __future__ import annotations

import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np

from benchmark.analysis import analyze_detector, save_worst, write_analysis
from benchmark.metrics import evaluate
from benchmark.yolo_dataset import load_yolo_dataset
from detectors import build_detector
from detectors.loading import free_memory
from geometry import drop_group_boxes
from inputs.images import load_image

CSV_COLUMNS = [
    "model", "model_id", "score_type", "tile_grid", "group_filter", "images", "gt_boxes", "predictions", "AP50",
    "precision", "recall", "f1", "operating_threshold", "best_f1", "best_f1_threshold", "analysis_threshold",
    "sec_per_image", "peak_vram_mb",
]


def _resolve(path: str, base_dir: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else base_dir / p


def _cuda():
    try:
        import torch

        return torch if torch.cuda.is_available() else None
    except ImportError:
        return None


def _tile_text(cfg) -> str:
    grid = tuple(cfg.TILE_GRID)
    return "off" if grid == (1, 1) else f"{grid[0]}x{grid[1]}"


def _settings(cfg) -> dict:
    """The settings that change what the detector itself outputs. Saved predictions are only reused when
    they are the same. (The group filter is not here: it is applied to the saved predictions afterwards.)"""
    grid = tuple(cfg.TILE_GRID)
    if grid == (1, 1):
        return {"tile_grid": [1, 1]}
    return {"tile_grid": list(grid), "tile_overlap": cfg.TILE_OVERLAP, "tile_full_image": cfg.TILE_FULL_IMAGE}


def _variant(cfg) -> str:
    """Name of the sub-folder for a run with tiling or group filter, so it never overwrites the plain results."""
    parts = []
    if tuple(cfg.TILE_GRID) != (1, 1):
        parts.append(f"tiles{_tile_text(cfg)}")
    if cfg.GROUP_BOX_MIN_INSIDE:
        parts.append(f"drop{cfg.GROUP_BOX_MIN_INSIDE}")
    return "_".join(parts)


def _drop_groups(preds, cfg):
    """Remove group boxes from the saved predictions of one image (same rule as Detector.run)."""
    if not cfg.GROUP_BOX_MIN_INSIDE or not preds:
        return preds
    keep = drop_group_boxes(
        np.array([p[2:6] for p in preds], dtype=np.float64), [p[1] for p in preds], [p[0] for p in preds],
        cfg.GROUP_BOX_MIN_INSIDE, cfg.GROUP_BOX_INNER_MIN_SCORE,
    )
    return [p for p, k in zip(preds, keep) if k]


def _run_detector(name: str, cfg, samples) -> dict:
    """Load one detector, run it on all samples and return its raw predictions with timing."""
    torch = _cuda()
    if torch:
        torch.cuda.reset_peak_memory_stats()

    started = time.time()
    detector = build_detector(name, cfg)
    load_seconds = time.time() - started

    predictions, durations = {}, []
    for i, sample in enumerate(samples, 1):
        image = load_image(sample.image_path, fix_exif=False)
        if torch:
            torch.cuda.synchronize()
        t0 = time.time()
        detections = detector.run(
            image, cfg.BENCHMARK_CLASSES, cfg.BENCHMARK_MIN_SCORE, cfg.NMS_IOU_THRESHOLD, None,
            apply_group_filter=False,   # the filter is applied afterwards, so changing it needs no new run
        )
        if torch:
            torch.cuda.synchronize()
        durations.append(time.time() - t0)
        predictions[sample.key] = [[d.class_id, d.score, *d.box] for d in detections]
        if i % 10 == 0 or i == len(samples):
            print(f"  [{name}] {i}/{len(samples)} images, {sum(durations) / len(durations):.2f}s per image")

    result = {
        "detector": name,
        "model_id": detector.model_id,
        "has_scores": detector.has_scores,
        "load_seconds": round(load_seconds, 2),
        # the first image includes warm-up, so it is left out of the average
        "sec_per_image": round(sum(durations[1:]) / max(len(durations) - 1, 1), 4) if len(durations) > 1
        else round(durations[0], 4),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch else None,
        "settings": _settings(cfg),
        "images": predictions,
    }
    detector.close()
    del detector
    free_memory()
    return result


def _load_cached(path: Path, samples, settings: dict):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data.get("images", {})) != {s.key for s in samples}:
        return None  # a different image set: the cache cannot be reused
    if data.get("settings", {"tile_grid": [1, 1]}) != settings:
        return None  # made with other tiling settings (files from before tiling existed count as no tiling)
    return data


def run_benchmark(cfg, base_dir: Path) -> None:
    dataset_dir = _resolve(cfg.BENCHMARK_DATASET_DIR, base_dir)
    out_dir = _resolve(cfg.BENCHMARK_OUTPUT_DIR, base_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    variant = _variant(cfg)
    report_dir = out_dir / variant if variant else out_dir     # results.csv, analysis files, failures
    settings = _settings(cfg)
    suffix = "" if tuple(cfg.TILE_GRID) == (1, 1) else f"_tiles{_tile_text(cfg)}"

    samples = load_yolo_dataset(dataset_dir, cfg.BENCHMARK_MAX_IMAGES)
    class_ids = list(range(len(cfg.BENCHMARK_CLASSES)))
    n_gt = sum(len(s.gt) for s in samples)
    print(f"Benchmark on {len(samples)} image(s), {n_gt} ground-truth box(es), classes {cfg.BENCHMARK_CLASSES}")
    if variant:
        print(f"Settings: tiles {_tile_text(cfg)}, group filter {cfg.GROUP_BOX_MIN_INSIDE or 'off'}"
              f" -> results go to {report_dir}")

    rows = []
    analysis_rows: dict[str, list[dict]] = {}
    analysis_details: dict[str, list] = {}
    for name in cfg.BENCHMARK_DETECTORS:
        pred_path = out_dir / "predictions" / f"{name}{suffix}.json"
        data = _load_cached(pred_path, samples, settings) if cfg.BENCHMARK_REUSE_PREDICTIONS else None
        if data is not None:
            print(f"[{name}] using saved predictions ({pred_path.name})")
        else:
            print(f"[{name}] running ...")
            try:
                data = _run_detector(name, cfg, samples)
            except Exception as exc:  # one broken model must not stop the others
                print(f"[{name}] FAILED: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=2)
                free_memory()
                continue
            pred_path.write_text(json.dumps(data), encoding="utf-8")

        predictions = [
            [(int(p[0]), float(p[1]), tuple(p[2:6])) for p in _drop_groups(data["images"][s.key], cfg)]
            for s in samples
        ]
        metrics = evaluate(samples, predictions, class_ids, cfg.IOU_THRESHOLD, cfg.SCORE_THRESHOLD)
        has_scores = data["has_scores"]
        analysis_thr = _analysis_threshold(cfg, has_scores, metrics)
        analysis_rows[name], analysis_details[name] = analyze_detector(
            samples, predictions, class_ids, cfg.IOU_THRESHOLD, analysis_thr,
            cfg.ANALYSIS_SUCCESS_F1, cfg.ANALYSIS_COUNT_BUCKETS,
        )
        rows.append({
            "model": name,
            "model_id": data["model_id"],
            "score_type": "confidence" if has_scores else "none (fixed 1.0)",
            "tile_grid": _tile_text(cfg),
            "group_filter": cfg.GROUP_BOX_MIN_INSIDE or "off",
            "images": len(samples),
            "gt_boxes": metrics["gt_boxes"],
            "predictions": sum(len(p) for p in predictions),
            "AP50": round(metrics["AP50"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
            "operating_threshold": cfg.SCORE_THRESHOLD if has_scores else "n/a",
            "best_f1": round(metrics["best_f1"], 4),
            "best_f1_threshold": round(metrics["best_f1_threshold"], 3) if has_scores and metrics["best_f1_threshold"] is not None else "n/a",
            "analysis_threshold": round(analysis_thr, 3) if has_scores else "n/a",
            "sec_per_image": data["sec_per_image"],
            "peak_vram_mb": data["peak_vram_mb"],
        })

    if not rows:
        print("No detector finished, nothing to write.")
        return
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    _print_table(rows)
    print(f"\nWritten: {csv_path}")
    write_analysis(report_dir, analysis_rows, cfg.ANALYSIS_COUNT_BUCKETS)
    print(f"Per-image analysis: {report_dir / 'per_image_all.csv'}, {report_dir / 'analysis_summary.csv'}, {report_dir / 'per_image'}")
    if cfg.ANALYSIS_WORST_N:
        for name in analysis_rows:
            saved = save_worst(report_dir, name, samples, analysis_rows[name], analysis_details[name], cfg.ANALYSIS_WORST_N)
            print(f"[{name}] {saved} failed image(s) drawn in {report_dir / 'failures' / name}")
    print("* AP50 of a detector without scores is about precision x recall (one point on the curve).")



def _analysis_threshold(cfg, has_scores: bool, metrics: dict) -> float:
    """Score threshold of the per-image analysis (see ANALYSIS_THRESHOLD in config.py)."""
    setting = cfg.ANALYSIS_THRESHOLD
    if not has_scores:
        return 0.0                       # no scores: every box counts
    if setting == "best":
        best = metrics["best_f1_threshold"]
        return float(best) if best is not None else float(cfg.SCORE_THRESHOLD)
    if setting is None:
        return float(cfg.SCORE_THRESHOLD)
    return float(setting)


def _print_table(rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda r: -r["AP50"])
    header = f"{'model':<16}{'AP50':>8}{'prec':>8}{'recall':>8}{'F1':>8}{'s/img':>8}{'VRAM MB':>9}"
    print("\n" + header)
    print("-" * len(header))
    for r in ordered:
        star = "" if r["score_type"] == "confidence" else "*"
        vram = "-" if r["peak_vram_mb"] is None else r["peak_vram_mb"]
        print(f"{r['model']:<16}{str(r['AP50']) + star:>8}{r['precision']:>8}{r['recall']:>8}{r['f1']:>8}"
              f"{r['sec_per_image']:>8}{vram:>9}")
