"""The labeling pipeline: images -> detector (boxes) -> SAM 2.1 (masks) -> label files, visualizations, counts.

Used by `annotate` for a whole folder (boxes only with --bbox-only, otherwise boxes + SAM 2.1 masks).
Two phases, so an 8 GB GPU never holds both models at once:
  1. every image goes through the detector; its boxes are saved right away;
  2. the detector is unloaded, SAM 2.1 is loaded and turns the boxes into masks / polygons.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from detectors import Detection, build_detector
from detectors.loading import free_memory
from exporters.counting import CocoCollector, count_point, write_counts_csv
from exporters.polygons import mask_to_polygon
from exporters.visualize import draw_result
from exporters.yolo_format import write_bbox_labels, write_seg_labels
from inputs.images import list_images, load_image


@dataclass
class ImageResult:
    path: Path
    width: int
    height: int
    detections: list[Detection] = field(default_factory=list)


def resolve(path: str, base_dir: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else base_dir / p


def run_labeling(cfg, base_dir: Path, input_dir: Path, segment: bool) -> None:
    """Label every image of the folder `input_dir`. Output goes to cfg.OUTPUT_DIR (relative to base_dir)."""
    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"annotate needs a folder of images, got {input_dir}. For one image use `detect` or `segment`."
        )
    images = list_images(input_dir, cfg.IMAGE_EXTENSIONS)
    out_dir = resolve(cfg.OUTPUT_DIR, base_dir)
    bbox_dir = out_dir / "labels_bbox"
    seg_dir = out_dir / "labels_seg"
    vis_dir = out_dir / "visualizations"
    needed = [bbox_dir] + ([seg_dir] if segment else []) + ([vis_dir] if cfg.SAVE_VISUALIZATIONS else [])
    for folder in needed:
        folder.mkdir(parents=True, exist_ok=True)

    print(f"{len(images)} image(s) | detector: {cfg.DETECTOR} | classes: {cfg.CLASSES} | "
          f"segmentation: {'SAM 2.1' if segment else 'off'}")

    # ---- phase 1: detection ------------------------------------------------------------
    detector = build_detector(cfg.DETECTOR, cfg)
    has_scores, model_id = detector.has_scores, detector.model_id
    results: list[ImageResult] = []
    started = time.time()
    for i, path in enumerate(images, 1):
        image = load_image(path)
        detections = detector.run(
            image, cfg.CLASSES, cfg.SCORE_THRESHOLD, cfg.NMS_IOU_THRESHOLD, cfg.MAX_DETECTIONS
        )
        write_bbox_labels(bbox_dir / f"{path.stem}.txt", detections, image.width, image.height)
        results.append(ImageResult(path, image.width, image.height, detections))
        print(f"[{i}/{len(images)}] {path.name}: {len(detections)} box(es)")
    print(f"Detection done in {time.time() - started:.1f}s")
    detector.close()
    del detector
    free_memory()

    # ---- phase 2: segmentation, visualization, counting ---------------------------------
    segmenter = None
    if segment and any(r.detections for r in results):
        from segmenters.sam2_segmenter import Sam2Segmenter

        segmenter = Sam2Segmenter(cfg)

    (out_dir / "classes.txt").write_text("\n".join(cfg.CLASSES) + "\n", encoding="utf-8")
    coco = CocoCollector(cfg.CLASSES, has_scores)
    count_rows: list[dict] = []
    totals = {i: 0 for i in range(len(cfg.CLASSES))}
    started = time.time()
    for i, result in enumerate(results, 1):
        detections = result.detections
        image = load_image(result.path)
        masks = polygons = None
        areas = [(d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) for d in detections]

        if segmenter and detections:
            masks = segmenter.segment(np.asarray(image), [d.box for d in detections])
            polygons = [
                mask_to_polygon(m, cfg.POLYGON_EPSILON_RATIO, cfg.POLYGON_MIN_PART_RATIO) for m in masks
            ]
            areas = [int(m.sum()) for m in masks]
        if polygons is None:
            polygons = [None] * len(detections)

        if segment:
            write_seg_labels(
                seg_dir / f"{result.path.stem}.txt", [d.class_id for d in detections], polygons,
                result.width, result.height,
            )

        points = [count_point(d.box, cfg.COUNT_POINT) for d in detections]
        if cfg.SAVE_VISUALIZATIONS:
            canvas = draw_result(
                cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), detections, masks, points,
                cfg.CLASSES, show_scores=has_scores,
            )
            cv2.imwrite(str(vis_dir / f"{result.path.stem}.jpg"), canvas)

        coco.add_image(result.path.name, result.width, result.height, detections, polygons, areas, points)
        counts = {c: sum(1 for d in detections if d.class_id == c) for c in range(len(cfg.CLASSES))}
        for c, n in counts.items():
            totals[c] += n
        count_rows.append({"image": result.path.name, "counts": counts})
        if segmenter:
            print(f"[{i}/{len(results)}] {result.path.name}: {len(detections)} mask(s)")
        del masks

    coco.save(out_dir / "annotations_coco.json")
    write_counts_csv(out_dir / "counts.csv", count_rows, cfg.CLASSES)
    (out_dir / "run_info.json").write_text(
        json.dumps(
            {
                "detector": cfg.DETECTOR,
                "detector_model": model_id,
                "classes": cfg.CLASSES,
                "score_threshold": cfg.SCORE_THRESHOLD if has_scores else None,
                "nms_iou_threshold": cfg.NMS_IOU_THRESHOLD,
                "tile_grid": list(cfg.TILE_GRID),
                "group_box_min_inside": cfg.GROUP_BOX_MIN_INSIDE,
                "segmentation": (cfg.SAM2_CHECKPOINT or cfg.SAM2_MODEL) if segment else None,
                "count_point": cfg.COUNT_POINT,
                "images": len(results),
                "totals": {cfg.CLASSES[c]: n for c, n in totals.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if segmenter:
        print(f"Segmentation done in {time.time() - started:.1f}s")
    summary = ", ".join(f"{cfg.CLASSES[c]}: {n}" for c, n in totals.items())
    print(f"Done. Total counted -> {summary}")
    print(f"Results are in {out_dir}")
