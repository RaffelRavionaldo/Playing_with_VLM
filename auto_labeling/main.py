"""
auto_labeling (mode 2): try detectors on one image, label a whole folder, and benchmark the detectors.

  Playground, ONE image (nothing but a picture is saved):
    python main.py detect  photo.jpg                        # boxes from the DETECTOR of config.py
    python main.py segment photo.jpg                        # the same boxes + masks from SAM 2.1
    python main.py detect  photo.jpg --classes "person wearing a blue t-shirt" "dog"
    python main.py detect  photo.jpg --threshold 0.15 --drop-groups 3        # crowded scene: lower score + no group box
    python main.py detect  photo.jpg --tiles 2x2                             # detect on tiles
    python main.py detect  photo.jpg --detector qwen_vl --interactive    # model stays loaded, type new prompts,
                                                                         # every result also opens in a window

  Annotation, a FOLDER of images (label files, COCO json, counts, visualizations):
    python main.py annotate my_images/                      # boxes + SAM 2.1 polygons
    python main.py annotate my_images/ --bbox-only          # boxes only, no SAM 2.1

  Benchmark, ALL BENCHMARK_DETECTORS on a YOLO-format dataset -> results.csv:
    python main.py benchmark
    python main.py benchmark --dataset example_datasets/crowdhuman_yolo --limit 20
    python main.py benchmark --worst 20          # also draw the 20 worst images of every detector

All settings are in config.py; the options only override a few of them for one run.
"""
from __future__ import annotations

import os

# Newer transformers versions download "hub kernels" (extra GPU kernels) when from_pretrained runs. Some of them
# need `triton`, which does not exist on Windows, and loading the model then fails. Set this to "YES" to allow them.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import re
from pathlib import Path

import config

BASE_DIR = Path(__file__).resolve().parent

# A config.py written before these settings existed still works: missing ones get their default value.
for _name, _default in (
    ("TILE_GRID", (1, 1)), ("TILE_OVERLAP", 0.2), ("TILE_FULL_IMAGE", True),
    ("GROUP_BOX_MIN_INSIDE", None), ("GROUP_BOX_INNER_MIN_SCORE", 0.15),
    ("ANALYSIS_THRESHOLD", "best"), ("ANALYSIS_SUCCESS_F1", 0.7), ("ANALYSIS_COUNT_BUCKETS", [5, 15, 30]), ("ANALYSIS_WORST_N", 0),
    ("PLAYGROUND_OUTPUT_DIR", "playground_output"),
):
    if not hasattr(config, _name):
        setattr(config, _name, _default)
DETECTOR_CHOICES = ["grounding_dino", "florence2", "qwen_vl", "yolo"]


def _tiles(text: str) -> tuple:
    match = re.fullmatch(r"(\d+)[xX](\d+)", text)
    if not match or int(match[1]) < 1 or int(match[2]) < 1:
        raise argparse.ArgumentTypeError("use COLUMNSxROWS, for example 2x2")
    return int(match[1]), int(match[2])


def _add_tuning_options(parser: argparse.ArgumentParser) -> None:
    """Options for crowded scenes; each one overrides a setting of config.py for this run."""
    parser.add_argument("--threshold", type=float, metavar="SCORE", help="overrides SCORE_THRESHOLD")
    parser.add_argument("--tiles", type=_tiles, metavar="COLSxROWS",
                        help="overrides TILE_GRID: detect on tiles, for example 2x2 (1x1 = off)")
    parser.add_argument("--drop-groups", type=int, metavar="N",
                        help="overrides GROUP_BOX_MIN_INSIDE: remove boxes that wrap N or more others (0 = off)")


def _apply_tuning(args) -> None:
    if args.threshold is not None:
        config.SCORE_THRESHOLD = args.threshold
    if args.tiles:
        config.TILE_GRID = args.tiles
    if args.drop_groups is not None:
        config.GROUP_BOX_MIN_INSIDE = args.drop_groups or None


def _add_detector_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--detector", choices=DETECTOR_CHOICES, help="overrides DETECTOR")
    parser.add_argument("--classes", nargs="+", metavar="TEXT",
                        help="overrides CLASSES; one text per prompt, quotes for spaces. Put it AFTER the path")
    _add_tuning_options(parser)


def _add_playground_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("image", help="path to ONE image")
    _add_detector_options(parser)
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="keep the model loaded and type new prompts one after another")
    parser.add_argument("--show", action="store_true",
                        help="also open the result in a window (one image: press a key to close it)")
    parser.add_argument("--no-show", action="store_true", help="with --interactive: do not open the window")
    parser.add_argument("--output", help="overrides PLAYGROUND_OUTPUT_DIR")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Auto-labeling with a detector + SAM 2.1, and a detector benchmark.")
    sub = parser.add_subparsers(dest="command", required=True)

    _add_playground_options(sub.add_parser("detect", help="ONE image: boxes from the chosen DETECTOR"))
    _add_playground_options(sub.add_parser("segment", help="ONE image: boxes from the chosen DETECTOR + masks from SAM 2.1"))

    annotate = sub.add_parser("annotate", help="a FOLDER of images: label files, COCO json, counts, visualizations")
    annotate.add_argument("folder", help="folder with the images to annotate")
    _add_detector_options(annotate)
    annotate.add_argument("--bbox-only", action="store_true", help="boxes only: skip SAM 2.1 and the polygon labels")
    annotate.add_argument("--output", help="overrides OUTPUT_DIR")

    bench = sub.add_parser("benchmark", help="compare all BENCHMARK_DETECTORS on a YOLO-format dataset")
    bench.add_argument("--dataset", help="overrides BENCHMARK_DATASET_DIR")
    bench.add_argument("--detectors", nargs="+", choices=DETECTOR_CHOICES, help="overrides BENCHMARK_DETECTORS")
    _add_tuning_options(bench)
    bench.add_argument("--limit", type=int, help="overrides BENCHMARK_MAX_IMAGES")
    bench.add_argument("--worst", type=int, metavar="N",
                       help="draw the N worst images of every detector (overrides ANALYSIS_WORST_N)")
    bench.add_argument("--rerun", action="store_true",
                       help="ignore saved predictions (BENCHMARK_REUSE_PREDICTIONS = False)")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    _apply_tuning(args)
    if args.command in ("detect", "segment", "annotate"):
        if args.detector:
            config.DETECTOR = args.detector
        if args.classes:
            config.CLASSES = args.classes

    if args.command in ("detect", "segment"):
        if args.output:
            config.PLAYGROUND_OUTPUT_DIR = args.output
        from playground import run_playground

        run_playground(
            config, BASE_DIR, args.image, segment=args.command == "segment",
            interactive=args.interactive,
            show=args.show or (args.interactive and not args.no_show),
        )

    elif args.command == "annotate":
        if args.output:
            config.OUTPUT_DIR = args.output
        from pipeline import run_labeling

        run_labeling(config, BASE_DIR, Path(args.folder).expanduser().resolve(), segment=not args.bbox_only)

    elif args.command == "benchmark":
        if args.dataset:
            config.BENCHMARK_DATASET_DIR = args.dataset
        if args.detectors:
            config.BENCHMARK_DETECTORS = args.detectors
        if args.limit:
            config.BENCHMARK_MAX_IMAGES = args.limit
        if args.worst is not None:
            config.ANALYSIS_WORST_N = args.worst
        if args.rerun:
            config.BENCHMARK_REUSE_PREDICTIONS = False
        from benchmark.run_benchmark import run_benchmark

        run_benchmark(config, BASE_DIR)


if __name__ == "__main__":
    main()
