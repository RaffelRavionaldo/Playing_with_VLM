# auto_labeling (mode 2)

Label images automatically and benchmark the detectors that do it.

```
images ──► DETECTOR ──► boxes ──► SAM 2.1 (box prompt) ──► masks ──► polygons
          (one of 4)      │                                           │
                          ├─► labels_bbox/*.txt   (YOLO boxes)        ├─► labels_seg/*.txt (YOLO-seg)
                          └─► counting point per box ─────────────────┴─► annotations_coco.json, counts.csv, visualizations/
```

The detector is a config choice, and the benchmark tells you which one to pick:

| `DETECTOR` | Model | Type | Confidence scores |
|---|---|---|---|
| `grounding_dino` | Grounding DINO (base / tiny) | text-prompted detector, not a VLM | yes |
| `florence2` | Florence-2 (large / base) | small vision-language model | no (every box = 1.0) |
| `qwen_vl` | Qwen2.5-VL (3B / 7B) | vision-language model | no (every box = 1.0) |
| `yolo` | YOLO26 (COCO weights) | closed-vocabulary baseline | yes |

SAM 2.1 only does the segmentation and always works from the boxes of the chosen detector.

| Command | Input | What it does |
|---|---|---|
| `python main.py detect photo.jpg` | ONE image | playground: boxes from the chosen `DETECTOR`, printed as a table + one picture |
| `python main.py segment photo.jpg` | ONE image | the same, plus SAM 2.1 masks |
| `python main.py annotate my_images/` | a FOLDER | label files (YOLO boxes + polygons), COCO json, counts, visualizations |
| `python main.py benchmark` | YOLO-format dataset | all detectors in `BENCHMARK_DETECTORS` -> `results.csv` |

## Install

I recommend to use python 3.11 and torch 2.16.0+cu132

```
pip install -U ultralytics qwen-vl-utils peft bitsandbytes accelerate
```

SAM 2.1 comes from the **official Meta repository**. Install PyTorch and torchvision first (SAM 2 needs `torch>=2.5.1`, Python >= 3.10), then:

```
pip install -U setuptools wheel
pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
```

- The commit above is the one this mode was tested with. Use `@main` for the newest code.
- `--no-build-isolation` stops pip from downloading a second copy of PyTorch just to build the package.
- On Windows, set `SAM2_BUILD_CUDA=0` first (`set SAM2_BUILD_CUDA=0` in cmd). This skips the optional CUDA extension, which only removes tiny holes and specks from masks; the results are almost the same. Meta recommends WSL on Windows; the annotation tool this mode is based on also ran on native Windows.
- Do **not** use `pip install sam2` from PyPI: that package is not published by Meta.
- You can download the sam weight on sam2 github repo by github first.
- Before running the segmentation, go to config and change **SAM2_CHECKPOINT** and **SAM2_CONFIG** with your paths.

Florence-2 uses the native transformers class (`florence-community/...` checkpoints), which needs `transformers >= 4.56`.

## Playground: `detect` and `segment` (one image)

Try a detector on a single image and look at the result right away. Nothing is written except one picture in `playground_output/`.

```
python main.py detect  photo.jpg                                   # prompts from CLASSES in config.py
python main.py detect  photo.jpg --classes "person wearing a blue t-shirt" "dog"
python main.py segment photo.jpg --detector qwen_vl --classes "person holding a phone"
python main.py detect  photo.jpg --show                            # also open it in a window (any key closes it)
```

Put the image path first and `--classes` after it. Each text after `--classes` is one prompt. The result is printed as a table (prompt, score, box and, with `segment`, the mask size in pixels) and saved as `<image>__<detector>[_sam2]__<prompts>.jpg`.

### Interactive mode

Loading a model takes much longer than running it, so `--interactive` (`-i`) keeps it loaded and lets you type prompts one after another:

```
python main.py detect photo.jpg --detector grounding_dino --interactive
prompt> person wearing a blue t-shirt, dog
prompt> the tallest person
prompt> /image other.jpg
prompt> q
```

- Every result is also shown in an OpenCV window (the same picture that is saved) and the window stays alive while you type. It is resized to fit the screen and can be resized by hand. `--no-show` turns the window off.
- Type texts separated by commas: each one is a prompt. The first round uses `CLASSES` / `--classes`.
- `/image <path>` switches the image and repeats the last prompts, `/classes` shows them, `/help` lists the commands, `q` quits.
- A prompt that makes the model fail only prints the error; the session goes on.
- With `segment`, SAM 2.1 stays loaded next to the detector. That needs more VRAM than the one-shot run (which unloads the detector first), so on an 8 GB GPU prefer `detect -i` for prompt experiments with Qwen2.5-VL and run `segment` once you know which prompt works.

## Annotate a folder: `annotate`

```
python main.py annotate my_images/                  # boxes + SAM 2.1 polygons
python main.py annotate my_images/ --bbox-only      # boxes only, SAM 2.1 is not loaded
python main.py annotate my_images/ --detector yolo --classes person --output labels_run2
```

The folder is required (`annotate` does not take a single image; use `detect` / `segment` for that). Results are written to `output_labels/` (`OUTPUT_DIR`):

| File | Content |
|---|---|
| `labels_bbox/<image>.txt` | YOLO boxes: `class cx cy w h` (0-1) |
| `labels_seg/<image>.txt` | YOLO-seg: `class x1 y1 x2 y2 ...` (0-1), one polygon per object (not with `--bbox-only`) |
| `visualizations/<image>.jpg` | masks, boxes, scores, counting points and the count per class |
| `annotations_coco.json` | COCO format: boxes, polygons, scores and a `point` per object |
| `counts.csv` | number of objects per image and class |
| `run_info.json` | detector, thresholds and totals of the run |

`classes.txt` lists the class names. Class ids are the positions in `CLASSES`. The counting point is the box center (`COUNT_POINT = "center"`); `"top_center"` is a point near the head of a standing person.

Both models are never in memory together: all images are detected first, then the detector is unloaded and SAM 2.1 is loaded. This is why `annotate` fits on an 8 GB GPU.

## Crowded scenes: group boxes and tiles

In a crowd, open-vocabulary models (Grounding DINO, Florence-2, Qwen2.5-VL) often draw **one box around the whole group** instead of one box per person. On a class photo with Grounding DINO, the persons are found too, but with scores below `SCORE_THRESHOLD`, and the group box has the highest score of all. Three options help; all are off by default and every one can be set in `config.py` or on the command line for a single run:

| Option | Command line | What it does |
|---|---|---|
| `SCORE_THRESHOLD` | `--threshold 0.15` | Lower the score limit, so the persons with low scores are kept. Only for detectors with scores. |
| `GROUP_BOX_MIN_INSIDE` | `--drop-groups 3` | Remove a box when 3 or more smaller boxes of the same class lie inside it. `GROUP_BOX_INNER_MIN_SCORE` (0.15) is the lowest score that counts for those inner boxes. |
| `TILE_GRID` | `--tiles 2x2` | Detect on overlapping tiles (and on the whole image), so a crowded image looks like several less crowded ones. Slower: 2x2 means five model runs per image. |

```
python main.py detect photo.jpg --threshold 0.15 --drop-groups 3
python main.py detect photo.jpg --tiles 2x2 --drop-groups 3
```

Things to know:
- The group filter only removes a box that really wraps other boxes. If the model finds no individual persons at all (as Florence-2 and Qwen2.5-VL often do in a crowd), there is nothing to wrap and the group box stays. Tiling gives them smaller scenes and so a chance to find the persons.
- With tiling, a person cut by the border between two tiles is dropped from that tile; the neighbouring tile sees that person whole. The whole-image pass (`TILE_FULL_IMAGE`) finds persons that are larger than a tile.
- In the benchmark these options apply to every detector in the same way (see "Variants" below).

## Try your own prompts

`CLASSES` is a list of texts, and each text is one query to the detector. It does not have to be a plain class name:

```python
CLASSES = ["person wearing a blue t-shirt", "person holding a phone"]
```

or for one run: `python main.py detect photo.jpg --detector qwen_vl --classes "person wearing a blue t-shirt"`.

Grounding DINO, Florence-2 and Qwen2.5-VL take any text; YOLO only knows its COCO classes and skips the rest. This is a way to see which model follows unusual requests: run the same image and prompt with each `--detector` (or `-i` to change prompts without reloading) and compare the pictures in `playground_output/`. The benchmark does not measure this, because its ground truth only has persons (see `BENCHMARK_CLASSES`).

## Benchmark the detectors

The benchmark code lives in `benchmark/`. It only reads datasets in **YOLO format**, so every detector is compared against the same kind of ground truth. Converting a dataset is done outside of `main.py`: `example_datasets/` holds an example dataset (CrowdHuman) and the script that converts it.

**1. Have a dataset in YOLO format.** One class per line `class cx cy w h` (0-1) in `labels/`. Crowd regions that must not count as mistakes can go in an optional `ignore/` folder (same layout and format): a prediction inside one is neither a hit nor a false positive. Without `ignore/`, every box on a crowd region counts as a false positive.

**2. Point to the dataset and run it.** Set `BENCHMARK_DATASET_DIR` in `config.py` (or pass `--dataset`) to the YOLO-format folder. It needs `images/` and `labels/` with the same sub-folders in both (for example `images/val` and `labels/val`), so a dataset from any source works. The class names of its labels go in `BENCHMARK_CLASSES`.

```
python main.py benchmark
python main.py benchmark --dataset datasets/my_yolo_dataset
python main.py benchmark --detectors yolo grounding_dino --limit 20      # quick test
python main.py benchmark --worst 20                                      # also draw the 20 worst images
```

Every detector in `BENCHMARK_DETECTORS` is loaded, run on all images and unloaded. One that fails to load is reported and skipped. Raw predictions are saved in `benchmark_results/predictions/`, so changing `SCORE_THRESHOLD` or `IOU_THRESHOLD` and running again only recomputes the metrics (use `--rerun` to force the models to run again).

**3. Read `benchmark_results/results.csv`, then set the winner as `DETECTOR`.**

| Column | Meaning |
|---|---|
| `AP50` | average precision at IoU 0.5 (COCO-style, 101 recall points); the mAP50 when there are several classes |
| `precision`, `recall`, `f1` | at `SCORE_THRESHOLD` (`operating_threshold`) |
| `analysis_threshold` | threshold used for the per-image analysis (see `ANALYSIS_THRESHOLD`) |
| `best_f1`, `best_f1_threshold` | the best F1 over all thresholds and where it happens: a good value for `SCORE_THRESHOLD` |
| `score_type` | `confidence`, or `none (fixed 1.0)` |
| `sec_per_image` | mean inference time, the first image (warm-up) excluded |
| `peak_vram_mb` | highest GPU memory used while loading and running that detector |

Things to keep in mind when reading the table:

- **Florence-2 and Qwen2.5-VL give no confidence scores.** Their precision-recall "curve" is one point, so their AP50 is roughly precision x recall and is not fully comparable with Grounding DINO and YOLO. Compare precision, recall and F1 as well.
- **COCO is not zero-shot for everyone.** YOLO is trained on COCO, and Florence-2's training data also includes COCO-style data. CrowdHuman is the fairer test for open-vocabulary models.
- **The box type matters.** Scores on CrowdHuman change a lot between visible-body and full-body boxes, so note which one your converted labels use.
- The AP50 code was checked against `pycocotools` on random data and gave the same value.

### Variants: tiles and the group filter in the benchmark

`--tiles` and `--drop-groups` also work in `benchmark`. A run with one of them writes its `results.csv`, analysis files and `failures/` into its own sub-folder (`benchmark_results/drop3/`, `tiles2x2/`, `tiles2x2_drop3/`), so the plain results are never overwritten. The columns `tile_grid` and `group_filter` of `results.csv` say which settings were used.

```
python main.py benchmark --detectors grounding_dino --drop-groups 3          # no model run: saved predictions are reused
python main.py benchmark --detectors grounding_dino --tiles 2x2 --worst 20   # runs the model again (once)
```

- The group filter is applied to the saved predictions, so changing it needs no new model run.
- Tiling changes what the model outputs, so it saves its own predictions file (`<detector>_tiles2x2.json`) next to the plain one. A saved file is reused only when image set and tiling settings are the same. If you change the model of a detector (for example Grounding DINO tiny to base), use `--rerun`.
- Compare variants with `best_f1` and `AP50`, and look at the results of all detectors with the same settings.

### Which images fail, and why: the per-image analysis

Every benchmark run also writes a simple analysis next to `results.csv` (nothing extra to run, and it works from the saved predictions):

| File | Content |
|---|---|
| `per_image/<detector>.csv` | one row per image: real persons (`gt_count`), found persons, TP / FP / FN, precision, recall, F1, `count_error` (predicted minus real), size of the persons, and `success` / `fail` |
| `per_image_all.csv` | all detectors side by side: `f1_<detector>`, `pred_count_<detector>`, `n_failed` and `failed_by`. Sort it to find the images every model fails, or only one model fails |
| `analysis_summary.csv` | precision, recall, F1, success rate and `count_ratio` (predicted persons / real persons, below 1 = too few) per detector, for all images and for groups by **number of persons** (1-5, 6-15, 16-30, 31+) and by **size of the persons** (median GT box: small < 32x32 px, medium < 96x96 px, large) |

An image is a `success` when its F1 is at least `ANALYSIS_SUCCESS_F1` (0.7) at the analysis threshold. By default (`ANALYSIS_THRESHOLD = "best"`) every detector is judged at its own best-F1 threshold, shown as `analysis_threshold` in `results.csv`, so YOLO and Grounding DINO (best around 0.05-0.2) are not punished by a limit made for other models. Set it to `None` to use `SCORE_THRESHOLD` for all, or to a number for a fixed one. The groups are set by `ANALYSIS_COUNT_BUCKETS`. Typical questions it answers: does a model collapse when there are more than 15 persons, does it miss small persons, does it under-count in crowds.

To look at the failures themselves:

```
python main.py benchmark --worst 20
```

draws the 20 worst images of every detector into `benchmark_results/failures/<detector>/`: green = ground truth, blue = correct prediction, red = false prediction, gray = ignore region. A green box with no blue box on it is a person the model missed. This reuses the saved predictions, so it is quick after the first run.

## What the experiments show: who should detect what

Test: WiderPerson `val` (1000 images, 27,353 persons, about 27 per image, many of them small and in crowds), classes `person`.

![Benchmark on WiderPerson val](playground_output\benchmark_result_in_widerperson.png)

The table above is at `SCORE_THRESHOLD = 0.35`, which is far too high for Grounding DINO and YOLO: their scores in a crowd are low. The numbers that do not depend on the threshold:

| Model | AP50 | best F1 (at its own threshold) | Seconds per image | Notes |
|---|---|---|---|---|
| Grounding DINO base | 0.667 | 0.669 (at 0.17) | 0.51 | best of the four, but needs a low threshold |
| YOLO26x | 0.593 | 0.650 (at 0.05) | 0.026 | almost as good, about 20x faster |
| Florence-2 large | 0.320* | 0.504 | 0.76 | no scores, about 11 boxes per image against 27 real persons |
| Qwen2.5-VL 3B | 0.012* | 0.045 | 4.44 | no scores, median 1 box per image |

\* No confidence scores, so AP50 is roughly precision x recall (see "Things to keep in mind" above).

### Finding 1: VLMs are not the tool for dense detection

In a crowd, Florence-2 and Qwen2.5-VL (3B and 7B) answer with **one box around the whole group**, or a handful of boxes, however the prompt or task is worded. On the benchmark, Qwen2.5-VL 3B returned a median of one box per image, and about half of its boxes are very wide. Precision stays high for Florence-2 (0.90) but recall is 0.35: it finds the clear persons and stops.

Grounding DINO does find each person, but gives them low scores (0.15-0.25) and still draws the group box with the highest score:

| Threshold 0.35: one group box | Threshold 0.15: 59 persons + the group box |
|---|---|
| ![](playground_output\017588__grounding_dino__person.jpg) | ![](playground_output\crowd_grounding_dino_thr035.jpg) |

So for counting and detecting many objects, use **YOLO** (fast, stable) or **Grounding DINO** (best accuracy, any text prompt), set the threshold from `best_f1_threshold`, and optionally use `--drop-groups` and `--tiles` (see "Crowded scenes").

### Finding 2: VLMs are good at detailed, free-form requests

A VLM follows descriptions that no closed-vocabulary detector knows. Below, Qwen2.5-VL 7B + SAM 2.1 gets 8 golden balls and 1 face, and correctly answers **0** for "person using white hat" because nobody wears one:

![Qwen2.5-VL 7B + SAM 2.1](playground_output\test_images__qwen_vl_sam2__golden_ball_face_person_using_white_hat.jpg)

```
python main.py segment photo.jpg --detector qwen_vl --classes "golden ball" "face" "person using white hat"
```

In the author's own tests Qwen2.5-VL 7B was the best of the models for this kind of detailed request (attributes, relations, uncommon objects); this is from hand-made examples and not from the benchmark, which only measures persons.

### Practical split

| Task | Use |
|---|---|
| Count or box many objects of a common class, fast | YOLO |
| Same, with any text prompt, best accuracy | Grounding DINO |
| A few objects described in detail ("person holding a phone") | Qwen2.5-VL 7B (Grounding DINO as a faster alternative) |
| Masks for any of the above | SAM 2.1 from the boxes |

## Troubleshooting

- **`No module named 'triton'` while loading a model on Windows.** Recent `transformers` versions download extra "hub kernels" when a model is loaded, and some need `triton`, which does not exist on Windows. `main.py` sets `USE_HUB_KERNELS=NO` to switch this off. If you ever want them, set `USE_HUB_KERNELS=YES` in your environment before running.
- **`bitsandbytes requires torch>=2.6`** after installing PyTorch: install a newer PyTorch build (any version >= 2.6 works for SAM 2, which only needs >= 2.5.1), then install SAM 2.1, then run `pip check`.

## Limits

- VLM detectors (Florence-2, Qwen2.5-VL) are not suited to dense scenes (see "What the experiments show"), they are slow on crowded images, and Qwen2.5-VL can stop early or repeat itself when the list of boxes gets long. Raise `QWEN_MAX_NEW_TOKENS` if the answers are cut off.
- Grounding DINO and the VLMs often return duplicate boxes in crowds; `NMS_IOU_THRESHOLD` removes them, but too low a value also removes real neighbours.
- SAM 2.1 masks of people who overlap strongly can leak into each other, because every box is segmented on its own.
- Images only for now. Video input (frame extraction) is not added yet.
- The YOLO-seg file holds one polygon per object. Holes and separate pieces of a mask are joined into that one polygon with a thin bridge, and tiny noise pieces are dropped (`POLYGON_MIN_PART_RATIO`).

## Folders

```
auto_labeling/
  main.py            commands: detect, segment, annotate, benchmark
  config.py          all settings
  playground.py      detect / segment on one image, with --interactive
  pipeline.py        the annotate flow (a folder of images)
  geometry.py        box IoU, NMS
  detectors/         grounding_dino.py, florence2.py, qwen_vl.py, yolo.py (same output format)
  segmenters/        sam2_segmenter.py
  inputs/            reading images
  exporters/         YOLO labels, polygons, visualizations, COCO json, counts
  benchmark/         yolo_dataset.py, metrics.py, analysis.py, run_benchmark.py
  example_datasets/  an example dataset in its original format + the script that converts it to YOLO format
  samples/images/    a place for your test images (optional)
  docs/images/       pictures used in this README
```

The mask-to-polygon step is adapted from the annotation tool `sam2_pose_segment.py`.