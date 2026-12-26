"""
config.py - all settings for auto_labeling (mode 2).

Edit the values below. Relative paths are resolved from the auto_labeling/ folder.
The command-line options in main.py only override a few of these values for a single run.

Commands (see main.py):
    detect     one DETECTOR -> boxes, labels, visualizations, counts
    segment    the same DETECTOR for the boxes + SAM 2.1 for the masks
    benchmark  ALL detectors in BENCHMARK_DETECTORS on a dataset in YOLO format -> results.csv
"""

# =============================================================================
# model choice
# =============================================================================
DETECTOR = "grounding_dino"
"""
Model that finds the objects (the bounding boxes). SAM 2.1 always segments from these boxes.
    "grounding_dino"  text-prompted detector (not a VLM); gives confidence scores
    "florence2"       small vision-language model; gives NO confidence scores (every box = 1.0)
    "qwen_vl"         Qwen2.5-VL, a real VLM; gives NO confidence scores (every box = 1.0)
    "yolo"            YOLO26 trained on COCO (closed vocabulary baseline); gives confidence scores
Run the benchmark first (python main.py benchmark), read benchmark_results/results.csv,
then put the winner here.
"""

CLASSES = ["person"]
"""
What to find, as a list of texts (the default for `detect`, `segment` and `annotate`; `--classes` replaces it
for one run, and in `--interactive` you type new ones). Each text is sent to the detector as its own query, and its position
in the list is the class id in the output files (0 = first). The texts can be descriptions, so you can
test which model follows unusual requests:
    CLASSES = ["person"]
    CLASSES = ["person wearing a blue t-shirt", "person holding a phone"]
    CLASSES = ["person", "backpack"]
grounding_dino, florence2 and qwen_vl accept any text. yolo only knows its own training classes
(COCO names such as "person", "car", "dog"); other texts are skipped with a message.
The benchmark does NOT use this list (see BENCHMARK_CLASSES).
"""

GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-base"
"""
Hugging Face id of the Grounding DINO model:
    IDEA-Research/grounding-dino-base   default
    IDEA-Research/grounding-dino-tiny   faster, a bit less accurate
"""

FLORENCE2_MODEL = "florence-community/Florence-2-large"
"""
Hugging Face id of Florence-2.
    florence-community/Florence-2-large   native transformers version (needs transformers >= 4.56), default
    florence-community/Florence-2-base    smaller and faster
    microsoft/Florence-2-large            original checkpoint with remote code (trust_remote_code); often breaks
                                          with new transformers versions, use the native ids above if you can
"""

QWEN_VL_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
"""
Hugging Face id of the Qwen2.5-VL model used for detection.
    Qwen/Qwen2.5-VL-3B-Instruct   default (same as mode 1)
    Qwen/Qwen2.5-VL-7B-Instruct   better boxes; use together with LOAD_IN_4BIT = True
"""

YOLO_MODEL = "yolo26x.pt"
"""
Ultralytics weights (downloaded automatically on first use; needs a recent "pip install -U ultralytics"):
    yolo26n.pt / yolo26s.pt / yolo26m.pt / yolo26l.pt / yolo26x.pt   small -> large (YOLO26 is the newest released family)
    yolo11x.pt and older families also work
    a path to your own trained .pt file also works
Note: Ultralytics is licensed AGPL-3.0, keep that in mind for commercial use.
"""

SAM2_MODEL = "facebook/sam2.1-hiera-large"
"""
SAM 2.1 weights, downloaded from the Hugging Face Hub on first use:
    facebook/sam2.1-hiera-large       default
    facebook/sam2.1-hiera-base-plus
    facebook/sam2.1-hiera-small
    facebook/sam2.1-hiera-tiny        fastest, least accurate
"""

SAM2_CHECKPOINT = "D:/porto/vision_languange_model/repo/auto_labeling/sam2.1_hiera_large.pt"
"""
Path to a local SAM 2.1 checkpoint (for example "sam2.1_hiera_large.pt"), for machines without
Hugging Face access. When set, SAM2_MODEL is ignored and SAM2_CONFIG must match the checkpoint.
"""

SAM2_CONFIG = f"D:/porto/vision_languange_model/repo/auto_labeling/sam_configs/sam2.1_hiera_l.yaml"
"""
Model config that belongs to SAM2_CHECKPOINT (used only when SAM2_CHECKPOINT is set):
    configs/sam2.1/sam2.1_hiera_l.yaml    large
    configs/sam2.1/sam2.1_hiera_b+.yaml   base plus
    configs/sam2.1/sam2.1_hiera_s.yaml    small
    configs/sam2.1/sam2.1_hiera_t.yaml    tiny
"""

# =============================================================================
# model loading
# =============================================================================
DEVICE = "auto"
"""Device for Grounding DINO, YOLO and SAM 2.1: "auto" (GPU if available), "cuda" or "cpu"."""

DEVICE_MAP = "auto"
"""Device map for the transformers VLMs (Qwen2.5-VL and Florence-2). Keep "auto" on one GPU."""

TORCH_DTYPE = "float16"
"""Data type for Qwen2.5-VL and Florence-2: "float16", "bfloat16" or "float32"."""

LOAD_IN_4BIT = True
"""
Load Qwen2.5-VL quantized to 4-bit (bitsandbytes). Saves a lot of VRAM on an 8 GB GPU.
Only used by the "qwen_vl" detector; the other models always load normally.
"""

BNB_4BIT_QUANT_TYPE = "nf4"
"""4-bit type used when LOAD_IN_4BIT is True: "nf4" (recommended) or "fp4"."""

BNB_4BIT_USE_DOUBLE_QUANT = True
"""Double quantization: saves a little more memory when LOAD_IN_4BIT is True."""

ADAPTER_PATH_QWEN_VL = None
"""
Folder of a LoRA / QLoRA adapter trained with fine_tuning/ for Qwen2.5-VL, or None for the base model.
With LOAD_IN_4BIT = True it is QLoRA, with False it is LoRA.
"""

ADAPTER_PATH_FLORENCE2 = None
"""Folder of a LoRA adapter for Florence-2, or None for the base model."""

# =============================================================================
# detection
# =============================================================================
SCORE_THRESHOLD = 0.35
"""
Boxes with a lower confidence score are dropped when labeling. Only applies to detectors that
give scores (grounding_dino, yolo). It is also the operating point for precision / recall / F1
in the benchmark. The benchmark CSV shows the best threshold per model (best_f1_threshold).
"""

NMS_IOU_THRESHOLD = 0.7
"""
Removes duplicate boxes of the same class that overlap more than this (IoU).
Lower = removes more. Use 0.7 for crowds (people overlap a lot). None or 1.0 turns it off.
"""

MAX_DETECTIONS = None
"""Keep only the N best boxes per image (None = no limit)."""

GROUP_BOX_MIN_INSIDE = None
"""
Remove "group boxes": one box around a whole crowd instead of its persons. Open-vocabulary models
(Grounding DINO, Florence-2, Qwen2.5-VL) often add one for a crowded scene.
A box is removed when at least this many smaller boxes of the same class lie inside it.
    None   off (default)
    3, 4   try these first; a higher number removes fewer boxes
Works for every detector and in the benchmark. Boxes of persons are not touched unless they wrap several others.
"""

GROUP_BOX_INNER_MIN_SCORE = 0.15
"""
Only boxes with at least this score count as "inside" a group box (and the detector is asked for boxes
down to this score while GROUP_BOX_MIN_INSIDE is on). The persons inside a crowd often score lower than
SCORE_THRESHOLD, which is why this is lower. Ignored by detectors without scores (Florence-2, Qwen2.5-VL).
"""

TILE_GRID = (1, 1)
"""
Run the detector on tiles of the image instead of (only) the whole image, for crowded scenes and small
persons. (columns, rows): (1, 1) = off (default), (2, 2) = four tiles, (3, 2) = six tiles ...
The time per image grows with the number of tiles (+1 for the whole image, see TILE_FULL_IMAGE):
(2, 2) makes Qwen2.5-VL about five times slower. A person cut by the border between two tiles is dropped from
that tile, because the neighbouring tile (they overlap) sees the person whole.
"""

TILE_OVERLAP = 0.2
"""Fraction by which neighbouring tiles overlap (0.2 = 20 %). Larger than the persons' width works best."""

TILE_FULL_IMAGE = True
"""Also run the detector on the whole image, so persons larger than a tile are found. Only used when tiling is on."""

GDINO_TEXT_THRESHOLD = 0.25
"""Grounding DINO text threshold (how strongly a box must match the words of the query)."""

FLORENCE2_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"
"""
Florence-2 task used to find the objects:
    "<CAPTION_TO_PHRASE_GROUNDING>"  boxes for the class name as a phrase (default)
    "<OPEN_VOCABULARY_DETECTION>"    boxes for the class name as an open-vocabulary query
    "<OD>"                           generic object detection; only boxes whose label contains the class name are kept
"""

FLORENCE2_MAX_NEW_TOKENS = 1024
"""Maximum length of the Florence-2 output (long enough for many boxes)."""

FLORENCE2_NUM_BEAMS = 3
"""Beam search width of Florence-2. 1 = faster, 3 = the value used in the official examples."""

QWEN_PROMPT = "Locate every {label} in the image and output the bbox coordinates in JSON format."
"""Prompt sent to Qwen2.5-VL for every class. {label} is replaced by the class name."""

QWEN_MAX_PIXELS = 1280 * 28 * 28
"""
Largest image size (in pixels) given to Qwen2.5-VL; bigger images are shrunk first.
More pixels = better small objects but more VRAM and time. Boxes are scaled back automatically.
"""

QWEN_MAX_NEW_TOKENS = 2048
"""Maximum length of the Qwen2.5-VL answer. Crowded images need many tokens (about 30 per box)."""

YOLO_IMAGE_SIZE = 640
"""YOLO inference size. Try 1280 for crowds of small people."""

# =============================================================================
# segmentation (SAM 2.1, used by the "segment" command)
# =============================================================================
SAM2_MULTIMASK_OUTPUT = False
"""
False = one mask per box (recommended for box prompts).
True  = SAM 2.1 proposes 3 masks per box and the one with the best predicted quality is kept.
"""

SAM2_USE_AUTOCAST = True
"""Run SAM 2.1 in bfloat16 on the GPU (as in the official examples). Faster, less VRAM."""

POLYGON_EPSILON_RATIO = 0.002
"""Polygon simplification: bigger = fewer points and a rougher outline."""

POLYGON_MIN_PART_RATIO = 0.01
"""
A mask can have separate pieces (for example a person cut in two by a pole). Pieces smaller than this
fraction of the biggest piece are treated as noise and dropped. The rest are joined into one polygon.
"""

# =============================================================================
# input / output
# =============================================================================
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
"""Image types that are read from the folder given to `annotate`, and accepted by `detect` / `segment`."""

OUTPUT_DIR = "output_labels"
"""
`annotate` writes everything here:
    labels_bbox/<image>.txt        YOLO detection labels:  class cx cy w h  (0-1)
    labels_seg/<image>.txt         YOLO segmentation labels: class x1 y1 x2 y2 ...  (0-1), one polygon per object
    visualizations/<image>.jpg     boxes, masks and counts drawn on the image
    annotations_coco.json          COCO format (boxes, polygons, scores and the counting point)
    counts.csv                     number of objects per image and class
"""

PLAYGROUND_OUTPUT_DIR = "playground_output"
"""`detect` / `segment` (one image) save their picture here: <image>__<detector>[_sam2]__<prompts>.jpg"""

SAVE_VISUALIZATIONS = True
"""`annotate`: draw boxes, masks, counting points and counts on a copy of every image."""

COUNT_POINT = "center"
"""
The point that stands for each counted object (saved in annotations_coco.json as "point"):
    "center"      middle of the box (default)
    "top_center"  horizontally centered, one sixth of the height below the top edge (about the head of a standing person)
"""

# =============================================================================
# benchmark (code in benchmark/)
# =============================================================================
BENCHMARK_DATASET_DIR = "example_datasets/crowdhuman_yolo"
"""
Folder of a dataset in YOLO format. Inside it: images/ and labels/ (the same sub-folders are allowed in both,
for example images/val and labels/val) and optionally ignore/ for crowd regions.
Convert your dataset to YOLO format first (see example_datasets/). Any dataset with this layout works;
Roboflow exports too: point to the split folder (for example .../valid).
"""

BENCHMARK_CLASSES = ["person"]
"""
Class names of the benchmark dataset, in the order of the class ids in its YOLO label files
(a person dataset has just class 0). Keep it separate from CLASSES above, so experiments
with other prompts never change the benchmark.
"""

BENCHMARK_DETECTORS = ["yolo", "grounding_dino", "florence2", "qwen_vl"]
"""Detectors compared by the benchmark, run one after another (only one is in memory at a time)."""

BENCHMARK_OUTPUT_DIR = "benchmark_results"
"""results.csv and the raw predictions of every detector are written here."""

BENCHMARK_MAX_IMAGES = None
"""Use only the first N images (sorted by name). Handy for a quick test run, None = all images."""

BENCHMARK_MIN_SCORE = 0.01
"""
Lowest score kept while benchmarking. It must be low so that the precision-recall curve (and so
AP50) covers all useful boxes. Detectors without scores are not affected.
"""

IOU_THRESHOLD = 0.5
"""A predicted box is correct when its IoU with a ground-truth box is at least this (0.5 -> "50" in mAP50)."""

BENCHMARK_REUSE_PREDICTIONS = True
"""
True  = if benchmark_results/predictions/<detector>.json already exists for the same images, skip the
        slow inference and only recompute the metrics (useful after changing SCORE_THRESHOLD or IOU_THRESHOLD).
False = always run the detectors again.
"""

ANALYSIS_THRESHOLD = "best"
"""
Score threshold used for the per-image analysis (per_image/*.csv, per_image_all.csv, analysis_summary.csv, failures/).
"best"  = every detector gets its own best-F1 threshold (the "best_f1_threshold" column of results.csv). Fair when the
          models have different score scales (YOLO and Grounding DINO need about 0.05-0.2, Qwen gives no score).
None    = use SCORE_THRESHOLD for all detectors.
0.25    = any number: the same fixed threshold for all detectors.
Detectors without scores (Florence-2, Qwen) always keep all their boxes. Written to results.csv as "analysis_threshold".
"""

ANALYSIS_SUCCESS_F1 = 0.7
"""
Per-image analysis (per_image/*.csv, per_image_all.csv, analysis_summary.csv in BENCHMARK_OUTPUT_DIR):
an image counts as a success for a detector when its F1 at the analysis threshold is at least this value.
"""

ANALYSIS_COUNT_BUCKETS = [5, 15, 30]
"""
Images are grouped by their real number of persons for analysis_summary.csv.
[5, 15, 30] gives the groups 1-5, 6-15, 16-30 and 31+ (images without persons are group 0).
The groups by person size follow COCO: small < 32x32 px, medium < 96x96 px, large above (median box of the image).
"""

ANALYSIS_WORST_N = 0
"""
Draw the N worst images of every detector into BENCHMARK_OUTPUT_DIR/failures/<detector>/ (0 = off, or use --worst N).
Colors: green = ground truth, blue = correct prediction, red = false prediction, gray = ignore region.
A green box without a blue one on it is a person the model missed.
"""
