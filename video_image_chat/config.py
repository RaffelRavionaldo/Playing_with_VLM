"""
config.py - all settings for video_image_chat (mode 1).

Edit the values below. The command-line options in main.py (--source, --input)
only override INPUT_SOURCE and INPUT_PATH for a single run.
Relative paths are resolved from the video_image_chat/ folder.
"""

# =============================================================================
# model choice
# =============================================================================
VIDEO_MODEL = "Qwen/Qwen2.5-Omni-3B"
"""
Model used when the input is a VIDEO (frames + audio).
The current loader (models/video_model.py) supports the Qwen2.5-Omni family:
    Qwen/Qwen2.5-Omni-3B   default; on 8 GB VRAM use LOAD_IN_4BIT = True and short, low-resolution clips
    Qwen/Qwen2.5-Omni-7B   better quality but much heavier; try it only after the 3B model works
"""

IMAGE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
"""
Model used for IMAGE input and for the webcam (image-text-to-text).
The current loader (models/image_model.py) supports the Qwen2.5-VL family:
    Qwen/Qwen2.5-VL-3B-Instruct   default
    Qwen/Qwen2.5-VL-7B-Instruct   better quality; use together with LOAD_IN_4BIT = True
Other families (for example google/gemma-3-4b-it or HuggingFaceTB/SmolVLM2-2.2B-Instruct)
use different classes and message formats, so they need code changes in models/image_model.py.
"""

# =============================================================================
# model loading (normal / LoRA / QLoRA)
# =============================================================================
LOAD_IN_4BIT = True
"""
Load the base model quantized to 4-bit (bitsandbytes). Saves a lot of VRAM,
with a small quality loss. Together with the adapter paths below it gives three modes:
    no adapter                          -> normal
    adapter + LOAD_IN_4BIT = False      -> LoRA
    adapter + LOAD_IN_4BIT = True       -> QLoRA
(See the README for the difference between them.)
"""

TORCH_DTYPE = "bfloat16"
"""
Precision of the model weights / computation: "float16" | "bfloat16" | "float32".
    bfloat16   default; supported by RTX 30/40-series GPUs
    float16    use it if bfloat16 gives errors or on older GPUs
    float32    avoid; uses twice the memory
When LOAD_IN_4BIT = True this is also the compute dtype of the 4-bit layers.
"""

ADAPTER_PATH_VIDEO = None
ADAPTER_PATH_IMAGE = None
"""
Path to a LoRA / QLoRA adapter (a local folder or a Hugging Face repo id).
None = run the base model without an adapter. An adapter must match its base model:
a video adapter for VIDEO_MODEL, an image adapter for IMAGE_MODEL.
Adapters are produced by the fine_tuning/ folder of this repository.
"""

BNB_4BIT_QUANT_TYPE = "nf4"
"""4-bit data type, only used when LOAD_IN_4BIT = True: "nf4" (default, better quality) | "fp4"."""

BNB_4BIT_USE_DOUBLE_QUANT = True
"""Also quantize the quantization constants. Saves a little more memory."""

DEVICE_MAP = "auto"
"""Where to place the model. "auto" lets Hugging Face Accelerate choose (GPU first)."""

# =============================================================================
# input source
# =============================================================================
INPUT_SOURCE = "file"
"""
"file"   = an image or video file given by INPUT_PATH (type is detected from the extension)
"webcam" = live webcam, answered with IMAGE_MODEL every WEBCAM_INTERVAL_SECONDS
"""

INPUT_PATH = "samples/coffee.mp4"
"""Image or video file used when INPUT_SOURCE = "file"."""

WEBCAM_INDEX = 0
"""Which camera to open when INPUT_SOURCE = "webcam" (0 = default camera)."""

# =============================================================================
# prompt
# =============================================================================
DEFAULT_PROMPT = "Explain what did you see?"
"""First question asked automatically for every new image/video and shown on the webcam overlay."""

DEFAULT_PROMPT_VIDEO = "Explain what did you see and hear?"

# =============================================================================
# video settings
# =============================================================================
VIDEO_FPS = 4.0
"""
Frames per second sampled from the video. The reader spreads the frames evenly over the video
(for a 25 fps camera and VIDEO_FPS = 4 it takes about every 6th frame). Higher fps only helps
with fast movement; for details such as logos or patterns, resolution (VIDEO_MAX_PIXELS) matters more.
"""

FRAMES_PER_CHUNK = 16
"""
Maximum number of frames sent to the model in ONE call. Longer videos are split into parts of
FRAMES_PER_CHUNK / VIDEO_FPS seconds (16 / 4 = 4 s), and every part is a separate call.
Video memory grows very fast with (frames x pixels per frame) in one call, so this is the main
memory knob. Rough budget for an 8 GB GPU (an estimate, lower it if you get out-of-memory):
    frames per call x pixels per frame  ->  about 12 frames at 450x28x28, 8 frames at 768x28x28,
                                            16 frames at 375x28x28, 50 frames at about 120x28x28
None = never split; the whole video goes in one call (VIDEO_MAX_FRAMES then limits the frames).
"""

ONE_GO = False
"""
True = never split the video: the whole video goes into ONE model call, with at most FRAMES_PER_CHUNK
frames spread evenly over it (the real fps then drops to FRAMES_PER_CHUNK / video length, for example
12 frames over 7.5 s = 1.6 fps). Best for short clips (up to roughly 10-15 s): the sound and frames
stay together and it needs a single call. For longer videos the frames get too sparse; keep False there.
"""

CHUNK_OVERLAP_RATIO = 0.15
"""
Each part starts this fraction of a part earlier than the end of the previous one (0.10 - 0.20),
so speech and actions on a boundary are not cut in half. For example 100 frames at 50 per part and
a ratio of 0.2 gives parts of frames 0-50, 40-90 and 80-100.
"""

VIDEO_MAX_FRAMES = 20
"""Only used when FRAMES_PER_CHUNK = None: maximum number of frames taken from the whole video."""

VIDEO_MAX_PIXELS = 450 * 28 * 28
"""Maximum pixels per frame (about 665x665). Lower = less memory. Each 28x28 block is roughly one token."""

VIDEO_LOOK_FPS = 4.0
VIDEO_LOOK_MAX_FRAMES = 8
VIDEO_LOOK_MAX_PIXELS = 768 * 28 * 28
"""
Settings used when the video is watched AGAIN to find a detail the notes did not contain
(automatically, or with /look). The same parts (time windows) as the first pass are used, but with
fewer frames at a higher resolution, because that is where small details are found.
The Qwen video reader may cap very large values (around 768*28*28 by default).
If you get CUDA out-of-memory, lower these values or FRAMES_PER_CHUNK.
"""

PASS_FPS_TO_PROCESSOR = True
"""
The Qwen2.5-Omni processor assumes the frames were sampled at 2 fps unless it is told the real rate.
It uses that rate to line the sound up with the frames. A part sampled at another rate (for example
5 fps) then has its sound and frames out of step. True = tell the processor the real rate.
Set it to False if you get an error about the "fps" or "do_sample_frames" arguments.
"""

VERIFY_ANSWERS = False
"""
After an answer from the notes, a short YES/NO check asks the model whether the answer really gives what
the question asks for. This catches off-topic answers (the phone's design when you asked for its brand)
and starts a new look at the video. Costs one very short extra call per question; False = skip the check.
"""

LOOK_STOP_AT_FIRST_HIT = True
"""
When the video is examined again for a detail, stop at the first part that shows it, instead of
checking every part. False = check all parts and combine what they found (slower). Questions that need
several parts anyway (difference, compare, both, all, how many, ...) always check every part.
"""

REWRITE_FOLLOWUPS = True
"""
Before examining the video again, a follow-up such as "please look again" or "are you sure? he has a
nose" is first rewritten into a neutral standalone question ("What does his nose look like?"), so the
model looks for the topic and does not simply repeat the claim. Costs one short text call.
"""

USE_AUDIO_IN_VIDEO = True
"""Also process the audio track of the video (speech and sounds), not only the frames."""

AUDIO_SEPARATE = True
"""
Only used when USE_AUDIO_IN_VIDEO = True.
True  = the whole soundtrack is processed ONCE in its own audio-only pass (word-for-word transcript
        + other sounds) and put at the top of the notes. The frame passes then run without sound.
        Speech is never cut at part boundaries and the pass needs very little memory.
False = frames and sound are processed together inside every part.
"""

DISABLE_TALKER = True
"""
Qwen2.5-Omni can also speak its answers. We only need text, so the speech
module (talker) is removed after loading to save VRAM.
"""

NOTES_MAX_NEW_TOKENS = 400
"""Maximum length of the detailed notes written for each part of the video."""

NOTES_REPETITION_PENALTY = 1.1
"""
A small model can get stuck in a loop while writing notes ("There is a small white object on the table."
over and over) and then runs until the length limit, which takes a minute. A mild repetition penalty on the
frame notes prevents it (1.0 = off). Loops that still happen are cut out of the notes afterwards.
"""

# =============================================================================
# image settings
# =============================================================================
IMAGE_MAX_PIXELS = 1024 * 28 * 28
"""
Maximum pixels per image (about 640x640). Larger images are resized down. Small details such as a face
in a wide photo need more: 1024 * 28 * 28 (about 900x900) is a good next step if memory allows.
"""

# =============================================================================
# webcam settings
# =============================================================================
WEBCAM_INTERVAL_SECONDS = 2
"""
Pause between answers. The next frame is sent to the model this many seconds
after the previous answer finished. Press "t" in the window to type a new question.
"""

SAVE_WEBCAM_VIDEO = True
"""Also record the webcam window (with the question and answer overlay) to a video file."""

WEBCAM_OUTPUT_PATH = "output_video/webcam_session.mp4"
"""Where the recording is written when SAVE_WEBCAM_VIDEO = True."""

WEBCAM_MIN_BRIGHTNESS = 20

# =============================================================================
# generation
# =============================================================================
MAX_NEW_TOKENS = 256
"""Maximum length of a normal answer."""

DO_SAMPLE = False
"""False = deterministic answers (recommended). True = random sampling."""

MAX_HISTORY_TURNS = 10
LOOK_CONTEXT_TURNS = 3

# =============================================================================
# output
# =============================================================================
OUTPUT_JSON_DIR = "output_json"
"""Folder for session files. Each image/video gets <file name without extension>.json."""