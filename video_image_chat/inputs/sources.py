"""Input helpers: find the file, detect whether it is an image or a video, load images."""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".flv", ".wmv"}


def resolve_path(path: str | Path) -> Path:
    """Absolute path of an input file. Relative paths are tried from the cwd, then from video_image_chat/."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        resolved = candidate
    elif candidate.exists():
        resolved = candidate.resolve()
    else:
        resolved = (BASE_DIR / candidate).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return resolved


def detect_media_type(path: str | Path) -> str:
    """Return "image" or "video" based on the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError(
        f"Unsupported file type {suffix!r}. "
        f"Images: {sorted(IMAGE_EXTENSIONS)}; videos: {sorted(VIDEO_EXTENSIONS)}"
    )


def load_image(path: str | Path):
    from PIL import Image

    with Image.open(path) as img:
        return img.convert("RGB")


def get_video_duration(path: str | Path) -> float | None:
    """Length of a video in seconds from its metadata (OpenCV), or None if it cannot be read."""
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if fps and fps > 0 and frames and frames > 0:
        return float(frames / fps)
    return None


def plan_chunks(duration: float, chunk_seconds: float, overlap_seconds: float = 0.0) -> list[tuple[float, float]]:
    """
    Split [0, duration] into time windows of `chunk_seconds`, each overlapping the previous one
    by `overlap_seconds`. A very short last window is merged into the one before it.
    """
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    overlap = max(0.0, min(overlap_seconds, chunk_seconds * 0.5))
    step = chunk_seconds - overlap
    windows: list[tuple[float, float]] = []
    start = 0.0
    while True:
        end = min(start + chunk_seconds, duration)
        windows.append((round(start, 2), round(end, 2)))
        if end >= duration - 1e-6:
            break
        start += step
    if len(windows) > 1 and (windows[-1][1] - windows[-1][0]) < min(1.0, chunk_seconds / 2):
        windows.pop()
        previous_start = windows.pop()[0]
        windows.append((previous_start, round(duration, 2)))
    return windows


def fmt_time(seconds: float) -> str:
    """Seconds as m:ss (with one decimal when needed), for labels such as 0:02.5-0:05.5."""
    total = round(float(seconds), 1)
    minutes = int(total // 60)
    rest = total - minutes * 60
    if abs(rest - round(rest)) < 0.05:
        return f"{minutes}:{int(round(rest)):02d}"
    return f"{minutes}:{rest:04.1f}"