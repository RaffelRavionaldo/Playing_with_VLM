"""Reading images from a folder (or one file)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def list_images(path: Path, extensions) -> list[Path]:
    """Images in a folder (not recursive, sorted by name) or the single image file `path`."""
    extensions = {e.lower() for e in extensions}
    if path.is_file():
        if path.suffix.lower() in VIDEO_EXTENSIONS:
            raise ValueError(
                f"{path.name} is a video. Video input is not supported yet; "
                "extract frames to a folder of images first."
            )
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Path not found: {path}")
    images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not images:
        raise FileNotFoundError(f"No images ({sorted(extensions)}) found in {path}")
    return images


def load_image(path: Path, fix_exif: bool = True) -> Image.Image:
    """Open an image as RGB. With fix_exif the camera rotation tag is applied (phone photos),
    so every library sees the same upright picture. Benchmarks use fix_exif=False to keep the
    pixel layout that the dataset annotations were made on."""
    image = Image.open(path)
    if fix_exif:
        image = ImageOps.exif_transpose(image)
    return image.convert("RGB")
