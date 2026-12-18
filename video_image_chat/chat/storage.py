"""Save and load chat sessions as JSON files, one per image/video."""
from __future__ import annotations

import json
import os
from pathlib import Path


class SessionStore:
    """Stores <OUTPUT_JSON_DIR>/<media file name without extension>.json."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, media_path: str | Path) -> Path:
        return self.directory / f"{Path(media_path).stem}.json"

    def load(self, media_path: str | Path) -> dict | None:
        path = self.path_for(media_path)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def save(self, media_path: str | Path, data: dict) -> Path:
        path = self.path_for(media_path)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written file
        return path
