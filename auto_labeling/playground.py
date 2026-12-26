"""Playground: run one detector (and optionally SAM 2.1) on ONE image and look at the result right away.

    python main.py detect  photo.jpg --classes "person" "dog"
    python main.py segment photo.jpg --classes "person wearing a blue t-shirt" --detector qwen_vl
    python main.py detect  photo.jpg --interactive        # the model stays loaded, you type new prompts

Nothing here writes label files: the result is printed as a table and saved as one picture in
PLAYGROUND_OUTPUT_DIR. Use `annotate` to label a whole folder.
"""
from __future__ import annotations

import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from detectors import build_detector
from detectors.loading import free_memory
from exporters.counting import count_point
from exporters.visualize import draw_result
from inputs.images import VIDEO_EXTENSIONS, load_image
from pipeline import resolve

QUIT_WORDS = {"q", "quit", "exit"}
HELP_TEXT = (
    "  type one or more texts separated by commas, e.g.  person wearing a blue t-shirt, dog\n"
    "  /image <path>   switch to another image\n"
    "  /classes        show the current prompts\n"
    "  /help           show this help\n"
    "  q               quit"
)


def parse_classes(text: str) -> list[str]:
    """'person, red car' -> ['person', 'red car']. Empty pieces are dropped."""
    return [part.strip() for part in text.split(",") if part.strip()]


def _slug(text: str, limit: int = 60) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:limit] or "prompt"


def check_image_path(path: Path, extensions) -> Path:
    if path.is_dir():
        raise ValueError(
            f"{path} is a folder. detect/segment take ONE image; use `python main.py annotate <folder>` for a folder."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        raise ValueError(f"{path.name} is a video. Video input is not supported yet.")
    if path.suffix.lower() not in {e.lower() for e in extensions}:
        raise ValueError(f"{path.name}: not an image type from IMAGE_EXTENSIONS ({list(extensions)})")
    return path


def _print_table(detections, masks, classes, has_scores) -> None:
    if not detections:
        print("  no objects found")
        return
    name_w = min(40, max(len(c) for c in classes))
    header = f"  {'#':>2}  {'prompt':<{name_w}}  {'score':>5}  {'box (x1, y1, x2, y2)':<26}" + ("  mask px" if masks else "")
    print(header)
    for i, det in enumerate(detections):
        score = f"{det.score:.2f}" if has_scores else "-"
        x1, y1, x2, y2 = (int(round(v)) for v in det.box)
        line = f"  {i + 1:>2}  {classes[det.class_id][:name_w]:<{name_w}}  {score:>5}  {f'{x1}, {y1}, {x2}, {y2}':<26}"
        if masks:
            line += f"  {int(masks[i].sum())}"
        print(line)
    for class_id, name in enumerate(classes):
        print(f"  {name}: {sum(1 for d in detections if d.class_id == class_id)}")


class Viewer:
    """One OpenCV window that always shows the newest result."""

    NAME = "playground"
    MAX_SIDE = 900     # the picture is scaled down to this size; the window can be resized by hand

    def __init__(self):
        self.working = True      # False once a window could not be opened (for example no display)
        self.created = False

    def update(self, canvas_bgr: np.ndarray) -> None:
        if not self.working:
            return
        height, width = canvas_bgr.shape[:2]
        factor = min(1.0, self.MAX_SIDE / max(height, width))
        if factor < 1.0:
            canvas_bgr = cv2.resize(canvas_bgr, (int(width * factor), int(height * factor)), interpolation=cv2.INTER_AREA)
        try:
            if not self.created or not self.is_open():
                cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.NAME, canvas_bgr.shape[1], canvas_bgr.shape[0])
                self.created = True
            cv2.imshow(self.NAME, canvas_bgr)
            cv2.waitKey(1)
        except cv2.error as exc:
            self.working = False
            print(f"  cannot open a window here ({str(exc).splitlines()[0]}); results are only saved")

    def is_open(self) -> bool:
        try:
            return cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def pump(self) -> None:
        """Let the window handle clicks, moves and redraws while we wait for the keyboard."""
        if self.working and self.created and self.is_open():
            cv2.waitKey(30)
        else:
            time.sleep(0.03)

    def wait_for_key(self) -> None:
        if self.working and self.created and self.is_open():
            print("  (press any key in the picture window to continue)")
            cv2.waitKey(0)
            self.close()

    def close(self) -> None:
        if self.created:
            try:
                cv2.destroyAllWindows()
                cv2.waitKey(1)
            except cv2.error:
                pass
            self.created = False


class Playground:
    def __init__(self, cfg, base_dir: Path, segment: bool, show: bool):
        self.cfg, self.segment, self.show = cfg, segment, show
        self.viewer = Viewer() if show else None
        self._stuck_reader = False
        self.out_dir = resolve(cfg.PLAYGROUND_OUTPUT_DIR, base_dir)
        self.detector = None
        self.segmenter = None
        self.has_scores = True
        self.image = None
        self.image_path: Path | None = None

    # ---- models -----------------------------------------------------------------------
    def load_detector(self) -> None:
        self.detector = build_detector(self.cfg.DETECTOR, self.cfg)
        self.has_scores = self.detector.has_scores

    def unload_detector(self) -> None:
        self.detector.close()
        self.detector = None
        free_memory()

    def load_segmenter(self) -> None:
        from segmenters.sam2_segmenter import Sam2Segmenter

        self.segmenter = Sam2Segmenter(self.cfg)

    def set_image(self, path: Path) -> None:
        self.image_path = check_image_path(path, self.cfg.IMAGE_EXTENSIONS)
        self.image = load_image(self.image_path)
        print(f"Image: {self.image_path.name} ({self.image.width}x{self.image.height})")

    # ---- one query ----------------------------------------------------------------------
    def detect(self, classes: list[str]):
        return self.detector.run(
            self.image, classes, self.cfg.SCORE_THRESHOLD, self.cfg.NMS_IOU_THRESHOLD, self.cfg.MAX_DETECTIONS
        )

    def masks_for(self, detections):
        if not (self.segment and detections):
            return None
        return self.segmenter.segment(np.asarray(self.image), [d.box for d in detections])

    def report(self, classes: list[str], detections, masks) -> Path:
        """Print the table, save the picture and (with --show) open it."""
        print(f"Detector: {self.cfg.DETECTOR} | prompts: {classes}" + (" | + SAM 2.1" if self.segment else ""))
        extras = []
        if self.has_scores:
            extras.append(f"score >= {self.cfg.SCORE_THRESHOLD}")
        if tuple(self.cfg.TILE_GRID) != (1, 1):
            extras.append(f"tiles {self.cfg.TILE_GRID[0]}x{self.cfg.TILE_GRID[1]}")
        if self.cfg.GROUP_BOX_MIN_INSIDE:
            extras.append(f"group boxes removed (>= {self.cfg.GROUP_BOX_MIN_INSIDE} inside)")
        if extras:
            print("  " + " | ".join(extras))
        _print_table(detections, masks, classes, self.has_scores)

        points = [count_point(d.box, self.cfg.COUNT_POINT) for d in detections]
        canvas = draw_result(
            cv2.cvtColor(np.asarray(self.image), cv2.COLOR_RGB2BGR), detections, masks, points, classes,
            show_scores=self.has_scores,
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tag = self.cfg.DETECTOR + ("_sam2" if self.segment else "")
        out_path = self.out_dir / f"{self.image_path.stem}__{tag}__{_slug('_'.join(classes))}.jpg"
        cv2.imwrite(str(out_path), canvas)
        print(f"  saved: {out_path}")
        if self.viewer:
            self.viewer.update(canvas)
        return out_path

    # ---- one shot -------------------------------------------------------------------------
    def run_once(self, classes: list[str]) -> None:
        self.load_detector()
        detections = self.detect(classes)
        if self.segment and detections:
            # two phases, as in `annotate`: the detector leaves the GPU before SAM 2.1 comes in
            self.unload_detector()
            self.load_segmenter()
        masks = self.masks_for(detections)
        self.report(classes, detections, masks)
        if self.viewer:
            self.viewer.wait_for_key()

    # ---- keyboard ---------------------------------------------------------------------------
    def read_line(self, prompt: str):
        """One line from the keyboard, or None on Ctrl+C / end of input.

        With a picture window open, input() would freeze the window (it cannot redraw or move while the
        program waits for the keyboard). So the keyboard is read in a helper thread and the main thread
        keeps the window alive meanwhile.
        """
        if not (self.viewer and self.viewer.working and self.viewer.created):
            try:
                return input(prompt)
            except (EOFError, KeyboardInterrupt):
                return None
        lines: queue.Queue = queue.Queue()

        def worker() -> None:
            try:
                lines.put(input(prompt))
            except EOFError:
                lines.put(None)

        threading.Thread(target=worker, daemon=True).start()
        try:
            while True:
                try:
                    return lines.get_nowait()
                except queue.Empty:
                    self.viewer.pump()
        except KeyboardInterrupt:
            self._stuck_reader = True
            return None

    # ---- interactive ----------------------------------------------------------------------
    def run_interactive(self, classes: list[str]) -> None:
        self.load_detector()
        if self.segment:
            self.load_segmenter()   # both models stay loaded so every new prompt is fast
        print("\nInteractive mode. " + HELP_TEXT.strip() + "\n")
        pending = classes            # the first round uses the prompts of config.py / --classes
        while True:
            if pending:
                try:
                    detections = self.detect(pending)
                    self.report(pending, detections, self.masks_for(detections))
                    classes = pending      # only prompts that worked become the current ones
                except Exception as exc:   # a bad prompt must not end the session
                    print(f"  failed: {type(exc).__name__}: {exc}")
                pending = None
            text = self.read_line("\nprompt> ")
            if text is None:     # Ctrl+C / Ctrl+Z
                print()
                break
            text = text.strip()
            if not text:
                continue
            if text.lower() in QUIT_WORDS:
                break
            if text == "/help":
                print(HELP_TEXT)
            elif text == "/classes":
                print(f"  current prompts: {classes}")
            elif text.startswith("/image"):
                new_path = text[len("/image"):].strip().strip('"')
                try:
                    self.set_image(resolve(new_path, Path.cwd()) if new_path else self.image_path)
                    pending = classes
                except (ValueError, FileNotFoundError) as exc:
                    print(f"  {exc}")
            elif text.startswith("/"):
                print("  unknown command, type /help")
            else:
                pending = parse_classes(text)
        if self.viewer:
            self.viewer.close()
        print("Bye.")
        if self._stuck_reader:
            sys.stdout.flush()
            os._exit(0)   # a reader thread is still waiting on the keyboard; do not wait for it at exit


def run_playground(cfg, base_dir: Path, image_arg: str, segment: bool, interactive: bool, show: bool) -> None:
    play = Playground(cfg, base_dir, segment, show)
    play.set_image(resolve(image_arg, Path.cwd()))   # a path typed in the terminal is relative to where you are
    classes = list(cfg.CLASSES)
    if interactive:
        play.run_interactive(classes)
    else:
        play.run_once(classes)
