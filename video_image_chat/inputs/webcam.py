"""
Live webcam with an on-screen chat.

- The camera view stays smooth: the model runs in a background thread.
- Every WEBCAM_INTERVAL_SECONDS (after the previous answer finished) the newest frame
  is sent to the image model together with the current question.
- Press "t" to type a new question inside the OpenCV window (Enter = ok, Esc = cancel).
  The new question is used right away, without stopping the stream.
- Press "q" or Esc to quit.
"""
from __future__ import annotations

import threading
import time
import unicodedata
from pathlib import Path

import cv2
from PIL import Image

from chat.prompts import IMAGE_SYSTEM_PROMPT
from chat.text_utils import text_message

WINDOW_NAME = "video_image_chat - webcam"
FONT = cv2.FONT_HERSHEY_SIMPLEX

COLOR_QUESTION = (0, 255, 255)  # yellow (BGR)
COLOR_ANSWER = (255, 255, 255)
COLOR_HINT = (190, 190, 190)
COLOR_INPUT = (0, 255, 0)

MAX_QUESTION_LINES = 2
MAX_ANSWER_LINES = 6

READY_FRAMES = 5          # this many bright frames in a row = the camera is really on


# --------------------------------------------------------------------------- text helpers
def to_ascii(text: str) -> str:
    """OpenCV's built-in font only draws ASCII, so drop accents and unsupported symbols."""
    text = " ".join(text.split())
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def wrap_text(text: str, max_width: int, scale: float, thickness: int, max_lines: int) -> list[str]:
    """Word-wrap `text` to a pixel width; truncate with "..." after `max_lines`."""
    words = to_ascii(text).split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if cv2.getTextSize(trial, FONT, scale, thickness)[0][0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(". ") + " ..."
    return lines


def draw_overlay(frame, question, answer, status, typing, typing_buffer) -> None:
    """Draw a semi-transparent panel with the question, answer and key hints at the bottom."""
    height, width = frame.shape[:2]
    scale = min(1.0, max(0.5, 0.55 * width / 640))
    thickness = 1
    line_h = cv2.getTextSize("Ag", FONT, scale, thickness)[0][1] + 8
    max_w = width - 20

    rows: list[tuple[str, tuple[int, int, int]]] = []
    for line in wrap_text("Q: " + question, max_w, scale, thickness, MAX_QUESTION_LINES):
        rows.append((line, COLOR_QUESTION))
    answer_text = "A: " + (answer if answer else "...")
    if status:
        answer_text += f"  [{status}]"
    for line in wrap_text(answer_text, max_w, scale, thickness, MAX_ANSWER_LINES):
        rows.append((line, COLOR_ANSWER))
    if typing:
        rows.append(
            (to_ascii("Type question (Enter=ok, Esc=cancel): ") + to_ascii(typing_buffer) + "_", COLOR_INPUT)
        )
    else:
        rows.append(("[t] change question   [q] quit", COLOR_HINT))

    panel_h = len(rows) * line_h + 12
    top = max(0, height - panel_h)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, top), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    y = top + line_h
    for text, color in rows:
        cv2.putText(frame, text, (10, y), FONT, scale, color, thickness, cv2.LINE_AA)
        y += line_h


# --------------------------------------------------------------------------- main loop
class _State:
    """Data shared between the display loop and the inference thread."""

    def __init__(self, question: str):
        self.lock = threading.Lock()
        self.question = question          # question typed by the user
        self.answer = ""                  # latest answer
        self.answered_question = None     # the question that `answer` belongs to
        self.busy = False
        self.force = True                 # start an inference immediately
        self.last_finish = 0.0
        self.error = ""


def _infer(model, state: _State, pil_image: Image.Image, question: str, max_pixels: int) -> None:
    messages = [
        text_message("system", IMAGE_SYSTEM_PROMPT),
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image, "max_pixels": max_pixels},
                {"type": "text", "text": question},
            ],
        }
    ]
    answer, error = "", ""
    try:
        answer = model.generate(messages)
    except Exception as exc:  # keep the stream alive, show the error on screen
        error = f"{type(exc).__name__}: {exc}"
    with state.lock:
        if not error:
            state.answer = answer
            state.answered_question = question
        state.error = error
        state.busy = False
        state.last_finish = time.time()


def run_webcam(model, cfg, base_dir: Path) -> None:
    cap = cv2.VideoCapture(cfg.WEBCAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam {cfg.WEBCAM_INDEX}")

    state = _State(cfg.DEFAULT_PROMPT)
    writer = None
    typing, buffer = False, ""
    cv2.namedWindow(WINDOW_NAME)
    print("Webcam started. Press 't' in the window to type a question, 'q' to quit.")
    bright_streak = 0
    min_brightness = getattr(cfg, "WEBCAM_MIN_BRIGHTNESS", 20)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Webcam stopped sending frames.")
                break

            # Cameras often send black or half-exposed frames at start. The window is shown
            # right away, but the model only starts once the picture is bright enough.
            brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
            bright_streak = bright_streak + 1 if brightness >= min_brightness else 0
            camera_ready = bright_streak >= READY_FRAMES

            with state.lock:
                due = state.force or (time.time() - state.last_finish >= cfg.WEBCAM_INTERVAL_SECONDS)
                if not state.busy and due and camera_ready:
                    state.busy = True
                    state.force = False
                    start_question = state.question
                    start = True
                else:
                    start = False
            if start:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                threading.Thread(
                    target=_infer,
                    args=(model, state, Image.fromarray(rgb), start_question, cfg.IMAGE_MAX_PIXELS),
                    daemon=True,
                ).start()

            with state.lock:
                question, answer = state.question, state.answer
                fresh = state.answered_question == state.question
                busy, error = state.busy, state.error
            if error:
                shown_answer, status = f"Error: {error}", ""
            elif not camera_ready and not answer:
                shown_answer, status = "", "waiting for the camera to turn on..."
            elif not fresh:
                shown_answer, status = "", "thinking about the new question..." if busy else "waiting..."
            else:
                shown_answer, status = answer, "updating..." if busy else ""

            display = frame.copy()
            draw_overlay(display, question, shown_answer, status, typing, buffer)
            cv2.imshow(WINDOW_NAME, display)

            if cfg.SAVE_WEBCAM_VIDEO:
                if writer is None:
                    writer = _open_writer(cap, display, base_dir / cfg.WEBCAM_OUTPUT_PATH)
                writer.write(display)

            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if typing:
                if key in (13, 10):  # Enter
                    if buffer.strip():
                        with state.lock:
                            state.question = buffer.strip()
                            state.force = True
                    typing = False
                elif key == 27:  # Esc
                    typing = False
                elif key in (8, 127):  # Backspace
                    buffer = buffer[:-1]
                elif 32 <= key <= 126:
                    buffer += chr(key)
            else:
                if key in (ord("q"), 27):
                    break
                if key == ord("t"):
                    typing, buffer = True, ""
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"Saved recording to {base_dir / cfg.WEBCAM_OUTPUT_PATH}")
        cv2.destroyAllWindows()


def _open_writer(cap, sample_frame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 20.0
    height, width = sample_frame.shape[:2]
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))