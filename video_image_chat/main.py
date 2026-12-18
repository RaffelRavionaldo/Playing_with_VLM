"""
main.py - command-line entry point for video_image_chat.

Examples (run from the video_image_chat/ folder):
    python main.py                                  # uses INPUT_SOURCE / INPUT_PATH from config.py
    python main.py --input samples/coffee.mp4       # chat about a video
    python main.py --input samples/photo.jpg        # chat about an image
    python main.py --source webcam                  # live webcam with on-screen chat
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from chat.session import ImageChatSession, VideoChatSession  # noqa: E402
from chat.storage import SessionStore  # noqa: E402
from inputs.sources import detect_media_type, resolve_path  # noqa: E402
from models import ModelHub  # noqa: E402

HELP_COMMON = """Commands:
  /load <path>   open another image or video
  /reset         clear the chat history (video notes are kept)
  /help          show this help
  /quit          exit"""

HELP_VIDEO = """  /look <question>   look at the video again for this question
  /notes             show the notes written about the video
  /listen [question] with no question: transcribe the soundtrack again and add it to the notes;
                     with a question: ask about the audio only"""


OOM_HELP = """CUDA out of memory.
Video memory grows very fast with (frames x pixels per frame) in ONE model call. In config.py lower
FRAMES_PER_CHUNK first, then VIDEO_MAX_PIXELS (first pass) or VIDEO_LOOK_MAX_FRAMES /
VIDEO_LOOK_MAX_PIXELS (re-examination). Values that should fit 8 GB:
    VIDEO_FPS = 2.0        FRAMES_PER_CHUNK = 8       VIDEO_MAX_PIXELS = 384 * 28 * 28
    VIDEO_LOOK_MAX_FRAMES = 6                          VIDEO_LOOK_MAX_PIXELS = 640 * 28 * 28"""


def is_out_of_memory(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def ask_yes_no(question: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    answer = input(f"{question} {suffix} ").strip().lower()
    if not answer:
        return default
    return answer.startswith("y")


def print_help(kind: str) -> None:
    print(HELP_COMMON)
    if kind == "video":
        print(HELP_VIDEO)


def start_session(path, hub: ModelHub, store: SessionStore):
    """Create a session for an image/video, resuming a saved one if the user wants."""
    path = resolve_path(path)
    kind = detect_media_type(path)
    if kind == "video":
        session = VideoChatSession(path, hub.video(), store, config)
    else:
        session = ImageChatSession(path, hub.image(), store, config)

    saved = store.load(path)
    if saved:
        if saved.get("source_file") != path.name:
            print(
                f"Warning: {store.path_for(path).name} belongs to another file "
                f"({saved.get('source_file')}). It will be overwritten."
            )
        elif saved.get("type") == kind:
            turns = len(saved.get("history", [])) // 2
            if ask_yes_no(f"Found a saved session for {path.name} ({turns} turns). Resume it?"):
                session.resume(saved)
                print(f"Resumed. Type your question, or /help.")
                return session

    print(f"Processing {kind} {path.name} ...")
    started = time.time()
    answer = session.start_new()
    print(f"\nAssistant> {answer}\n[{time.time() - started:.1f}s]  Session saved to {store.path_for(path)}")
    return session


def chat_loop(session, hub: ModelHub, store: SessionStore):
    """Return a new file path if the user typed /load, otherwise None (quit)."""
    tip = "  Tip: /look <question> makes the model watch the video again." if session.kind == "video" else ""
    print("Type your question, or /help for commands." + tip)
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not line:
            continue

        if line.startswith("/"):
            command, _, argument = line[1:].partition(" ")
            command, argument = command.lower(), argument.strip()
            if command in ("quit", "exit", "q"):
                return None
            if command == "help":
                print_help(session.kind)
            elif command == "reset":
                session.reset_history()
                print("Chat history cleared.")
            elif command == "load":
                if not argument:
                    print("Usage: /load <path>")
                    continue
                try:
                    new_path = resolve_path(argument)
                    detect_media_type(new_path)
                except (FileNotFoundError, ValueError) as exc:
                    print(exc)
                    continue
                return new_path
            elif command == "listen" and session.kind == "video":
                started = time.time()
                print("(listening ...)")
                if argument:
                    print(f"\nAssistant> {session.listen(argument)}")
                else:
                    print(f"\nTranscript (saved to the notes):\n{session.transcribe()}")
                print(f"[{time.time() - started:.1f}s]")
            elif command == "notes" and session.kind == "video":
                print(session.notes_with_details())
            elif command == "look" and session.kind == "video":
                if not argument:
                    print("Usage: /look <question>")
                    continue
                started = time.time()
                print("(watching the video again ...)")
                try:
                    answer, note = session.look(argument)
                except Exception as exc:
                    if not is_out_of_memory(exc):
                        raise
                    from models.loading import free_memory

                    free_memory()
                    print(OOM_HELP)
                    continue
                print(f"\nAssistant> {answer}\n[{time.time() - started:.1f}s]" + (f"  ({note})" if note else ""))
            else:
                print("Unknown command. Type /help.")
            continue

        started = time.time()
        print("(thinking ...)")
        try:
            answer, note = session.ask(line)
        except Exception as exc:
            if not is_out_of_memory(exc):
                raise
            from models.loading import free_memory

            free_memory()
            print(OOM_HELP)
            continue
        print(f"\nAssistant> {answer}")
        print(f"[{time.time() - started:.1f}s]" + (f"  ({note})" if note else ""))


def run_files(first_path, hub: ModelHub, store: SessionStore) -> None:
    next_path = first_path
    while next_path:
        session = start_session(next_path, hub, store)
        next_path = chat_loop(session, hub, store)


def run_webcam_mode(hub: ModelHub) -> None:
    from inputs.webcam import run_webcam

    run_webcam(hub.image(), config, BASE_DIR)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with images, videos and your webcam.")
    parser.add_argument("--source", choices=["file", "webcam"], help="overrides INPUT_SOURCE in config.py")
    parser.add_argument("--input", help="image or video path, overrides INPUT_PATH in config.py")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source or config.INPUT_SOURCE
    hub = ModelHub(config)
    store = SessionStore(BASE_DIR / config.OUTPUT_JSON_DIR)

    try:
        if source == "webcam":
            run_webcam_mode(hub)
        else:
            run_files(args.input or config.INPUT_PATH, hub, store)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Error: {exc}")
    except Exception as exc:
        if is_out_of_memory(exc):
            sys.exit(OOM_HELP)
        raise


if __name__ == "__main__":
    main()