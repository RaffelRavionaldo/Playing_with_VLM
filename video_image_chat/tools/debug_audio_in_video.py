"""
debug_audio_in_video.py - find out why speech is (not) heard when sound and frames go in together.

Loads the video model ONCE and runs seven small experiments on the SAME video, then prints what the
model wrote for each, and whether it contains a keyword you expect to be spoken.

    python tools/debug_audio_in_video.py samples/test_video.mp4 --word poco

Cases F and G cut out ONE time window of the video (default 3.2-7.2 s, change it with --window so
that it covers the moment the speech is said), the way the notes are made part by part.

Reading the result:
    A works, C does not   -> our settings or prompt hurt the audio (fps, frames, resolution, wording)
    D works, C does not   -> the processor assumed 2 fps while we sampled at another rate (audio and
                             frames were misaligned); then the fix is to pass the real fps to the processor
    C works, F does not   -> cutting a window (video_start / video_end) loses the speech: do not make
                             notes part by part with sound inside; use AUDIO_SEPARATE = True
    F fails, H works      -> the window was sampled at a rate the processor did not expect (5 fps instead
                             of its assumed 2 fps); the fix is to tell it the real rate (PASS_FPS_TO_PROCESSOR,
                             on by default in this project)
    F fails, J works      -> the same, avoided by sampling the window at 2 fps
    F works, G does not   -> the notes prompt is too busy for the model to also write the speech
    F and G work          -> AUDIO_SEPARATE = False can be used with parts
    E works, A-D do not   -> the model hears the soundtrack only when it is its own input:
                             keep AUDIO_SEPARATE = True
    nothing works         -> the soundtrack itself is not read (ffmpeg, audio track, library versions)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from chat.prompts import CHUNK_NOTES_PREFIX, NOTES_PROMPT  # noqa: E402
from inputs.sources import fmt_time, resolve_path  # noqa: E402

SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
ASK = "Write down, word for word, what the person says in this video."


def run_case(vm, messages, use_audio, processor_fps=False, max_new_tokens=160):
    """Same steps as VideoModel.generate, with an option to tell the processor the real sample fps."""
    import torch
    from qwen_omni_utils import process_mm_info

    text = vm.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    extra = {}
    if processor_fps:
        audios, images, videos, video_kwargs = process_mm_info(
            messages, use_audio_in_video=use_audio, return_video_kwargs=True
        )
        sample_fps = (video_kwargs.get("fps") or [None])[0]
        print(f"      real sample fps of the frames: {sample_fps}")
        extra = {"do_sample_frames": False}
        if sample_fps:
            extra["fps"] = sample_fps  # the processor otherwise assumes 2.0
    else:
        audios, images, videos = process_mm_info(messages, use_audio_in_video=use_audio)

    inputs = vm.processor(
        text=text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=use_audio, **extra,
    )
    inputs = inputs.to(vm.input_device).to(vm.dtype)
    with torch.inference_mode():
        output = vm.generator.generate(
            **inputs, use_audio_in_video=use_audio, max_new_tokens=max_new_tokens,
            do_sample=False, eos_token_id=vm.eos_token_id, pad_token_id=vm.pad_token_id,
        )
    if isinstance(output, tuple):
        output = output[0]
    prompt_ids = inputs["input_ids"]
    n = prompt_ids.shape[1]
    if output.shape[1] >= n and torch.equal(output[0, :n], prompt_ids[0]):
        output = output[:, n:]
    return vm.processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", nargs="?", default=config.INPUT_PATH)
    parser.add_argument("--word", default="poco", help="a word you expect to be spoken in the video")
    parser.add_argument("--window", nargs=2, type=float, default=[3.2, 7.2], metavar=("START", "END"),
                        help="time window in seconds for cases F and G (default 3.2 7.2)")
    args = parser.parse_args()
    path = str(resolve_path(args.video))

    from models.video_model import VideoModel

    vm = VideoModel(config)
    small = 360 * 28 * 28
    ours = {
        "type": "video", "video": path, "fps": config.VIDEO_FPS,
        "max_frames": getattr(config, "FRAMES_PER_CHUNK", None) or config.VIDEO_MAX_FRAMES,
        "max_pixels": config.VIDEO_MAX_PIXELS,
    }
    system = {"role": "system", "content": [{"type": "text", "text": SYSTEM}]}

    def user(*content):
        return [system, {"role": "user", "content": list(content)}]

    text = {"type": "text", "text": ASK}
    cases = [
        ("A  frames + audio together, NO text prompt (like the Hugging Face example), library defaults",
         user({"type": "video", "video": path, "max_pixels": small}), True, False),
        ("B  frames + audio together, with a text question, library defaults",
         user({"type": "video", "video": path, "max_pixels": small}, text), True, False),
        ("C  like B, but with OUR video settings (this is what AUDIO_SEPARATE = False does)",
         user(ours, text), True, False),
        ("D  like C, but the processor is told the real sample fps",
         user(ours, text), True, True),
        ("E  audio only, as its own input (this is what AUDIO_SEPARATE = True does)",
         user({"type": "audio", "audio": path}, text), False, False),
    ]
    w0, w1 = args.window
    windowed = dict(ours, video_start=w0, video_end=w1)
    notes_text = {
        "type": "text",
        "text": CHUNK_NOTES_PREFIX.format(index=2, total=3, start=fmt_time(w0), end=fmt_time(w1)) + NOTES_PROMPT,
    }
    cases += [
        (f"F  like C, but only the window {w0}-{w1} s (video_start / video_end), focused question",
         user(windowed, text), True, False),
        ("G  like F, but with this project's real in-video notes prompt (what AUDIO_SEPARATE = False asks)",
         user(windowed, notes_text), True, False),
    ]
    at_two_fps = dict(windowed, fps=2.0, max_frames=8)
    cases += [
        ("H  like F, but the processor is told the real sample fps",
         user(windowed, text), True, True),
        ("I  like G, but the processor is told the real sample fps",
         user(windowed, notes_text), True, True),
        ("J  like F, sampled at 2 fps (the rate the processor assumes), processor not told",
         user(at_two_fps, text), True, False),
    ]
    summary = []
    for name, messages, use_audio, processor_fps in cases:
        print(f"\n=== {name}")
        started = time.time()
        try:
            answer = run_case(vm, messages, use_audio, processor_fps)
        except Exception as exc:  # keep going: a failing case is itself a result
            answer = f"(error) {type(exc).__name__}: {exc}"
        heard = args.word.lower() in answer.lower()
        print(f"    [{time.time() - started:.1f}s] {'HEARD' if heard else 'not heard'} '{args.word}'")
        print("    " + answer.replace("\n", "\n    "))
        summary.append((name.split("  ")[0], heard))
    print("\n=== summary:", ", ".join(f"{k}: {'heard' if v else 'not heard'}" for k, v in summary))


if __name__ == "__main__":
    main()
