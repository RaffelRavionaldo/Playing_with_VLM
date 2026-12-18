"""Writing the notes of a video (part by part, frames and audio). Used by VideoChatSession."""
from __future__ import annotations


from inputs.sources import fmt_time, get_video_duration, plan_chunks
from chat.prompts import (
    AUDIO_NOTES_PROMPT,
    CHUNK_NOTES_PREFIX,
    NOTES_PROMPT,
    NOTES_PROMPT_VISUAL,
    OMNI_SYSTEM_PROMPT,
)
from chat.text_utils import (
    text_message,
    text_part,
    tidy,
)


class VideoNotesMixin:
    """
    Writing the notes of a video: time windows, frames, the audio pass and the notes prompts.
    VideoChatSession (video_session.py) inherits it and adds the answering part.
    """

    def _frames_per_call(self) -> int:
        """Maximum number of frames sent to the model in one call (first pass)."""
        return getattr(self.cfg, "FRAMES_PER_CHUNK", None) or getattr(self.cfg, "VIDEO_MAX_FRAMES", 16)

    def _chunk_settings(self):
        """(chunk_seconds, overlap_seconds) for the time windows, or None = whole video in one call."""
        cfg = self.cfg
        if getattr(cfg, "ONE_GO", False):
            return None
        frames = getattr(cfg, "FRAMES_PER_CHUNK", None)
        if frames:
            seconds = frames / cfg.VIDEO_FPS
            return seconds, seconds * (getattr(cfg, "CHUNK_OVERLAP_RATIO", 0.0) or 0.0)
        seconds = getattr(cfg, "CHUNK_SECONDS", None)  # older config files
        if seconds:
            return seconds, getattr(cfg, "CHUNK_OVERLAP_SECONDS", 0.0) or 0.0
        return None

    def _chunk_plan(self) -> list[tuple]:
        """
        Time windows (start, end) in seconds. A window holds FRAMES_PER_CHUNK sampled frames
        (length = FRAMES_PER_CHUNK / VIDEO_FPS) and overlaps the previous one by CHUNK_OVERLAP_RATIO.
        [(None, None)] means "the whole video in one pass" (no chunking, a short video,
        or a video whose length cannot be read).
        """
        if self._plan is not None:
            return self._plan
        plan: list[tuple] = [(None, None)]
        settings = self._chunk_settings()
        if getattr(self.cfg, "ONE_GO", False):
            duration = get_video_duration(self.video_path)
            frames = self._frames_per_call()
            if duration:
                rate = frames / duration
                warning = (
                    "  (low: small details and the sound/frame timing suffer; ONE_GO = False splits long videos)"
                    if rate < 1.0 else ""
                )
                self.progress(
                    f"  one-go: the whole video ({fmt_time(duration)}) in one call, at most {frames} frames "
                    f"spread evenly, about {rate:.1f} fps{warning}"
                )
        elif settings:
            chunk_seconds, overlap_seconds = settings
            duration = get_video_duration(self.video_path)
            if duration is None:
                self.progress("  (could not read the video length, processing it in one piece)")
            elif duration > chunk_seconds * 1.25:
                plan = plan_chunks(duration, chunk_seconds, overlap_seconds)
                self.progress(
                    f"  video length {fmt_time(duration)}: split into {len(plan)} parts "
                    f"of up to {fmt_time(chunk_seconds)}"
                )
        self._plan = plan
        return plan

    @staticmethod
    def _label(window: tuple) -> str:
        return f"{fmt_time(window[0])}-{fmt_time(window[1])}"

    def _video_part(self, look: bool = False, window: tuple = (None, None)) -> dict:
        """Video input. `look=True` (re-watching for a detail) uses the higher-quality VIDEO_LOOK_* settings."""
        cfg = self.cfg
        if look:
            fps = getattr(cfg, "VIDEO_LOOK_FPS", cfg.VIDEO_FPS)
            max_frames = getattr(cfg, "VIDEO_LOOK_MAX_FRAMES", cfg.VIDEO_MAX_FRAMES)
            max_pixels = getattr(cfg, "VIDEO_LOOK_MAX_PIXELS", cfg.VIDEO_MAX_PIXELS)
        else:
            fps, max_frames, max_pixels = cfg.VIDEO_FPS, self._frames_per_call(), cfg.VIDEO_MAX_PIXELS
        part = {
            "type": "video",
            "video": str(self.video_path),
            "fps": fps,
            "max_frames": max_frames,
            "max_pixels": max_pixels,
        }
        start, end = window
        if start is not None and end is not None:
            part["video_start"] = start  # seconds; audio is cut to the same window
            part["video_end"] = end
        return part

    def _separate_audio(self) -> bool:
        """True: the sound is processed in its own pass; the frame passes run without audio."""
        return bool(self.cfg.USE_AUDIO_IN_VIDEO and getattr(self.cfg, "AUDIO_SEPARATE", True))

    def _audio_part(self) -> dict:
        return {"type": "audio", "audio": str(self.video_path)}

    def _generate_video(self, messages: list, **kwargs) -> str:
        """Run a frames pass; without sound when the audio has its own pass."""
        if self._separate_audio():
            kwargs["audio_in_video"] = False
        return self.model.generate(messages, **kwargs)

    def _listen(self, prompt: str, max_new_tokens: int | None = None) -> str:
        """Audio-only pass over the whole soundtrack. Returns "" if the audio cannot be read."""
        messages = [
            text_message("system", OMNI_SYSTEM_PROMPT),
            {"role": "user", "content": [self._audio_part(), text_part(prompt)]},
        ]
        try:
            return self.model.generate(messages, max_new_tokens=max_new_tokens).strip()
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise
            self.progress(f"  (could not read the audio: {type(exc).__name__}: {exc})")
            return ""

    def _notes_kwargs(self) -> dict:
        """Extra generation settings for the frame notes: a mild repetition penalty prevents loops."""
        penalty = getattr(self.cfg, "NOTES_REPETITION_PENALTY", 1.1)
        return {"repetition_penalty": penalty} if penalty and penalty != 1.0 else {}

    def _write_notes(self) -> str:
        separate = self._separate_audio()
        visual_prompt = NOTES_PROMPT_VISUAL if separate else NOTES_PROMPT
        self.audio_notes = ""

        if separate:
            self.progress("  listening to the audio ...")
            heard = self._listen(AUDIO_NOTES_PROMPT, self.cfg.NOTES_MAX_NEW_TOKENS)
            self.audio_notes = heard or "(no audio could be read)"

        plan = self._chunk_plan()
        if plan == [(None, None)]:
            text = self._generate_video(
                [
                    text_message("system", OMNI_SYSTEM_PROMPT),
                    {"role": "user", "content": [self._video_part(), text_part(visual_prompt)]},
                ],
                max_new_tokens=self.cfg.NOTES_MAX_NEW_TOKENS,
                **self._notes_kwargs(),
            )
            self.visual_notes = ("[VIDEO FRAMES]\n" if separate else "") + tidy(text)
        else:
            parts = []
            for index, window in enumerate(plan, 1):
                label = self._label(window)
                self.progress(f"  writing notes for part {index}/{len(plan)} ({label}) ...")
                prompt = (
                    CHUNK_NOTES_PREFIX.format(
                        index=index, total=len(plan), start=fmt_time(window[0]), end=fmt_time(window[1])
                    )
                    + visual_prompt
                )
                text = self._generate_video(
                    [
                        text_message("system", OMNI_SYSTEM_PROMPT),
                        {"role": "user", "content": [self._video_part(window=window), text_part(prompt)]},
                    ],
                    max_new_tokens=self.cfg.NOTES_MAX_NEW_TOKENS,
                **self._notes_kwargs(),
                )
                parts.append(f"[{label}]\n{tidy(text)}")
            self.visual_notes = "\n\n".join(parts)

        if separate:
            return "[AUDIO - speech and sounds of the whole video]\n" + self.audio_notes + "\n\n" + self.visual_notes
        return self.visual_notes

    def transcribe(self) -> str:
        """(Re)run the audio-only pass over the whole soundtrack and put the transcript into the notes."""
        heard = self._listen(AUDIO_NOTES_PROMPT, self.cfg.NOTES_MAX_NEW_TOKENS)
        self.audio_notes = heard or "(no audio could be read)"
        if not self.visual_notes:
            self.visual_notes = self.notes
        self.notes = (
            "[AUDIO - speech and sounds of the whole video]\n" + self.audio_notes + "\n\n" + self.visual_notes
        )
        self.save()
        return self.audio_notes

    def notes_with_details(self) -> str:
        text = self.notes
        if self.added_details:
            text += "\n\nAdditional details found later by re-watching the video:"
            for item in self.added_details:
                where = f" (found at {', '.join(item['where'])})" if item.get("where") else ""
                text += f"\n- Q: {item['question']}\n  A: {item['answer']}{where}"
        return text

    def _details_text(self) -> str:
        if not self.added_details:
            return ""
        text = "Additional details found later by re-watching the video:"
        for item in self.added_details:
            where = f" (found at {', '.join(item['where'])})" if item.get("where") else ""
            text += f"\n- Q: {item['question']}\n  A: {item['answer']}{where}"
        return text

    def _prompt_notes(self) -> str:
        """
        Notes as the model reads them: what is SEEN first, then the extra details, and the transcript of
        what was SAID last, closest to the question (a small model forgets what is far away).
        Sessions saved by older versions have no separate parts and use the combined notes.
        """
        if not (self.audio_notes and self.visual_notes):
            return self.notes_with_details()
        blocks = ["=== WHAT WAS SEEN (by time range) ===\n" + self.visual_notes]
        if self.added_details:
            blocks.append("=== EXTRA DETAILS ===\n" + self._details_text())
        blocks.append("=== WHAT WAS SAID AND HEARD (transcript of the whole video) ===\n" + self.audio_notes)
        return "\n\n".join(blocks)
