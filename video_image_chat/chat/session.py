"""
Chat sessions for video and image inputs.

Video: the video is processed once into detailed text notes. Follow-up questions are
answered from the notes + chat history (fast, low memory). If the notes do not contain
the answer, the video is processed again and the new detail is added to the notes.

Image: the image is sent with every turn (cheap compared to video).
"""
from __future__ import annotations

import difflib
import re
from datetime import datetime
from pathlib import Path

from inputs.sources import fmt_time, get_video_duration, plan_chunks

MAX_HISTORY_TURNS = 10  # fallback; config.MAX_HISTORY_TURNS overrides it


def history_limit(cfg) -> int:
    """Number of Q/A pairs kept in the prompt: config.MAX_HISTORY_TURNS if set, else the default above."""
    return int(getattr(cfg, "MAX_HISTORY_TURNS", MAX_HISTORY_TURNS))
"""Number of question/answer pairs kept in the prompt. Older turns stay in the JSON file only."""

NOT_IN_NOTES = "NOT_IN_NOTES"
"""Word the model must answer with when the notes cannot answer the question."""

NOT_VISIBLE = "NOT_VISIBLE"
"""Word the model must answer with when even the video does not show or say what is asked."""

REFUSAL_MARKERS = (
    "can't see", "cannot see", "can not see", "can't describe", "cannot describe",
    "unable to", "not able to", "i'm not sure", "i am not sure", "i don't know", "i do not know",
    "don't have the ability", "do not have the ability", "no ability",
    "can't determine", "cannot determine", "can't tell", "cannot tell", "can't find", "cannot find",
    "couldn't find", "from the notes", "not clear", "unclear", "not visible",
    "do not contain", "does not contain", "don't contain", "doesn't contain", "not contain", "no mention",
    "already looked", "i have already", "based on the notes", "the information i have", "notes i have",
    "not described", "no description", "not shown", "not available", "not listed",
    "not mentioned", "doesn't mention", "does not mention", "not in the notes", "no information",
    "not specified", "not provided", "not stated",
    "tidak bisa", "tidak dapat", "tidak tahu", "tidak yakin", "tidak terlihat",
    "tidak disebutkan", "tidak ada informasi", "tidak dapat menentukan", "tidak jelas",
)
"""A small model often refuses in plain words instead of using the NOT_IN_NOTES / NOT_VISIBLE keywords."""


FILLER_MARKERS = (
    "i will look", "i'll look", "let me look", "let me check", "feel free to ask", "any other questions",
    "i am sure", "i'm sure", "of course", "sure,", "as an ai",
)
"""Chatty replies that carry no evidence ("I will look again.", "Yes, I am sure.")."""


def looks_like_filler(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in FILLER_MARKERS)


def is_useful_evidence(text: str) -> bool:
    """False for a miss (sentinel, refusal), chatty filler, or something too short to be a fact (under 6 characters). A short real answer such as "Poco X7 Pro" must pass."""
    cleaned = text.strip()
    if len(cleaned) < 6:
        return False
    return not (
        NOT_VISIBLE in cleaned.upper() or looks_like_refusal(cleaned) or looks_like_filler(cleaned)
    )


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def copied_share(text: str, source: str) -> float:
    """Share of the words of `text` that also stand in the same order in `source` (1.0 = a pure copy)."""
    a, b = _words(text), _words(source)
    if not a or not b:
        return 0.0
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks if block.size >= 3) / len(a)


def is_copy(text: str, sources: list[str], min_words: int = 25, share: float = 0.8) -> bool:
    """
    True when a long text is mostly a copy of one of the sources. A small model that is given the same
    paragraph several times (notes, extra details, its own last answer) tends to repeat it for every
    question. Short texts are never judged a copy: "Yes, the person was wearing glasses." may repeat.
    """
    if len(_words(text)) < min_words:
        return False
    return any(copied_share(text, source) >= share for source in sources if source)


def looks_like_refusal(text: str) -> bool:
    """True for short answers such as "I can't see the design" (long answers are never treated as refusals)."""
    lowered = text.lower()
    return len(lowered) < 250 and any(marker in lowered for marker in REFUSAL_MARKERS)


NOTE_FOUND = "not in the notes: watched the video again and saved the detail"
NOTE_NOT_FOUND = "watched the video again, but could not see or hear that clearly enough"

OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

NOTES_PROMPT = (
    "Write detailed, factual notes about this video that will be used later to answer questions without "
    "watching it again. Describe, in time order: the setting and background; every person (appearance, "
    "clothing); objects with their colors, materials and brands if visible; actions and gestures; and any "
    "on-screen text. If several similar objects or people appear (for example two phones), describe each one "
    "separately and say which one comes first, second, and so on. "
    "Write at most about 12 short factual sentences and do not repeat yourself. Then add a "
    "last line that starts with \"SAID:\" and quote every spoken word you can make out, exactly as heard, "
    "paying special attention to names, brands, model names and numbers. Do not guess about things you "
    "cannot see or hear."
)

NOTES_PROMPT_VISUAL = (
    "Watch the whole video carefully. Write detailed, factual notes that will be used later to answer "
    "questions without watching the video again. Include, in time order: the setting and background; "
    "every person (appearance, clothing); objects with their colors, materials, patterns, brands and any "
    "text or logos if visible; actions and gestures; and any on-screen text. If several similar objects or "
    "people appear (for example two phones), describe each one separately and say which one comes first, "
    "second, and so on. The sound is handled "
    "separately, so do not describe speech or sounds. Be specific, write at most about 10 short "
    "factual sentences, do not repeat yourself, and do not guess about things you cannot see."
)

AUDIO_NOTES_PROMPT = (
    "Listen carefully to the audio. First write everything that is said as a word-for-word transcript, "
    "in the language it is spoken. Pay special attention to names, brands, model names, numbers and "
    "spelled-out words, and write them exactly as heard. Then briefly describe the tone of voice and "
    "any other sounds (music, noise, objects). If nobody speaks, say so."
)

AUDIO_QUESTION_TEMPLATE = (
    "Listen carefully to the audio of this video. Report the exact words that are said (in quotes) or the "
    "sounds that are heard and that are relevant to the question below, in one or two plain sentences. "
    "Never just repeat or agree with the question and never guess. If nothing in the audio is relevant, "
    "reply with exactly the single word {not_visible} and nothing else.\n\n"
    "{context}Question: {question}"
)

IMAGE_SYSTEM_PROMPT = (
    "You answer questions about the image you are given. Describe what is visible, including the clothing, "
    "hair and facial features of people when asked. Never try to say who a real person is."
)

ANSWER_FROM_NOTES_INSTRUCTION = (
    "You are answering questions about a video that you watched earlier. Below are your notes about it. "
    "Answer the user's questions using only these notes, and keep the answer concise. "
    "The notes hold two kinds of information: descriptions of what is SEEN (by time range) and a "
    "transcript of what was SAID and heard. Use both: a name, brand or number may appear only in the "
    "transcript, and a design or color may appear only in the descriptions. "
    "When asked to describe the video, write a short summary of 3 to 5 sentences that also gives the gist "
    "of what was said, and merge repeated information (the time ranges in the notes overlap). "
    "Always reply in the language of the user's latest message (for example, reply in Indonesian "
    "if the message is written in Indonesian). "
    "If the notes do not contain the information needed, or if the user asks you to look again, "
    "try again, zoom in or check the video, reply with exactly the single word {sentinel} and nothing else. "
    "Never write sentences such as \"I can't determine this from the notes\" or \"I cannot see the video\": "
    "reply with {sentinel} instead, and the video will be watched again.\n\n"
    "=== VIDEO NOTES ===\n{notes}\n=== END OF NOTES ==="
)

CHUNK_NOTES_PREFIX = (
    "This clip is part {index} of {total} of a longer video and covers {start} to {end} of it. "
    "Describe only what happens in this clip. "
)

MERGE_TEMPLATE = (
    "Different parts of a video were checked for this question: {question}\n"
    "Evidence per time range (overlapping ranges can repeat the same thing):\n{answers}\n\n"
    "Combine the evidence into one short description (one to three sentences). "
    "Do not add anything that is not in the evidence, and do not answer with only yes or no."
)

VERIFY_TEMPLATE = (
    "Check whether an answer really gives what the question asks for. An answer about something else, "
    "or one that only mentions related facts, is NO.\n\n"
    "Question: What is the brand of the phone?\nAnswer: The phone has a Spider-Man design.\nVerdict: NO\n\n"
    "Question: What color is the shirt?\nAnswer: The shirt is green.\nVerdict: YES\n\n"
    "Question: How about the nose?\nAnswer: The person is wearing glasses.\nVerdict: NO\n\n"
    "Question: {question}\nAnswer: {answer}\nVerdict:"
)

MULTI_PART_WORDS = (
    "difference", "different", "compare", "comparison", "both", "each", "every", "all ", "how many", "list",
    "perbedaan", "beda", "bandingkan", "dibandingkan", "kedua", "semua", "setiap", "berapa banyak", "daftar",
)
"""Words that mean the answer needs evidence from SEVERAL parts, so the search must not stop at the first hit."""


LOOK_REQUEST_MARKERS = (
    "look again", "looking again", "looking it", "look at it", "look at the video", "check again",
    "check the video", "try again", "watch again", "zoom", "are you sure", "i was ask", "i asked about",
    "not what i asked", "that's not what", "that is not what",
    "coba lagi", "lihat lagi", "periksa lagi", "cek lagi", "bukan itu", "aku tanya", "saya tanya", "yakin?",
)
"""Messages that ask to look again or complain about the last answer: the video is examined right away."""


def wants_new_look(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in LOOK_REQUEST_MARKERS)


def clean_repeats(text: str) -> str:
    """
    Remove sentences that repeat an earlier one (a small model can get stuck in a loop such as
    "There is a small white object on the table." x 30). If a loop was removed and the text stops in the
    middle of a sentence, that cut-off tail is removed too. Text without repeats is returned unchanged.
    """
    seen: set[str] = set()
    removed = False
    lines_out: list[str] = []
    for line in text.split("\n"):
        kept: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
            key = re.sub(r"\W+", " ", sentence.lower()).strip()
            if not key:
                continue
            if key in seen:
                removed = True
                continue
            seen.add(key)
            kept.append(sentence)
        lines_out.append(" ".join(kept) if kept else ("" if line.strip() else line))
    if not removed:
        return text
    cleaned = "\n".join(lines_out).strip()
    if cleaned and not re.search(r"[.!?\"')\]]$", cleaned):
        cleaned = re.sub(r"[^.!?\n]*$", "", cleaned).rstrip()
    return cleaned


FILLER_CLOSERS = (
    "feel free to ask", "feel free to let me know", "any other questions", "let me know if", "hope this helps",
)


def strip_closers(text: str) -> str:
    """Remove chatty closers such as "If you have any other questions, feel free to ask." (never returns "")."""
    kept = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence and not any(closer in sentence.lower() for closer in FILLER_CLOSERS)
    ]
    return " ".join(kept).strip() or text.strip()


def tidy(text: str) -> str:
    """A model reply without loops and without chatty closers."""
    return strip_closers(clean_repeats(text.strip()))


STOPWORDS = {
    "what", "which", "does", "doing", "look", "looks", "like", "describe", "tell", "show", "please", "video",
    "person", "user", "there", "their", "them", "these", "those", "have", "with", "from", "about", "more",
    "specific", "kind", "type", "can", "could", "you", "your", "that", "this", "the", "are", "was", "were",
    "how", "again", "try", "also", "apa", "yang", "dari", "dengan", "tolong", "jelaskan", "seperti",
}


def key_terms(text: str) -> list[str]:
    """First 4 letters of the meaningful words of a question: "nose", "lips", "bran" (brand), "phon"."""
    words = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return sorted({word[:4] for word in words if word not in STOPWORDS})


def mentions_topic(topic: str, evidence: str) -> bool:
    """True when the evidence uses a meaningful word of the topic (or the topic has none)."""
    terms = key_terms(topic)
    lowered = evidence.lower()
    return not terms or any(term in lowered for term in terms)


def needs_all_parts(text: str) -> bool:
    lowered = f" {text.lower()} "
    return any(word in lowered for word in MULTI_PART_WORDS)


REWRITE_TEMPLATE = (
    "Rewrite the user's latest message as ONE short, neutral, standalone question about the video. "
    "Use the earlier exchange only to resolve words such as \"it\", \"that\", \"they\" or \"again\". "
    "Such a word refers to the subject of the MOST RECENT exchange (the last question and its answer), "
    "not to an older one. Name that subject in the new question (for example, if the last exchange was "
    "about a hat, \"what color is it?\" becomes \"What color is the hat?\"). "
    "Remove opinions, claims and assumptions (for example \"are you sure? he has a nose\" becomes "
    "\"What does his nose look like?\"). Output only the question.\n\n"
    "Earlier exchange (oldest first):\n{earlier}\n\nLatest message: {question}"
)

LISTEN_MISS_MESSAGE = "I listened to the audio again, but nothing in it answers that."

NOT_FOUND_MESSAGE = "I watched the video again, but I could not see or hear that clearly enough to answer."

VIDEO_QUESTION_TEMPLATE = (
    "Watch the video closely (check every frame, including small objects and details){listen}. "
    "Find what is relevant to the question below and describe it with concrete visible details "
    "(shape, size, color, position, text) in one or two plain sentences. Your answer must name the thing "
    "the question is about (for example the nose, the lips or the logo). Report only what you actually see: "
    "never just repeat or agree with the question, never answer with only yes or no, and do not talk about "
    "yourself. If a detail is small, partly hidden or blurry, still describe your best observation and say "
    "how sure you are. If you cannot give concrete details, or the video contains nothing relevant, reply "
    "with exactly the single word {not_visible} and nothing else.\n\n"
    "{context}Question: {question}"
)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def text_message(role: str, text: str) -> dict:
    return {"role": role, "content": [text_part(text)]}


def trim_turns(turns: list[dict], max_turns: int, keep_first_pair: bool = False) -> list[dict]:
    """Keep the last `max_turns` Q/A pairs (plus the very first pair if requested)."""
    keep = 2 * max_turns + 1  # the last item is the new question
    if len(turns) <= keep:
        return turns
    tail = turns[-keep:]
    if tail and tail[0]["role"] != "user":
        tail = tail[1:]
    return (turns[:2] + tail) if keep_first_pair else tail


class VideoChatSession:
    kind = "video"

    def __init__(self, video_path, model, store, cfg, progress=print):
        self.video_path = Path(video_path)
        self.model = model
        self.store = store
        self.cfg = cfg
        self.progress = progress
        self.notes = ""
        self.audio_notes = ""    # transcript of the whole soundtrack (separate audio pass)
        self.visual_notes = ""   # descriptions of the frames, by time range
        self.added_details: list[dict] = []
        self.history: list[dict] = []
        self.created_at = _now()
        self._plan: list[tuple] | None = None

    @property
    def source_name(self) -> str:
        return self.video_path.name

    # ------------------------------------------------------------------ lifecycle
    def start_new(self) -> str:
        """Process the video into notes (part by part for longer videos), then answer DEFAULT_PROMPT."""
        self.notes = self._write_notes()
        self.save()
        answer, _ = self.ask(self.cfg.DEFAULT_PROMPT)
        return answer

    def resume(self, data: dict) -> None:
        self.notes = data.get("notes", "")
        self.audio_notes = data.get("audio_notes", "")
        self.visual_notes = data.get("visual_notes", "")
        self.added_details = data.get("added_details", [])
        self.history = data.get("history", [])
        self.created_at = data.get("created_at", self.created_at)

    # ------------------------------------------------------------------ chat
    def ask(self, question: str) -> tuple[str, str]:
        """
        Answer from the notes; if they are not enough, look at the video again.
        Returns (answer, note); note explains what happened ("" for a normal answer).
        """
        if wants_new_look(question):
            answer, note = self._re_examine(question)
            self._record(question, answer)
            return answer, note
        answer = tidy(self.model.generate(self._text_messages(question)))
        note = ""
        if (
            NOT_IN_NOTES in answer.upper()
            or looks_like_refusal(answer)
            or self._repeats_earlier_answer(question, answer)
            or not self._answers_question(question, answer)
        ):
            answer, note = self._re_examine(question)
        if question == self.cfg.DEFAULT_PROMPT:
            answer = self._with_speech(answer)
        self._record(question, answer)
        return answer, note

    def _with_speech(self, summary: str, limit: int = 400) -> str:
        """
        Add what was said to the summary, copied from the transcript. A small model often writes a
        summary of the pictures and says "some background noise" even though the transcript holds
        the words, so the speech is not left to its summary.
        """
        heard = tidy(self.audio_notes or "")
        if not heard or heard.startswith("(no audio"):
            return summary
        if len(heard) > limit:
            cut = heard[:limit]
            end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
            heard = cut[: end + 1] if end > 0 else cut.rstrip() + " ..."
        return f"{summary}\n\nWhat was said and heard: {heard}"

    def _answers_question(self, question: str, answer: str) -> bool:
        """
        A small model often answers with the nearest fact it has (the phone's design when asked for its
        brand). A short YES/NO check catches that. It never blocks on doubt: any unclear reply, an error
        or VERIFY_ANSWERS = False counts as "yes". The default prompt (a summary) is not checked.
        """
        if not getattr(self.cfg, "VERIFY_ANSWERS", True) or question == self.cfg.DEFAULT_PROMPT:
            return True
        prompt = VERIFY_TEMPLATE.format(question=question, answer=answer)
        try:
            verdict = self.model.generate(
                [text_message("system", OMNI_SYSTEM_PROMPT), text_message("user", prompt)],
                max_new_tokens=4,
            )
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise
            return True
        match = re.match(r"\W*(yes|no)\b", verdict.strip(), re.IGNORECASE)
        return not (match and match.group(1).lower() == "no")

    def look(self, question: str) -> tuple[str, str]:
        """Force a new look at the video (the /look command)."""
        answer, note = self._re_examine(question)
        self._record(question, answer)
        return answer, note

    def _re_examine(self, question: str) -> tuple[str, str]:
        """
        Collect evidence from the video (and audio), add it to the notes, then answer the question
        from the updated notes. Answering from the notes keeps yes/no and negative questions
        ("it's not Spider-Man?") consistent with the evidence.
        """
        topic = self._topic_for(question)
        if topic != question:
            self.progress(f"  looking for: {topic}")
        evidence, found = self._look_at_video(question, topic)
        if not found:
            return evidence, NOTE_NOT_FOUND
        # "can you looking it?" is no question: answer the neutral topic instead
        final_question = topic if wants_new_look(question) else question
        answer = tidy(self.model.generate(self._text_messages(final_question)))
        if (
            not answer
            or NOT_IN_NOTES in answer.upper()
            or looks_like_refusal(answer)
            or self._repeats_earlier_answer(final_question, answer)
        ):
            answer = evidence
        return answer, NOTE_FOUND

    def reset_history(self) -> None:
        self.history = []
        self.save()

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

    def listen(self, question: str) -> str:
        """Ask a question about the soundtrack only (the /listen command)."""
        heard = self._listen(
            AUDIO_QUESTION_TEMPLATE.format(not_visible=NOT_VISIBLE, context="", question=question)
        )
        if not heard or not is_useful_evidence(heard):
            return LISTEN_MISS_MESSAGE
        return heard

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "type": "video",
            "source_file": self.video_path.name,
            "source_path": str(self.video_path),
            "model": self.cfg.VIDEO_MODEL,
            "created_at": self.created_at,
            "updated_at": _now(),
            "parts": self._plan if self._plan and self._plan != [(None, None)] else None,
            "notes": self.notes,
            "audio_notes": self.audio_notes,
            "visual_notes": self.visual_notes,
            "added_details": self.added_details,
            "history": self.history,
        }

    def save(self) -> None:
        self.store.save(self.video_path, self.to_dict())

    # ------------------------------------------------------------------ video parts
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

    # ------------------------------------------------------------------ audio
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

    # ------------------------------------------------------------------ notes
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

    # ------------------------------------------------------------------ answering
    def _look_turns(self) -> int:
        """How many earlier Q/A pairs go into a look at the video (config.LOOK_CONTEXT_TURNS, default 3)."""
        return max(1, min(10, int(getattr(self.cfg, "LOOK_CONTEXT_TURNS", 3))))

    def _recent_context(self) -> str:
        """
        The last few question/answer pairs, put in front of a question that is sent to the video or the
        audio. They only tell the model what words such as "it" or "the case" refer to; the prompt
        says the answer must still come from the video.
        """
        if not self.history:
            return ""
        return (
            "Earlier in this chat (use it only to understand what the question refers to; "
            "the answer must come from the video, not from this):\n"
            + self._recent_exchange(self._look_turns())
            + "\n\n"
        )

    def _recent_exchange(self, pairs: int = 3, last_chars: int = 160, older_chars: int = 60) -> str:
        """
        The last `pairs` question/answer pairs as short lines. The newest answer is kept longer than the
        older ones so the model leans to the latest subject.
        """
        turns = [t for t in self.history if t["role"] in ("user", "assistant")]
        turns = turns[-2 * pairs:]
        lines: list[str] = []
        for index, turn in enumerate(turns):
            text = " ".join(str(turn["content"]).split())
            if turn["role"] == "assistant":
                limit = last_chars if index >= len(turns) - 1 else older_chars
                if len(text) > limit:
                    text = text[:limit].rstrip() + " ..."
                lines.append(f"- Answer: {text}")
            else:
                lines.append(f"- Question: {text}")
        return "\n".join(lines) if lines else "(none)"

    def _topic_for(self, question: str) -> str:
        """
        The question that is searched for in the video. A normal question is used exactly as typed.
        Only a message such as "look again" or "are you sure?" is rewritten into a neutral question,
        because there is no real question in it (or it contains a claim the model would just agree with).
        """
        return self._standalone_question(question) if wants_new_look(question) else question

    def _text_messages(self, question: str) -> list[dict]:
        context = ANSWER_FROM_NOTES_INSTRUCTION.format(
            sentinel=NOT_IN_NOTES, notes=self._prompt_notes()
        )
        messages = [
            text_message("system", OMNI_SYSTEM_PROMPT),
            text_message("user", context),
            text_message("assistant", "Understood. I will answer only from these notes."),
        ]
        turns = self.history + [{"role": "user", "content": question}]
        for turn in trim_turns(turns, history_limit(self.cfg)):
            messages.append(text_message(turn["role"], turn["content"]))
        return messages

    def _standalone_question(self, question: str) -> str:
        """
        Turn a follow-up such as "please look again" or "are you sure? he has a nose" into a neutral,
        self-contained question, so the video is searched for the topic and not for the user's claim.
        Falls back to the original message when the rewrite is unusable.
        """
        if not getattr(self.cfg, "REWRITE_FOLLOWUPS", True):
            return question
        earlier = self._recent_exchange(self._look_turns())
        prompt = REWRITE_TEMPLATE.format(earlier=earlier, question=question)
        try:
            rewritten = self.model.generate(
                [text_message("system", OMNI_SYSTEM_PROMPT), text_message("user", prompt)],
                max_new_tokens=60,
            )
        except Exception as exc:
            if "out of memory" in str(exc).lower():
                raise
            return question
        lines = rewritten.strip().splitlines()
        rewritten = lines[0].strip().strip('"') if lines else ""
        if not rewritten or len(rewritten) > 200 or NOT_IN_NOTES in rewritten.upper() or looks_like_refusal(rewritten):
            return question
        return rewritten

    def _look_at_video(self, question: str, topic: str | None = None) -> tuple[str, bool]:
        """
        Look for evidence in the video, part by part, and stop at the first part that has it
        (LOOK_STOP_AT_FIRST_HIT). Only if the frames show nothing and the soundtrack has its own
        pass, the audio is listened to again. Returns (evidence, found_something).
        """
        plan = self._chunk_plan()
        if topic is None:
            topic = self._topic_for(question)
        context = self._recent_context()
        separate = self._separate_audio()
        listen = "" if separate else " and listen to its audio"
        stop_early = getattr(self.cfg, "LOOK_STOP_AT_FIRST_HIT", True) and not (
            needs_all_parts(question) or needs_all_parts(topic)
        )
        found: list[tuple[str, str]] = []

        for index, window in enumerate(plan, 1):
            label = self._label(window) if window[0] is not None else ""
            if len(plan) > 1:
                self.progress(f"  looking at part {index}/{len(plan)} ({label}) ...")
            prompt = VIDEO_QUESTION_TEMPLATE.format(
                not_visible=NOT_VISIBLE, context=context, question=topic, listen=listen
            )
            if label:
                prompt = f"(This clip covers {label} of a longer video.)\n" + prompt
            messages = [
                text_message("system", OMNI_SYSTEM_PROMPT),
                {"role": "user", "content": [self._video_part(look=True, window=window), text_part(prompt)]},
            ]
            answer = tidy(self._generate_video(messages))
            if not self._evidence_ok(topic, answer):
                shown = " ".join(answer.split())
                self.progress(f"  (part {index} did not help: {shown[:90]}{'...' if len(shown) > 90 else ''})")
                continue
            found.append((label, answer))
            if stop_early:
                break

        if separate and not found:
            self.progress("  listening to the audio again ...")
            heard = self._listen(
                AUDIO_QUESTION_TEMPLATE.format(not_visible=NOT_VISIBLE, context=context, question=topic)
            )
            if heard and self._evidence_ok(topic, heard):
                found.append(("audio", heard))

        if not found:
            return NOT_FOUND_MESSAGE, False
        answer = found[0][1] if len(found) == 1 else self._merge_answers(topic, found)
        where = [label for label, _ in found if label]
        self.added_details.append(
            {"question": topic, "answer": answer, "where": where, "time": _now()}
        )
        return answer, True

    def _evidence_ok(self, topic: str, evidence: str) -> bool:
        """
        Evidence must be a real statement (not a miss or chatter) AND be about the topic: it uses a
        meaningful word of the question, or the YES/NO check says it answers it. Two more guards:
        - A long text that only repeats what the notes or earlier answers already say is not new
          evidence (with audio and frames in one call the model often describes the whole scene instead
          of answering; storing that makes every later answer a copy of it).
        - A long text is a scene description more often than an answer, so a shared word such as
          "phone" is not enough: the YES/NO check must agree.
        """
        if not is_useful_evidence(evidence):
            return False
        if is_copy(evidence, self._known_texts(), min_words=20, share=0.6):
            return False
        if len(evidence) > 200:
            return self._answers_question(topic, evidence)
        return mentions_topic(topic, evidence) or self._answers_question(topic, evidence)

    def _known_texts(self) -> list[str]:
        """Texts the model has already seen: the seen-notes (line by line), extra details, earlier answers."""
        texts = [line for line in (self.visual_notes or self.notes or "").split("\n") if line.strip()]
        texts += [str(item.get("answer", "")) for item in self.added_details]
        texts += [t["content"] for t in self.history if t["role"] == "assistant"]
        return texts

    def _repeats_earlier_answer(self, question: str, answer: str) -> bool:
        """
        True when the answer is a copy of an earlier answer that was given to a DIFFERENT question: the
        model repeated its own last paragraph instead of answering. The same question asked twice may
        repeat, and the default summary is not checked.
        """
        if question == self.cfg.DEFAULT_PROMPT:
            return False
        asked = ""
        sources: list[str] = []
        for turn in self.history:
            if turn["role"] == "user":
                asked = turn["content"]
            elif " ".join(asked.lower().split()) != " ".join(question.lower().split()):
                sources.append(turn["content"])
        return is_copy(answer, sources, min_words=20, share=0.7)

    def _merge_answers(self, question: str, found: list[tuple[str, str]]) -> str:
        listing = "\n".join(f"- [{label}] {answer}" for label, answer in found)
        prompt = MERGE_TEMPLATE.format(question=question, answers=listing)
        merged = tidy(self.model.generate(
            [text_message("system", OMNI_SYSTEM_PROMPT), text_message("user", prompt)]
        ))
        if not merged or looks_like_refusal(merged):
            return listing  # fall back to the raw findings
        return merged

    def _record(self, question: str, answer: str) -> None:
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        self.save()


class ImageChatSession:
    kind = "image"

    def __init__(self, image_path, model, store, cfg):
        from inputs.sources import load_image

        self.image_path = Path(image_path)
        self.model = model
        self.store = store
        self.cfg = cfg
        self.image = load_image(self.image_path)
        self.history: list[dict] = []
        self.created_at = _now()

    @property
    def source_name(self) -> str:
        return self.image_path.name

    def start_new(self) -> str:
        answer, _ = self.ask(self.cfg.DEFAULT_PROMPT)
        return answer

    def resume(self, data: dict) -> None:
        self.history = data.get("history", [])
        self.created_at = data.get("created_at", self.created_at)

    def ask(self, question: str) -> tuple[str, str]:
        answer = tidy(self.model.generate(self._messages(question)))
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
        self.save()
        return answer, ""

    def reset_history(self) -> None:
        self.history = []
        self.save()

    def to_dict(self) -> dict:
        return {
            "type": "image",
            "source_file": self.image_path.name,
            "source_path": str(self.image_path),
            "model": self.cfg.IMAGE_MODEL,
            "created_at": self.created_at,
            "updated_at": _now(),
            "history": self.history,
        }

    def save(self) -> None:
        self.store.save(self.image_path, self.to_dict())

    def _messages(self, question: str) -> list[dict]:
        """The image is attached to the first user turn, which is always kept."""
        turns = self.history + [{"role": "user", "content": question}]
        turns = trim_turns(turns, history_limit(self.cfg), keep_first_pair=True)
        image_part = {
            "type": "image",
            "image": self.image,
            "max_pixels": self.cfg.IMAGE_MAX_PIXELS,
        }
        messages = [text_message("system", IMAGE_SYSTEM_PROMPT)]
        for index, turn in enumerate(turns):
            if index == 0 and turn["role"] == "user":
                messages.append({"role": "user", "content": [image_part, text_part(turn["content"])]})
            else:
                messages.append(text_message(turn["role"], turn["content"]))
        return messages