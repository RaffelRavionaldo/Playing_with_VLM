"""Small text helpers: cleaning the model's output, spotting refusals and copies, trimming history."""
from __future__ import annotations

import difflib
import re
from datetime import datetime

from chat.prompts import (
    FILLER_CLOSERS,
    FILLER_MARKERS,
    LOOK_REQUEST_MARKERS,
    MULTI_PART_WORDS,
    NOT_VISIBLE,
    REFUSAL_MARKERS,
)


MAX_HISTORY_TURNS = 10  # fallback; config.MAX_HISTORY_TURNS overrides it


def history_limit(cfg) -> int:
    """Number of Q/A pairs kept in the prompt: config.MAX_HISTORY_TURNS if set, else the default above."""
    return int(getattr(cfg, "MAX_HISTORY_TURNS", MAX_HISTORY_TURNS))
"""Number of question/answer pairs kept in the prompt. Older turns stay in the JSON file only."""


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


GROUNDING_SKIP = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "had", "are", "was", "were", "its",
    "their", "there", "what", "which", "who", "person", "persons", "user", "one", "also", "but", "not", "you",
    "your", "they", "them", "his", "her", "she", "him", "can", "will", "about", "been", "being", "said", "says",
    "say", "heard", "transcript", "speaker", "video", "audio", "mentions", "mentioned", "shown", "kind", "type",
}
"""Function words and filler that say nothing about where an answer comes from."""


def is_grounded(answer: str, question: str, transcript: str) -> bool:
    """
    True when everything NEW in the answer (the meaningful words that are not already in the question) was
    SAID in the transcript. "It is a Poco X7 Pro" for "what kind of poco is it?" is grounded when the
    transcript contains "poco x7 pro"; "The phone is red" is not, because "red" was never said. A grounded
    answer is accepted without asking the small model to judge it (its YES/NO check is not always right).
    """
    if not transcript or transcript.startswith("(no audio"):
        return False
    said = set(re.findall(r"[a-z0-9]+", transcript.lower()))
    asked = set(re.findall(r"[a-z0-9]+", question.lower()))
    new = [
        word for word in re.findall(r"[a-z0-9]+", answer.lower())
        if word not in asked and word not in GROUNDING_SKIP and (len(word) >= 3 or any(c.isdigit() for c in word))
    ]
    return bool(new) and all(word in said for word in new)


def looks_like_refusal(text: str) -> bool:
    """True for short answers such as "I can't see the design" (long answers are never treated as refusals)."""
    lowered = text.lower()
    return len(lowered) < 250 and any(marker in lowered for marker in REFUSAL_MARKERS)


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


def needs_all_parts(text: str) -> bool:
    lowered = f" {text.lower()} "
    return any(word in lowered for word in MULTI_PART_WORDS)


def now_text() -> str:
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
