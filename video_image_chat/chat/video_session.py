"""Chat session for one video: answer from the notes, watch the video again when the notes are not enough."""
from __future__ import annotations

import re
from pathlib import Path

from chat.prompts import (
    ANSWER_FROM_NOTES_INSTRUCTION,
    AUDIO_QUESTION_TEMPLATE,
    LISTEN_MISS_MESSAGE,
    MERGE_TEMPLATE,
    NOTE_FOUND,
    NOTE_FROM_TRANSCRIPT,
    NOTE_NOT_FOUND,
    NOT_FOUND_MESSAGE,
    NOT_IN_NOTES,
    NOT_VISIBLE,
    OMNI_SYSTEM_PROMPT,
    REWRITE_TEMPLATE,
    TRANSCRIPT_ANSWER_TEMPLATE,
    VERIFY_TEMPLATE,
    VIDEO_QUESTION_TEMPLATE,
)
from chat.text_utils import (
    is_grounded,
    now_text,
    history_limit,
    is_copy,
    is_useful_evidence,
    looks_like_refusal,
    needs_all_parts,
    text_message,
    text_part,
    tidy,
    trim_turns,
    wants_new_look,
)
from chat.video_notes import VideoNotesMixin


class VideoChatSession(VideoNotesMixin):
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
        self.created_at = now_text()
        self._plan: list[tuple] | None = None

    @property
    def source_name(self) -> str:
        return self.video_path.name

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
        reason = self._why_not_usable(question, answer)
        if reason:
            self.progress(f"  (notes answer not used: {reason})")
            spoken = self._answer_from_transcript(question)
            if spoken:
                answer, note = spoken, NOTE_FROM_TRANSCRIPT
            else:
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

    def _why_not_usable(self, question: str, answer: str) -> str:
        """"Empty string if the answer from the notes can be used, else a short reason (shown to the user)."""
        shown = " ".join(answer.split())
        shown = shown[:70] + ("..." if len(shown) > 70 else "")
        if NOT_IN_NOTES in answer.upper():
            return "the notes do not have it"
        if looks_like_refusal(answer):
            return f"refusal: {shown}"
        if self._repeats_earlier_answer(question, answer):
            return f"copy of an earlier answer: {shown}"
        if not self._answers_question(question, answer):
            return f"did not answer the question: {shown}"
        return ""

    def _answer_from_transcript(self, question: str) -> str:
        """
        Try to answer from the transcript alone. A name or brand that was SAID is easy to find in a short
        transcript but easy to miss in long notes full of picture descriptions, where a small model
        answers with the nearest visual fact instead. With AUDIO_SEPARATE = False there is no transcript at
        the start, so one audio-only pass is made the first time it is needed. Returns "" when the
        transcript does not answer.
        """
        if not self.audio_notes and getattr(self.cfg, "USE_AUDIO_IN_VIDEO", True):
            # frames and sound were processed together, so there is no transcript yet: write one now
            # (an audio-only pass takes a few seconds and hears single spoken words much better)
            self.progress("  listening to the audio ...")
            self.transcribe()
        heard = tidy(self.audio_notes or "")
        if len(heard) < 12 or heard.startswith("(no audio"):
            return ""
        prompt = TRANSCRIPT_ANSWER_TEMPLATE.format(sentinel=NOT_IN_NOTES, transcript=heard, question=question)
        answer = tidy(self.model.generate(
            [text_message("system", OMNI_SYSTEM_PROMPT), text_message("user", prompt)],
            max_new_tokens=80,
        ))
        if not is_useful_evidence(answer) or NOT_IN_NOTES in answer.upper():
            return ""
        if not self._answers_question(question, answer):
            self.progress(f"  (transcript answer not used: {' '.join(answer.split())[:70]})")
            return ""
        return answer

    def _answers_question(self, question: str, answer: str) -> bool:
        """
        A small model often answers with the nearest fact it has (the phone's design when asked for its
        brand). A short YES/NO check catches that, unless the answer only uses words that were said. It never blocks on doubt: any unclear reply, an error
        or VERIFY_ANSWERS = False counts as "yes". The default prompt (a summary) is not checked.
        """
        if not getattr(self.cfg, "VERIFY_ANSWERS", True) or question == self.cfg.DEFAULT_PROMPT:
            return True
        if is_grounded(answer, question, self.audio_notes or ""):
            return True  # what the answer adds was really said in the video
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

    def listen(self, question: str) -> str:
        """Ask a question about the soundtrack only (the /listen command)."""
        heard = self._listen(
            AUDIO_QUESTION_TEMPLATE.format(not_visible=NOT_VISIBLE, context="", question=question)
        )
        if not heard or not is_useful_evidence(heard):
            return LISTEN_MISS_MESSAGE
        return heard

    def to_dict(self) -> dict:
        return {
            "type": "video",
            "source_file": self.video_path.name,
            "source_path": str(self.video_path),
            "model": self.cfg.VIDEO_MODEL,
            "created_at": self.created_at,
            "updated_at": now_text(),
            "parts": self._plan if self._plan and self._plan != [(None, None)] else None,
            "notes": self.notes,
            "audio_notes": self.audio_notes,
            "visual_notes": self.visual_notes,
            "added_details": self.added_details,
            "history": self.history,
        }

    def save(self) -> None:
        self.store.save(self.video_path, self.to_dict())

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
            {"question": topic, "answer": answer, "where": where, "time": now_text()}
        )
        return answer, True

    def _evidence_ok(self, topic: str, evidence: str) -> bool:
        """
        Evidence must be a real statement (not a miss or chatter) AND be about the topic:
        the YES/NO check must say it answers the question (a shared word such as "phone" is not enough: "The
        phone is red" does not answer a question about its brand). A long text that only repeats what the
        notes or earlier answers already say is not new evidence either (with audio and frames in one call
        the model often describes the whole scene instead of answering; storing that makes every later
        answer a copy of it).
        """
        if not is_useful_evidence(evidence):
            return False
        if is_copy(evidence, self._known_texts(), min_words=20, share=0.6):
            return False
        return self._answers_question(topic, evidence)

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
