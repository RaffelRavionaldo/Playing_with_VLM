"""Chat session for one image (the image is sent with every turn)."""
from __future__ import annotations

from pathlib import Path

from chat.prompts import (
    IMAGE_SYSTEM_PROMPT,
)
from chat.text_utils import (
    now_text,
    history_limit,
    text_message,
    text_part,
    tidy,
    trim_turns,
)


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
        self.created_at = now_text()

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
            "updated_at": now_text(),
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
