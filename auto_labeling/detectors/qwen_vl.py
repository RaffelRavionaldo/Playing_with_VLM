"""Qwen2.5-VL used as a detector: it is asked for boxes in JSON. It gives no confidence scores."""
from __future__ import annotations

import json
import re

from . import loading
from .base import Detection, Detector

_OBJECT_RE = re.compile(r"\{[^{}]*?\"bbox_2d\"\s*:\s*\[([^\]]*)\][^{}]*\}")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_qwen_boxes(answer: str) -> list[tuple]:
    """Read the boxes (x1, y1, x2, y2) from a Qwen2.5-VL answer.

    The model normally answers with a JSON list inside a ```json fence, like
    [{"bbox_2d": [x1, y1, x2, y2], "label": "person"}, ...]. A long answer can be cut off in the middle
    of the list, so when the JSON is broken every complete object that can still be read is kept.
    """
    text = answer.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)(?:```|$)", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    items = None
    try:
        items = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    boxes: list[tuple] = []
    if isinstance(items, dict):
        items = [items]
    if isinstance(items, list):
        for item in items:
            coords = item.get("bbox_2d") if isinstance(item, dict) else None
            if coords is None and isinstance(item, list):
                coords = item
            if isinstance(coords, list) and len(coords) == 4:
                try:
                    boxes.append(tuple(float(v) for v in coords))
                except (TypeError, ValueError):
                    continue
        return boxes

    for match in _OBJECT_RE.finditer(text):
        numbers = _NUMBER_RE.findall(match.group(1))
        if len(numbers) == 4:
            boxes.append(tuple(float(v) for v in numbers))
    return boxes


class QwenVLDetector(Detector):
    name = "qwen_vl"
    has_scores = False

    def __init__(self, cfg):
        super().__init__(cfg)
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype = loading.resolve_dtype(cfg.TORCH_DTYPE)
        loading.print_loading_banner(cfg.QWEN_VL_MODEL, cfg.LOAD_IN_4BIT, cfg.ADAPTER_PATH_QWEN_VL, cfg.TORCH_DTYPE)
        self.processor = AutoProcessor.from_pretrained(cfg.QWEN_VL_MODEL)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.QWEN_VL_MODEL, **loading.build_load_kwargs(cfg, dtype, quantize=cfg.LOAD_IN_4BIT)
        )
        self.model = loading.attach_adapter(model, cfg.ADAPTER_PATH_QWEN_VL)
        self.model.eval()

    @property
    def model_id(self) -> str:
        return self.cfg.QWEN_VL_MODEL

    def detect(self, image, class_names, min_score):
        import torch
        from qwen_vl_utils import process_vision_info

        width, height = image.size
        patch = self.processor.image_processor.patch_size
        detections: list[Detection] = []
        for class_id, label in enumerate(class_names):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image, "max_pixels": self.cfg.QWEN_MAX_PIXELS},
                        {"type": "text", "text": self.cfg.QWEN_PROMPT.format(label=label)},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
            ).to(self.model.device)

            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=self.cfg.QWEN_MAX_NEW_TOKENS, do_sample=False
                )
            new_tokens = output[:, inputs["input_ids"].shape[1]:]
            answer = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

            # Qwen2.5-VL answers in pixels of the (possibly shrunk) image it really saw.
            grid_h, grid_w = (int(v) for v in inputs["image_grid_thw"][0][1:])
            scale_x = width / (grid_w * patch)
            scale_y = height / (grid_h * patch)
            for x1, y1, x2, y2 in parse_qwen_boxes(answer):
                detections.append(Detection((x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y), 1.0, class_id))
        return detections

    def close(self) -> None:
        self.model = None
        self.processor = None
