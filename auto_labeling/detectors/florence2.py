"""Florence-2: a small vision-language model that outputs boxes for a text phrase. It gives no confidence scores."""
from __future__ import annotations

from . import loading
from .base import Detection, Detector

NATIVE_PREFIX = "florence-community/"  # checkpoints converted for the built-in transformers class


def extract_boxes(parsed: dict, task: str, label: str) -> list[tuple]:
    """Turn the dict from processor.post_process_generation into a list of xyxy boxes for `label`.

    Phrase grounding and open-vocabulary detection already belong to the query, so all boxes are kept.
    For "<OD>" (generic detection) only boxes whose own label contains the class name are kept.
    """
    data = parsed.get(task, parsed) if isinstance(parsed, dict) else {}
    boxes = data.get("bboxes", []) or []
    labels = data.get("labels") or data.get("bboxes_labels") or [label] * len(boxes)
    kept = []
    for box, box_label in zip(boxes, labels):
        if task == "<OD>" and label.lower() not in str(box_label).lower():
            continue
        kept.append(tuple(float(v) for v in box))
    return kept


class Florence2Detector(Detector):
    name = "florence2"
    has_scores = False

    def __init__(self, cfg):
        super().__init__(cfg)
        from transformers import AutoProcessor

        self.native = cfg.FLORENCE2_MODEL.startswith(NATIVE_PREFIX)
        dtype = loading.resolve_dtype(cfg.TORCH_DTYPE)
        loading.print_loading_banner(cfg.FLORENCE2_MODEL, False, cfg.ADAPTER_PATH_FLORENCE2, cfg.TORCH_DTYPE)

        kwargs = loading.build_load_kwargs(cfg, dtype, quantize=False)
        if self.native:
            from transformers import Florence2ForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(cfg.FLORENCE2_MODEL)
            model = Florence2ForConditionalGeneration.from_pretrained(cfg.FLORENCE2_MODEL, **kwargs)
        else:
            from transformers import AutoModelForCausalLM

            self.processor = AutoProcessor.from_pretrained(cfg.FLORENCE2_MODEL, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(cfg.FLORENCE2_MODEL, trust_remote_code=True, **kwargs)

        self.model = loading.attach_adapter(model, cfg.ADAPTER_PATH_FLORENCE2)
        self.model.eval()

    @property
    def model_id(self) -> str:
        return self.cfg.FLORENCE2_MODEL

    def detect(self, image, class_names, min_score):
        import torch

        width, height = image.size
        task = self.cfg.FLORENCE2_TASK
        detections: list[Detection] = []
        for class_id, label in enumerate(class_names):
            prompt = task if task == "<OD>" else task + label
            inputs = self.processor(text=prompt, images=image, return_tensors="pt")
            inputs = inputs.to(self.model.device, self.model.dtype)
            generate_kwargs = dict(
                max_new_tokens=self.cfg.FLORENCE2_MAX_NEW_TOKENS,
                num_beams=self.cfg.FLORENCE2_NUM_BEAMS,
                do_sample=False,
            )
            if not self.native:
                generate_kwargs["use_cache"] = False  # workaround for the remote code on newer transformers
            with torch.inference_mode():
                generated = self.model.generate(**inputs, **generate_kwargs)
            text = self.processor.batch_decode(generated, skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(text, task=task, image_size=(width, height))
            for box in extract_boxes(parsed, task, label):
                detections.append(Detection(box, 1.0, class_id))
        return detections

    def close(self) -> None:
        self.model = None
        self.processor = None
