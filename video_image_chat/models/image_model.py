"""Image model wrapper: Qwen2.5-VL (image + text -> text). Also used by the webcam."""
from __future__ import annotations

from . import loading

class ImageModel:
    """Loads Qwen2.5-VL once and answers conversations that may contain images."""

    def __init__(self, cfg):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.cfg = cfg
        self.dtype = loading.resolve_dtype(cfg.TORCH_DTYPE)
        loading.print_loading_banner(cfg.IMAGE_MODEL, cfg, cfg.ADAPTER_PATH_IMAGE)

        self.processor = AutoProcessor.from_pretrained(cfg.IMAGE_MODEL)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.IMAGE_MODEL, **loading.build_load_kwargs(cfg, self.dtype)
        )

        self.input_device = model.device
        self.model = loading.attach_adapter(model, cfg.ADAPTER_PATH_IMAGE)
        self.model.eval()

    def generate(self, messages: list, max_new_tokens: int | None = None) -> str:
        """Run one conversation (Qwen chat format) and return the answer text."""
        import torch
        from qwen_vl_utils import process_vision_info

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.input_device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.cfg.MAX_NEW_TOKENS,
                do_sample=self.cfg.DO_SAMPLE,
            )

        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(
            new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
