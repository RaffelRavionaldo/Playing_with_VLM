"""Video model wrapper: Qwen2.5-Omni (frames + audio -> text)."""
from __future__ import annotations

from . import loading


class VideoModel:
    """Loads Qwen2.5-Omni once and answers conversations that may contain a video."""

    def __init__(self, cfg):
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self.cfg = cfg
        self.dtype = loading.resolve_dtype(cfg.TORCH_DTYPE)
        loading.print_loading_banner(cfg.VIDEO_MODEL, cfg, cfg.ADAPTER_PATH_VIDEO)

        self.processor = Qwen2_5OmniProcessor.from_pretrained(cfg.VIDEO_MODEL)
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            cfg.VIDEO_MODEL, **loading.build_load_kwargs(cfg, self.dtype)
        )
        if cfg.DISABLE_TALKER and hasattr(model, "disable_talker"):
            model.disable_talker()  # we only need text, this frees VRAM

        self.input_device = model.device
        # Generate with the "thinker" (the part that writes text) directly. The top-level
        # generate() of Qwen2_5OmniForConditionalGeneration also reads the talker, which
        # disable_talker() removed. An adapter is injected in place, so the thinker uses it too.
        self.generator = getattr(model, "thinker", model)
        self.model = loading.attach_adapter(model, cfg.ADAPTER_PATH_VIDEO)
        self.model.eval()

        tokenizer = self.processor.tokenizer
        self.eos_token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.pad_token_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")

    def generate(
        self,
        messages: list,
        max_new_tokens: int | None = None,
        audio_in_video: bool | None = None,
        repetition_penalty: float | None = None,
    ) -> str:
        """
        Run one conversation (Qwen chat format) and return the answer text.
        `audio_in_video` overrides USE_AUDIO_IN_VIDEO for this call (None = follow the config).
        Audio-only messages ({"type": "audio", ...}) need no flag.
        """
        import torch
        from qwen_omni_utils import process_mm_info

        wants_audio = self.cfg.USE_AUDIO_IN_VIDEO if audio_in_video is None else audio_in_video
        use_audio = bool(wants_audio and loading.message_has(messages, "video"))

        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        audios, images, videos, video_kwargs = process_mm_info(
            messages, use_audio_in_video=use_audio, return_video_kwargs=True
        )

        # The processor assumes the frames were sampled at 2 fps unless it is told the real rate.
        # It uses that rate to line the sound up with the frames (and to give the frames a time scale),
        # so a part sampled at e.g. 5 fps must report 5 fps. PASS_FPS_TO_PROCESSOR = False turns this off.
        extra = {}
        fps_list = (video_kwargs or {}).get("fps") or []
        if videos and fps_list and getattr(self.cfg, "PASS_FPS_TO_PROCESSOR", True):
            extra = {"do_sample_frames": False, "fps": float(fps_list[0])}

        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio,
            **extra,
        )
        inputs = inputs.to(self.input_device).to(self.dtype)

        gen_kwargs = {}
        if repetition_penalty and repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty  # stops "There is a small white object ..." loops

        with torch.inference_mode():
            output = self.generator.generate(
                **inputs,
                use_audio_in_video=use_audio,
                max_new_tokens=max_new_tokens or self.cfg.MAX_NEW_TOKENS,
                do_sample=self.cfg.DO_SAMPLE,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                **gen_kwargs,
            )

        if isinstance(output, tuple):  # (text_ids, audio) in some configurations
            output = output[0]

        # Depending on the version, generate() returns the prompt + answer or only the answer.
        prompt_ids = inputs["input_ids"]
        prompt_len = prompt_ids.shape[1]
        if output.shape[1] >= prompt_len and torch.equal(output[0, :prompt_len], prompt_ids[0]):
            output = output[:, prompt_len:]

        return self.processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()