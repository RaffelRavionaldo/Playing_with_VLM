"""Helpers shared by the video and image model loaders (dtype, 4-bit config, adapters)."""
from __future__ import annotations

import gc

import torch
import transformers
from packaging import version

# transformers >= 4.56 renamed `torch_dtype` to `dtype` in from_pretrained.
DTYPE_KWARG = (
    "dtype"
    if version.parse(transformers.__version__) >= version.parse("4.56.0")
    else "torch_dtype"
)

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_dtype(name: str) -> torch.dtype:
    if name not in _DTYPES:
        raise ValueError(f"TORCH_DTYPE must be one of {list(_DTYPES)}, got {name!r}")
    return _DTYPES[name]


def build_load_kwargs(cfg, dtype: torch.dtype) -> dict:
    """Keyword arguments for `from_pretrained` (dtype, device map, optional 4-bit config)."""
    kwargs = {DTYPE_KWARG: dtype, "device_map": cfg.DEVICE_MAP}
    if cfg.LOAD_IN_4BIT:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_use_double_quant=cfg.BNB_4BIT_USE_DOUBLE_QUANT,
            bnb_4bit_compute_dtype=dtype,
        )
    return kwargs


def mode_name(cfg, adapter_path) -> str:
    if not adapter_path:
        return "normal"
    return "QLoRA" if cfg.LOAD_IN_4BIT else "LoRA"


def print_loading_banner(model_name: str, cfg, adapter_path) -> None:
    print(
        f"Loading {model_name}  "
        f"[mode: {mode_name(cfg, adapter_path)}, 4-bit: {cfg.LOAD_IN_4BIT}, dtype: {cfg.TORCH_DTYPE}]"
    )
    if adapter_path:
        print(f"  adapter: {adapter_path}")


def attach_adapter(model, adapter_path):
    """Put a LoRA/QLoRA adapter on top of the base model (no-op when adapter_path is None)."""
    if not adapter_path:
        return model
    from peft import PeftModel

    return PeftModel.from_pretrained(model, adapter_path)


def message_has(messages: list, kind: str) -> bool:
    """True if any message contains a content part of this type ("image", "video", ...)."""
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == kind:
                    return True
    return False


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
