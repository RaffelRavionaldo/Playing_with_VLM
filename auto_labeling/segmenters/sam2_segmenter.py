"""SAM 2.1 segmenter: one box in, one mask out. The image is encoded once and reused for every box."""
from __future__ import annotations

import contextlib

import numpy as np

INSTALL_HINT = (
    "SAM 2 is not installed. Install it from the official repository (see the README of auto_labeling):\n"
    '  pip install "git+https://github.com/facebookresearch/sam2.git"'
)


class Sam2Segmenter:
    def __init__(self, cfg):
        import torch

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError(INSTALL_HINT) from exc

        if not hasattr(torch.jit, "script"):
            # Very new torch builds no longer ship torch.jit.script, but SAM 2 calls it once to wrap its
            # resize + normalize transforms. Running those two steps without scripting gives the same result.
            torch.jit.script = lambda obj, *args, **kwargs: obj
            if not hasattr(torch.jit, "is_scripting"):
                torch.jit.is_scripting = lambda: False

        self.cfg = cfg
        self.torch = torch
        self.device = cfg.DEVICE if cfg.DEVICE != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")

        if cfg.SAM2_CHECKPOINT:
            print(f"Loading SAM 2.1 from local checkpoint {cfg.SAM2_CHECKPOINT} on {self.device}")
            model = build_sam2(cfg.SAM2_CONFIG, cfg.SAM2_CHECKPOINT, device=self.device)
            self.predictor = SAM2ImagePredictor(model)
        else:
            print(f"Loading {cfg.SAM2_MODEL} on {self.device}")
            self.predictor = SAM2ImagePredictor.from_pretrained(cfg.SAM2_MODEL, device=self.device)

        if self.device == "cuda" and torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True  # as in the official SAM 2 examples
            torch.backends.cudnn.allow_tf32 = True

    def _context(self):
        if self.device == "cuda" and self.cfg.SAM2_USE_AUTOCAST:
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return contextlib.nullcontext()

    def segment(self, image_rgb: np.ndarray, boxes: list) -> list[np.ndarray]:
        """image_rgb: HxWx3 uint8. boxes: list of xyxy pixel boxes. Returns one boolean HxW mask per box."""
        height, width = image_rgb.shape[:2]
        masks: list[np.ndarray] = []
        with self.torch.inference_mode(), self._context():
            self.predictor.set_image(image_rgb)
            for box in boxes:
                result, scores, _ = self.predictor.predict(
                    box=np.asarray(box, dtype=np.float32),
                    multimask_output=bool(self.cfg.SAM2_MULTIMASK_OUTPUT),
                )
                best = int(np.argmax(scores))
                masks.append(np.asarray(result[best]) > 0)
        return masks

    def close(self) -> None:
        self.predictor = None
