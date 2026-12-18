"""Model hub: loads the video or image model on demand and keeps only one in memory."""
from __future__ import annotations


class ModelHub:
    """
    An 8 GB GPU cannot hold both models at once, so the hub loads a model the
    first time it is needed and unloads the other one before loading.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._video = None
        self._image = None

    def video(self):
        if self._video is None:
            self._release("image")
            from .video_model import VideoModel

            self._video = VideoModel(self.cfg)
        return self._video

    def image(self):
        if self._image is None:
            self._release("video")
            from .image_model import ImageModel

            self._image = ImageModel(self.cfg)
        return self._image

    def _release(self, which: str) -> None:
        if which == "video" and self._video is not None:
            self._video = None
        elif which == "image" and self._image is not None:
            self._image = None
        else:
            return
        from .loading import free_memory

        free_memory()
