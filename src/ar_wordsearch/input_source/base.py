from abc import ABC, abstractmethod

from ar_wordsearch.models import Frame, SourceInfo

import cv2
import numpy as np


def limited_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    """Size after shrinking to max_width, keeping aspect ratio. max_width <= 0 means no limit."""
    if max_width <= 0 or width <= max_width:
        return width, height
    return max_width, round(height * max_width / width)


def limit_width(image: np.ndarray, max_width: int) -> np.ndarray:
    """Shrink an image so its width is at most max_width. Never enlarges."""
    h, w = image.shape[:2]
    new_w, new_h = limited_size(w, h, max_width)
    if (new_w, new_h) == (w, h):
        return image
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


class Source(ABC):
    """Common interface for camera, video file, and image folder."""

    @abstractmethod
    def info(self) -> SourceInfo: ...

    @abstractmethod
    def read(self) -> Frame | None:
        """Next frame, or None when a finite source is exhausted (or the camera failed)."""

    @abstractmethod
    def release(self) -> None: ...

    def reset(self) -> None:
        """Go back to the start. Meaningless for a camera."""

    def seek(self, index: int) -> None:
        """Jump to frame/image `index`. Only video and folder support it."""
        raise NotImplementedError(f"{type(self).__name__} cannot seek")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
