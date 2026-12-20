import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.models import Frame, SourceInfo
from .base import Source, limit_width

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_image(path: Path) -> np.ndarray | None:
    # cv2.imread fails on Windows paths with non-ASCII characters; this does not.
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)   # always 3-channel BGR


class ImageFolderSource(Source):
    """Independent photos, not video frames. Accepts a folder or a single image file.

    max_width: images wider than this are shrunk on load (0 = keep original size).
    """

    def __init__(self, path: str | Path, max_width: int = 1280):
        p = Path(path)
        if p.is_file():
            self._paths = [p]
        else:
            self._paths = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        if not self._paths:
            raise RuntimeError(f"No images found in {p}")
        self._name = p.name
        self._max_width = max_width
        self._index = 0
        self._info: SourceInfo | None = None

    def info(self) -> SourceInfo:
        if self._info is None:                         # size of the first image, after resizing
            h, w = limit_width(read_image(self._paths[0]), self._max_width).shape[:2]
            self._info = SourceInfo("folder", self._name, w, h, None, len(self._paths))
        return self._info

    def read(self) -> Frame | None:
        while self._index < len(self._paths):
            path = self._paths[self._index]
            image = read_image(path)
            frame_id = self._index
            self._index += 1
            if image is not None:                      # skip unreadable files
                image = limit_width(image, self._max_width)
                return Frame(image, frame_id, time.perf_counter(), path.name)
        return None

    def reset(self) -> None:
        self._index = 0

    def seek(self, index: int) -> None:
        self._index = index

    def release(self) -> None:
        pass