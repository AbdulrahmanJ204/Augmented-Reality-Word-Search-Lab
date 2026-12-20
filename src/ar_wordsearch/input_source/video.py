from pathlib import Path

import cv2

from ar_wordsearch.models import Frame, SourceInfo
from .base import Source, limit_width, limited_size   # import



class VideoSource(Source):
    def __init__(self, path: str | Path, loop: bool = False, max_width: int = 1280):
        self._path = Path(path)
        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video {self._path}")
        self._loop = loop
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._index = 0
        self._max_width = max_width                        # add this line

    def info(self) -> SourceInfo:
        w, h = limited_size(int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), self._max_width)
        return SourceInfo("video", self._path.name, w, h, self._fps, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    
    def read(self) -> Frame | None:
        ok, image = self._cap.read()
        if not ok and self._loop:
            self.reset()
            ok, image = self._cap.read()
        if not ok:
            return None
        # Timestamp comes from the frame number, so reruns are reproducible.
        image = limit_width(image, self._max_width)
        frame = Frame(image, self._index, self._index / self._fps, self._path.name)
        self._index += 1
        return frame

    def reset(self) -> None:
        self.seek(0)

    def seek(self, index: int) -> None:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        self._index = index

    def release(self) -> None:
        self._cap.release()