import sys
import time

import cv2

from ar_wordsearch.models import Frame, SourceInfo
from .base import Source


class CameraSource(Source):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        # On Windows the default backend (MSMF) can take many seconds to open; DirectShow is faster.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(index, backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._index = index
        self._count = 0
        self._t0 = time.perf_counter()

    def info(self) -> SourceInfo:
        return SourceInfo("camera", str(self._index),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                          self._cap.get(cv2.CAP_PROP_FPS) or None, None)

    def read(self) -> Frame | None:
        ok, image = self._cap.read()
        if not ok:
            return None
        frame = Frame(image, self._count, time.perf_counter() - self._t0)
        self._count += 1
        return frame

    def release(self) -> None:
        self._cap.release()