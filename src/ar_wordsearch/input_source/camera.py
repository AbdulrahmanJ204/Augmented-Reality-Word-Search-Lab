import sys
import time

import cv2

from ar_wordsearch.models import Frame, SourceInfo
from .base import Source

# On Windows the default backend (MSMF) can take many seconds to open; DirectShow is faster.
BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def list_cameras(max_index: int = 6) -> list[int]:
    """Indexes of the cameras that open and give a frame. Takes a second or two: call it off the UI thread."""
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, BACKEND)
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(index)
        finally:
            cap.release()
    return found


class CameraSource(Source):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self._cap = cv2.VideoCapture(index, BACKEND)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}. Is it used by another program?")
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # 720p at 30 FPS needs MJPG on most webcams
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                              # always the newest frame, no lag
        self._index = index
        self._count = 0
        self._t0 = time.perf_counter()

    def info(self) -> SourceInfo:
        return SourceInfo("camera", str(self._index),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                          self._cap.get(cv2.CAP_PROP_FPS) or None, None)

    def read(self) -> Frame | None:
        ok, image = False, None
        for _ in range(30):                       # a camera often returns empty frames while it warms up
            ok, image = self._cap.read()
            if ok and image is not None:
                break
            time.sleep(0.03)
        if not ok:
            return None
        frame = Frame(image, self._count, time.perf_counter() - self._t0)
        self._count += 1
        return frame

    def release(self) -> None:
        self._cap.release()
