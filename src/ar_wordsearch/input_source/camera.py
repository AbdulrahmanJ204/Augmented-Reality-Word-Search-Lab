import sys
import threading
import time

import cv2

from ar_wordsearch.models import Frame, SourceInfo
from .base import Source

# Name shown in the UI -> OpenCV backend. DirectShow is usually fastest on Windows; some virtual
# cameras (Iriun, DroidCam) behave better with Media Foundation.
BACKENDS = {"DirectShow": cv2.CAP_DSHOW, "Media Foundation": cv2.CAP_MSMF, "Auto": cv2.CAP_ANY}
DEFAULT_BACKEND = "DirectShow" if sys.platform == "win32" else "Auto"
# Pixel format. "Default" lets the driver choose (safest). Forcing MJPG on a camera that does not
# offer it is what makes some virtual cameras show a doubled, squashed picture.
FORMATS = ["Default", "MJPG", "YUY2"]


def list_cameras(max_index: int = 6, backend: str = DEFAULT_BACKEND) -> list[int]:
    """Indexes of the cameras that open and give a frame. Takes a second or two: call it off the UI thread."""
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index, BACKENDS[backend])
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(index)
        finally:
            cap.release()
    return found


class CameraSource(Source):
    """Reads the camera in a background thread so the UI never waits for the camera.

    read() returns the newest frame (and waits for it if there is none yet)."""

    def __init__(self, index: int = 0, backend: str = DEFAULT_BACKEND, fourcc: str = "Default",
                 width: int = 1280, height: int = 720):
        self._cap = cv2.VideoCapture(index, BACKENDS[backend])
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index} with {backend}. "
                               "Is another program using it? Try another backend.")
        if fourcc != "Default":
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._index = index
        self._count = 0
        self._t0 = time.perf_counter()
        self._latest = None
        self._latest_id = 0
        self._served_id = 0
        self._condition = threading.Condition()
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        failures = 0
        while self._running:
            ok, image = self._cap.read()
            if not ok or image is None:
                failures += 1
                if failures > 100:            # about 3 seconds of nothing: the camera is gone
                    break
                time.sleep(0.03)
                continue
            failures = 0
            with self._condition:
                self._latest, self._latest_id = image, self._latest_id + 1
                self._condition.notify_all()
        self._running = False
        with self._condition:
            self._condition.notify_all()

    def info(self) -> SourceInfo:
        return SourceInfo("camera", str(self._index),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                          self._cap.get(cv2.CAP_PROP_FPS) or None, None)

    def read(self) -> Frame | None:
        with self._condition:
            self._condition.wait_for(lambda: self._latest_id != self._served_id or not self._running,
                                     timeout=3.0)
            if self._latest is None or self._latest_id == self._served_id:
                return None
            image, self._served_id = self._latest, self._latest_id
        frame = Frame(image, self._count, time.perf_counter() - self._t0)
        self._count += 1
        return frame

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self._cap.release()
