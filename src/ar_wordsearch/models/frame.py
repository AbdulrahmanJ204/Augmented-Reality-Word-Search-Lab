"""Conventions used by every model in this package:
- Images are numpy uint8 arrays. Color images are BGR (OpenCV default).
- A point is (x, y) in pixels. A cell is (row, col), zero-based.
- "frame" coordinates = pixels of the original full-size frame.
- "grid" coordinates  = pixels of the rectified (warped) grid image.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    frame_id: int
    timestamp: float  # seconds; for image folders, the time it was read
    name: str = ""  # image file name; empty for camera/video
