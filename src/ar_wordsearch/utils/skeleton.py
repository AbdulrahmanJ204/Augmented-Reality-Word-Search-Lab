import cv2
import numpy as np


def skeleton(binary: np.ndarray) -> np.ndarray:
    """Thin every ink object to a 1-pixel skeleton. 0/255 in, 0/255 out, same size."""
    return cv2.ximgproc.thinning(binary)
