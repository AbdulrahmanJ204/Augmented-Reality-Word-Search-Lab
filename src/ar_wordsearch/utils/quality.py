import cv2
import numpy as np


def sharpness(gray: np.ndarray) -> float:
    """How sharp the image is. Higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def motion_score(previous: np.ndarray | None, current: np.ndarray) -> float:
    """How much the image changed since the previous one. 0 = identical.

    Returns 0.0 when there is no previous image or the sizes differ.
    """
    if previous is None or previous.shape != current.shape:
        return 0.0
    return float(cv2.absdiff(previous, current).mean())