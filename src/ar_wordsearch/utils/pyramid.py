import cv2
import numpy as np


def downscale(image: np.ndarray, levels: int) -> tuple[np.ndarray, float]:
    """Gaussian pyramid: reduce the image `levels` times.

    Returns (small_image, scale), where scale = full_size / small_size (2.0 ** levels).
    """
    for _ in range(levels):
        image = cv2.pyrDown(image)
    return image, 2.0 ** levels


def downscale_binary(binary: np.ndarray, levels: int, thresh: int = 40) -> np.ndarray:
    """Downscale a binary image so thin ink lines (like the grid frame) survive.

    Output: 0/255 image, the same size that downscale() produces.
    """
    h, w = binary.shape[:2]
    for _ in range(levels):
        h, w = (h + 1) // 2, (w + 1) // 2         
    if levels == 0:
        return binary
    small = cv2.resize(binary, (w, h), interpolation=cv2.INTER_AREA)   # averages, so a thin line stays gray
    return cv2.threshold(small, thresh, 255, cv2.THRESH_BINARY)[1]         # low threshold keeps it