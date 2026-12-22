import cv2
import numpy as np

THRESHOLD_METHODS = ["otsu", "adaptive"]


def binarize(
    gray: np.ndarray,
    method: str,
    block_size: int = 31,
    c: int = 10
) -> np.ndarray:
    """Separate ink from paper.

    Output: uint8 image, same size, values 0 or 255. Ink = 255.
    """

    block_size  = max(3, block_size | 1)

    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            c,
        )

    raise ValueError(f"Unknown threshold method: {method!r}. Expected one of {THRESHOLD_METHODS}.")
