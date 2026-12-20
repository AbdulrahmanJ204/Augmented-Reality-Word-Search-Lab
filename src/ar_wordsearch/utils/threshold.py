import numpy as np

THRESHOLD_METHODS = ["otsu", "adaptive"]


def binarize(gray: np.ndarray, method: str, block_size: int = 31, c: int = 10) -> np.ndarray:
    """Separate ink from paper.

    Output: uint8 image, same size, values 0 or 255. Ink = 255.
    """
    # TODO: implement the methods
    return np.zeros_like(gray)   # STUB: no ink anywhere