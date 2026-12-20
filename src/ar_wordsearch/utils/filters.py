import numpy as np

DENOISE_METHODS = ["none", "gaussian", "median", "bilateral"]


def denoise(gray: np.ndarray, method: str, ksize: int) -> np.ndarray:
    """Remove noise from a grayscale image.

    Input/output: uint8 gray image, same size.
    method: one of DENOISE_METHODS. ksize: odd kernel size.
    """
    # TODO: implement the methods
    return gray   # STUB