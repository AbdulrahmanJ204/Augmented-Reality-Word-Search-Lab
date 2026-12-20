import numpy as np


def downscale(image: np.ndarray, levels: int) -> tuple[np.ndarray, float]:
    """Gaussian pyramid: reduce the image `levels` times.

    Returns (small_image, scale), where scale = full_size / small_size (2.0 ** levels).
    """
    # TODO: implement
    return image, 1.0   # STUB: no real downscaling, so scale is honestly 1.0


def downscale_binary(binary: np.ndarray, levels: int) -> np.ndarray:
    """Downscale a binary image so thin ink lines (like the grid frame) survive.

    Output: 0/255 image, the same size that downscale() produces.
    """
    # TODO: implement
    return binary   # STUB