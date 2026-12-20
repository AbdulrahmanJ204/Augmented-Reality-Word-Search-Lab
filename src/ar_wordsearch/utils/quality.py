import numpy as np


def sharpness(gray: np.ndarray) -> float:
    """How sharp the image is. Higher = sharper."""
    # TODO: implement
    return 100.0   # STUB: reports "sharp enough"


def motion_score(previous: np.ndarray | None, current: np.ndarray) -> float:
    """How much the image changed since the previous one. 0 = identical.

    Returns 0.0 when there is no previous image or the sizes differ.
    """
    # TODO: implement
    return 0.0   # STUB: reports "not moving"