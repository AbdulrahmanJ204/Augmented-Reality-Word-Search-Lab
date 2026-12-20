import numpy as np

ILLUMINATION_METHODS = ["none", "clahe", "background"]


def correct_illumination(gray: np.ndarray, method: str, clahe_clip: float = 2.0,
                         background_ksize: int = 41) -> np.ndarray:
    """Even out uneven lighting and shadows.

    Input/output: uint8 gray image, same size. Dark ink on light paper.
    """
    # TODO: implement the methods
    return gray   # STUB