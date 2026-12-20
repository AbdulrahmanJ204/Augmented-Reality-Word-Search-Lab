import numpy as np


def occlusion_mask(reference: np.ndarray, current_gray: np.ndarray,
                   homography: np.ndarray) -> np.ndarray:
    """Mark where something (hand, pen) covers the paper.

    reference: grid.warped saved when the puzzle was read (clean, nothing in front).
    current_gray: the current full-size cleaned gray frame.
    homography: current 3x3 frame -> grid.
    Returns a uint8 mask in GRID coordinates, same size as reference: 255 = covered, 0 = visible.
    """
    raise NotImplementedError