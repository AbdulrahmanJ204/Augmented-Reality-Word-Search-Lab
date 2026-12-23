import cv2
import numpy as np


def occlusion_mask(reference: np.ndarray, current_gray: np.ndarray, homography: np.ndarray,
                   cell_size: int, threshold: float = 0.5) -> np.ndarray:
    """Mark the cells where something (hand, pen) covers the paper.

    reference: grid.warped saved when the puzzle was read (clean, nothing in front).
    current_gray: the current full-size gray frame.
    homography: current 3x3 frame -> grid.
    cell_size: pixels per cell in `reference`.
    threshold: a cell whose best correlation is below this counts as covered.
    Returns a uint8 mask in GRID coordinates, same size as reference: 255 = covered, 0 = visible.
    """
    height, width = reference.shape
    now = cv2.warpPerspective(current_gray, homography, (width, height))  # flatten this frame
    covered = np.zeros_like(reference)
    margin = cell_size // 8  # room for a small error in the homography

    for top in range(0, height, cell_size):
        for left in range(0, width, cell_size):
            cell = (slice(top, top + cell_size), slice(left, left + cell_size))
            template = reference[cell][margin:-margin, margin:-margin]
            # normalized correlation: ignores brightness and contrast changes
            scores = cv2.matchTemplate(now[cell], template, cv2.TM_CCOEFF_NORMED)
            if scores.max() < threshold:
                covered[cell] = 255
    return covered
