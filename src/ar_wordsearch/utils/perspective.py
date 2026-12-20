import numpy as np
from ar_wordsearch.models import GridOutput


def order_corners(points: np.ndarray) -> np.ndarray:
    """(4,2) points in any order -> TL, TR, BR, BL as seen in the view (not by paper rotation)."""
    raise NotImplementedError


def refine_corners(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Sub-pixel refinement of (4,2) corners on a full-size gray image."""
    raise NotImplementedError


def compute_homography(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """3x3 matrix mapping the 4 frame corners to a (width x height) rectangle."""
    raise NotImplementedError


def warp_to_grid(
    gray: np.ndarray, homography: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Apply the homography to produce the rectified image."""
    raise NotImplementedError



def rotate_grid(grid: GridOutput, quarter_turns: int) -> GridOutput:
    """Same grid seen rotated by 90 degrees * quarter_turns (0..3).

    Rotates `warped`, swaps rows/cols for odd turns, and composes the homography with the
    rotation so that frame -> grid stays correct. Corners are unchanged. 0 returns the grid as is.
    """
    raise NotImplementedError