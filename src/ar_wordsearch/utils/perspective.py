import cv2
import numpy as np
from ar_wordsearch.models import GridOutput
from dataclasses import replace


def order_corners(points: np.ndarray) -> np.ndarray:
    """(4,2) points in any order -> TL, TR, BR, BL as seen in the view."""
    pts = points.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = points[np.argmax(diff)]  # Bottom-left
    return rect


def refine_corners(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Sub-pixel refinement of (4,2) corners on a full-size gray image."""
    h, w = gray.shape[:2]
    pts = corners.reshape(-1, 1, 2).astype(np.float32)

    # Ensure corner points stay safely inside image bounds for the 5x5 search window
    pts[:, 0, 0] = np.clip(pts[:, 0, 0], 6, max(6, w - 7))
    pts[:, 0, 1] = np.clip(pts[:, 0, 1], 6, max(6, h - 7))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray, pts, winSize=(5, 5), zeroZone=(-1, -1), criteria=criteria)
    return refined.reshape(4, 2)


def compute_homography(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """3x3 matrix mapping the 4 frame corners to a (width x height) rectangle."""
    src = corners.reshape(4, 2).astype(np.float32)
    dst = np.array(
        [
            [0.0, 0.0],
            [float(width), 0.0],
            [float(width), float(height)],
            [0.0, float(height)],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src, dst)
    return H.astype(np.float64)


def warp_to_grid(
    gray: np.ndarray, homography: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Apply the homography to produce the rectified image."""
    return cv2.warpPerspective(gray, homography, (width, height), flags=cv2.INTER_LINEAR)


def rotate_grid(grid: GridOutput, quarter_turns: int) -> GridOutput:
    """Same grid seen rotated by 90 degrees * quarter_turns (0..3).

    Rotates `warped`, swaps rows/cols for odd turns, and composes the homography with the
    rotation so that frame -> grid stays correct. Corners are unchanged. 0 returns the grid as is.
    """
    turns = quarter_turns % 4
    if turns == 0 or not grid.found:
        return grid
    warped, homography, rows, cols = grid.warped, grid.homography, grid.rows, grid.cols
    for _ in range(turns):                   # one clockwise quarter turn at a time
        h = warped.shape[0]
        rotation = np.array([[0, -1, h], [1, 0, 0], [0, 0, 1]], np.float64)
        homography = rotation @ homography
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        rows, cols = cols, rows
    return replace(grid, warped=warped, homography=homography, rows=rows, cols=cols)

