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


def clean_mask(mask: np.ndarray, open_size: int, close_size: int) -> np.ndarray:
    """Opening removes small dots, then closing fills small holes. Size 0 or 1 = off."""
    for operation, size in ((cv2.MORPH_OPEN, open_size), (cv2.MORPH_CLOSE, close_size)):
        if size > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            mask = cv2.morphologyEx(mask, operation, kernel)
    return mask


# ----- pixel methods -----
# All work on the flattened grid (flat = BGR, now = gray, reference = gray when the puzzle was read)
# and return a uint8 mask of the same size: 255 = covered, 0 = visible.

def to_ycrcb(flat: np.ndarray, blur: int) -> np.ndarray:
    """Split brightness (Y) from color (Cr, Cb), after a small blur against noise."""
    if blur > 1:
        flat = cv2.blur(flat, (blur, blur))
    return cv2.cvtColor(flat, cv2.COLOR_BGR2YCrCb)


def paper_color(ycrcb: np.ndarray) -> np.ndarray:
    """The paper's (Y, Cr, Cb) in this frame: the median of the brighter half, which is mostly paper."""
    sample = ycrcb[::8, ::8].reshape(-1, 3)
    return np.median(sample[sample[:, 0] >= np.median(sample[:, 0])], axis=0)


def paper_distance(flat: np.ndarray, blur: int = 5) -> np.ndarray:
    """max(|Cr - paper Cr|, |Cb - paper Cb|) of every pixel. Brightness is ignored, so a shadow stays small."""
    ycrcb = to_ycrcb(flat, blur)
    _, cr, cb = paper_color(ycrcb)
    distance = cv2.absdiff(ycrcb, (0.0, float(cr), float(cb), 0.0))
    return cv2.max(distance[:, :, 1], distance[:, :, 2])


def above(values: np.ndarray, limit: float) -> np.ndarray:
    """255 where values > limit."""
    return cv2.threshold(values, limit, 255, cv2.THRESH_BINARY)[1]


def color_mask(flat: np.ndarray, limit: float = 14, blur: int = 5) -> np.ndarray:
    """Fixed threshold on the color distance from the paper. Cannot see gray, black or white objects."""
    return above(paper_distance(flat, blur), limit)


def difference_mask(reference: np.ndarray, now: np.ndarray, limit: float = 40) -> np.ndarray:
    """Pixels whose brightness changed since the puzzle was read. A strong shadow is also a change."""
    return above(cv2.absdiff(now, reference), limit)
