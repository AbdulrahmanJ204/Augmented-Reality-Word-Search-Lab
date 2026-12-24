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


def light_change(reference: np.ndarray, now: np.ndarray, near: np.ndarray, rough: np.ndarray,
                 cell: int) -> np.ndarray:
    """Brightness now / then for every pixel, measured on the paper of the cells away from the hand."""
    rows, cols = reference.shape[0] // cell, reference.shape[1] // cell
    white = (reference > np.percentile(reference, 40)).astype(np.float32)

    def per_cell(values):
        return cv2.resize(values, (cols, rows), interpolation=cv2.INTER_AREA)

    def spread(values):
        return cv2.GaussianBlur(values, (0, 0), 2)

    light = per_cell(now * white) / np.maximum(per_cell(reference * white), 1)
    center = slice(cell // 2, None, cell)
    use = (near[center, center] == 0).astype(np.float32)
    if use.sum() < 5:       # the hand is close to everything: use every cell it does not cover
        use = (rough[center, center] == 0).astype(np.float32)
    # a covered cell takes the light of its visible neighbors
    light = np.where(use > 0, light, spread(light * use) / np.maximum(spread(use), 1e-6)).astype(np.float32)
    return cv2.resize(light, reference.shape[::-1], interpolation=cv2.INTER_LINEAR)


def cells_difference_mask(reference: np.ndarray, now: np.ndarray, cell_size: int,
                          threshold: float = 0.75, limit: float = 25) -> np.ndarray:
    """occlusion_mask finds roughly where the hand is; the difference, corrected for the light, finds its pixels."""
    rough = occlusion_mask(reference, now, np.eye(3), cell_size, threshold)
    if not rough.any():
        return rough
    near = cv2.dilate(rough, np.ones((2 * cell_size + 1, 2 * cell_size + 1), np.uint8))  # one cell around
    expected = np.clip(reference * light_change(reference, now, near, rough, cell_size), 0, 255).astype(np.uint8)
    return cv2.bitwise_and(above(cv2.absdiff(now, expected), limit), near)


def skin_mask(flat: np.ndarray, cr_min: int = 135, cr_max: int = 180,
              cb_min: int = 77, cb_max: int = 127) -> np.ndarray:
    """Pixels inside a fixed range of skin colors. Cannot see a pen, and the range depends on the light."""
    return cv2.inRange(cv2.cvtColor(flat, cv2.COLOR_BGR2YCrCb), (0, cr_min, cb_min), (255, cr_max, cb_max))


def otsu_mask(flat: np.ndarray, minimum: float = 10, blur: int = 5) -> np.ndarray:
    """Color distance with the threshold that best splits it into two groups, chosen again in every frame.

    With no hand there is only one group, and Otsu still splits it. `minimum` prevents that; 0 = plain Otsu.
    """
    distance = paper_distance(flat, blur)
    limit, _ = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return above(distance, max(limit, minimum))


def hysteresis_mask(flat: np.ndarray, low: float = 9, high: float = 18, blur: int = 5) -> np.ndarray:
    """Color distance with two thresholds: a region above `low` counts only if some pixel in it is above `high`."""
    distance = paper_distance(flat, blur)
    count, labels = cv2.connectedComponents(above(distance, low))
    keep = np.zeros(count, np.uint8)
    keep[np.unique(labels[distance > high])] = 255
    keep[0] = 0     # label 0 is everything below `low`
    return keep[labels]


def p_tile_mask(flat: np.ndarray, percent: float = 20, blur: int = 5) -> np.ndarray:
    """The `percent` % of the grid whose color is farthest from the paper, whatever the size of the hand."""
    distance = paper_distance(flat, blur)
    return above(distance, float(np.percentile(distance, 100 - percent)))


def adaptive_mask(now: np.ndarray, block: int = 101, c: float = 10) -> np.ndarray:
    """Pixels darker than the mean of their surroundings minus c. Finds edges and letters more than a hand."""
    return cv2.adaptiveThreshold(now, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block | 1, c)


def k_means_mask(flat: np.ndarray, clusters: int = 4, limit: float = 14, blur: int = 5) -> np.ndarray:
    """Group the colors into clusters; the clusters whose color is far from the paper are the hand. Slow.

    Clustering is unsupervised learning in the lecture: ask before using it in the delivered app.
    """
    ycrcb = to_ycrcb(flat, blur)
    paper = paper_color(ycrcb)
    cv2.setRNGSeed(0)       # the same picture always gives the same clusters
    sample = np.float32(ycrcb[::4, ::4].reshape(-1, 3))     # 1 pixel of 16 is enough to find the centers
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(sample, clusters, None, stop, 2, cv2.KMEANS_PP_CENTERS)
    squared = [cv2.transform(cv2.absdiff(ycrcb, (*map(float, center), 0.0)).astype(np.float32) ** 2, np.ones((1, 3)))
               for center in centers]
    nearest = np.argmin(np.dstack(squared), axis=2)
    is_hand = np.abs(centers[:, 1:] - paper[1:]).max(axis=1) > limit
    return np.where(is_hand[nearest], 255, 0).astype(np.uint8)


def mean_shift_mask(flat: np.ndarray, position: float = 8, color: float = 24,
                    limit: float = 14, blur: int = 5) -> np.ndarray:
    """Mean shift gives each region one color, then the color distance as in color_mask. Very slow.

    Runs on a half-size picture: `position` is in its pixels.
    """
    height, width = flat.shape[:2]
    small = cv2.resize(flat, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    small = cv2.pyrMeanShiftFiltering(small, position, color)
    return color_mask(cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR), limit, blur)


class BackgroundModel:
    """MOG2 learns how each pixel of the flat grid normally looks. What does not fit is covered.

    It needs about 5 frames without a hand first (before that it takes skin for a shadow), and it
    keeps learning, so a hand that stays still slowly becomes background.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._model = None

    def mask(self, flat: np.ndarray, history: int = 200, variance: float = 16,
             ignore_shadows: bool = True) -> np.ndarray:
        first = self._model is None
        if first:
            self._model = cv2.createBackgroundSubtractorMOG2()
        self._model.setHistory(history)
        self._model.setVarThreshold(variance)
        self._model.setDetectShadows(ignore_shadows)
        found = self._model.apply(flat)     # 255 = new, 127 = shadow
        return np.zeros_like(found) if first else above(found, 200)     # nothing is known in the first frame


def grabcut_mask(reference: np.ndarray, now: np.ndarray, flat: np.ndarray, cell_size: int,
                 iterations: int = 2, threshold: float = 0.75, margin: int = 25) -> np.ndarray:
    """occlusion_mask says roughly where the hand is; GrabCut (graph cut) finds its border by color. Slow.

    Runs on a picture 1/3 the size: `margin` is in its pixels.
    """
    rough = occlusion_mask(reference, now, np.eye(3), cell_size, threshold)
    if not rough.any() or rough.all():
        return rough
    height, width = reference.shape
    size = (width // 3, height // 3)
    small = cv2.resize(flat, size, interpolation=cv2.INTER_AREA)
    seed = cv2.resize(rough, size, interpolation=cv2.INTER_NEAREST) > 0
    around = cv2.dilate(seed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin | 1, margin | 1)))
    labels = np.where(around > 0, cv2.GC_PR_BGD, cv2.GC_BGD).astype(np.uint8)
    labels[seed] = cv2.GC_PR_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(small, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), iterations, cv2.GC_INIT_WITH_MASK)
    hand = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.resize(hand, (width, height), interpolation=cv2.INTER_NEAREST)
