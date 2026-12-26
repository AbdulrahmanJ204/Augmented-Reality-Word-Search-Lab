import cv2
import numpy as np

GLYPH_SIZE = 32   # templates and the Reader must use the same size, so it is a constant, not a config


def extract_letter(cell_gray: np.ndarray, ink: np.ndarray | None = None) -> np.ndarray | None:
    """Separate the letter from the cell background (connected components). None if no letter found.

    cell_gray: the cell crop. ink: optional ready 0/255 ink mask of the same size (otherwise Otsu here).
    Returns a 0/255 mask (letter = 255).
    """
    if ink is None:
        ink = cv2.threshold(cell_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = ink.shape[:2]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_area = max(4, int(0.01 * h * w))
    keep = []
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        touches_border = x <= 0 or y <= 0 or x + cw >= w or y + ch >= h
        if area >= min_area and not touches_border:   # border-touching blobs are neighbours or grid lines
            keep.append(i)
    if not keep and count > 1:                        # fallback: the biggest blob, whatever it touches
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[biggest, cv2.CC_STAT_AREA] >= min_area:
            keep = [biggest]
    if not keep:
        return None
    return np.isin(labels, keep).astype(np.uint8) * 255


def normalize_glyph(letter: np.ndarray) -> np.ndarray:
    """Crop to the letter's bounding box, resize to GLYPH_SIZE x GLYPH_SIZE keeping aspect ratio, center.
    Used by BOTH the template generator and the Letter Reader."""
    ys, xs = np.nonzero(letter)
    canvas = np.zeros((GLYPH_SIZE, GLYPH_SIZE), np.uint8)
    if len(xs) == 0:
        return canvas
    crop = letter[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    target = GLYPH_SIZE - 4                           # small border around the letter
    scale = target / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0, y0 = (GLYPH_SIZE - new_w) // 2, (GLYPH_SIZE - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return cv2.GaussianBlur(canvas, (3, 3), 0)         # soften so a 1-pixel shift does not hurt matching


def count_holes(glyph: np.ndarray) -> int:
    """Number of enclosed holes (B=2, A D O P Q R=1, others 0) in a normalized glyph."""
    binary = (glyph > 100).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    return sum(1 for i, c in enumerate(contours) if hierarchy[0][i][3] != -1 and cv2.contourArea(c) >= 4)
