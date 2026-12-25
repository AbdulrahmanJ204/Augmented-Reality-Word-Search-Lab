import numpy as np
import cv2
from ar_wordsearch.utils.threshold import binarize

GLYPH_SIZE = 32   # templates and the Reader must use the same size, so it is a constant, not a config


def extract_letter(cell_gray: np.ndarray) -> np.ndarray | None:
    if cell_gray is None or cell_gray.size == 0:
        return None

    binary = binarize(cell_gray, method="otsu")
    if np.count_nonzero(binary) > binary.size // 2:
        binary = cv2.bitwise_not(binary)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    if num_labels <= 1:
        return None

    components = []

    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        if area < 5:
            continue

        components.append((x, y, w, h, area, i))

    if not components:
        return None

    x_min = min(c[0] for c in components)
    y_min = min(c[1] for c in components)
    x_max = max(c[0] + c[2] for c in components)
    y_max = max(c[1] + c[3] for c in components)

    letter_mask = np.zeros_like(binary)

    for _, _, _, _, _, label_id in components:
        letter_mask[labels == label_id] = 255

    return letter_mask[y_min:y_max, x_min:x_max]


def normalize_glyph(letter: np.ndarray) -> np.ndarray:
    points = cv2.findNonZero(letter)

    if points is None:
        return np.zeros((GLYPH_SIZE, GLYPH_SIZE), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(points)
    cropped = letter[y:y + h, x:x + w]

    scale = (GLYPH_SIZE - 4) / max(w, h)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_NEAREST
    )

    canvas = np.zeros((GLYPH_SIZE, GLYPH_SIZE), dtype=np.uint8)

    x_offset = (GLYPH_SIZE - new_w) // 2
    y_offset = (GLYPH_SIZE - new_h) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas

def count_holes(glyph: np.ndarray) -> int:
    """Count enclosed background regions inside a binary glyph.

    Expected format: white glyph on black background.
    """
    binary = np.where(glyph > 0, 255, 0).astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if hierarchy is None:
        return 0

    holes = 0

    for index, contour in enumerate(contours):
        parent = hierarchy[0][index][3]

        if parent != -1:
            holes += 1

    return holes
