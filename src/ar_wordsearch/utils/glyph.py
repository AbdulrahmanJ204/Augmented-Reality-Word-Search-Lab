
import cv2
import numpy as np

GLYPH_SIZE = 32


def extract_letter(
    cell_gray: np.ndarray,
    ink: np.ndarray | None = None,
) -> np.ndarray | None:
    """Extract the letter from a cell using connected components.

    Keeps meaningful components, including disconnected parts of letters.
    Returns a binary mask cropped to the letter's bounding box.
    """

    if ink is None:
        ink = cv2.threshold(
            cell_gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

    # Correct polarity if the foreground occupies most of the image.
    if np.count_nonzero(ink) > ink.size / 2:
        ink = cv2.bitwise_not(ink)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink,
        connectivity=8,
    )

    keep = []

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        # Remove small components that are likely noise.
        if area >= 5:
            keep.append(i)

    if not keep:
        return None

    # Merge all meaningful components.
    letter_mask = np.isin(labels, keep).astype(np.uint8) * 255

    # Crop around the complete glyph.
    ys, xs = np.nonzero(letter_mask)

    if len(xs) == 0:
        return None

    return letter_mask[
        ys.min():ys.max() + 1,
        xs.min():xs.max() + 1,
    ]


def normalize_glyph(letter: np.ndarray) -> np.ndarray:
    """Resize glyph to 32x32, preserving aspect ratio and centering."""

    ys, xs = np.nonzero(letter)
    canvas = np.zeros((GLYPH_SIZE, GLYPH_SIZE), np.uint8)

    if len(xs) == 0:
        return canvas

    crop = letter[
        ys.min():ys.max() + 1,
        xs.min():xs.max() + 1,
    ]

    h, w = crop.shape
    target = GLYPH_SIZE - 4

    scale = target / max(h, w)

    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA,
    )

    x0 = (GLYPH_SIZE - new_w) // 2
    y0 = (GLYPH_SIZE - new_h) // 2

    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized

    return cv2.GaussianBlur(canvas, (3, 3), 0)


def count_holes(glyph: np.ndarray) -> int:
    """Count enclosed holes in a normalized glyph."""

    binary = (glyph > 100).astype(np.uint8)

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if hierarchy is None:
        return 0

    return sum(
        1
        for i, contour in enumerate(contours)
        if hierarchy[0][i][3] != -1
        and cv2.contourArea(contour) >= 4
    )
