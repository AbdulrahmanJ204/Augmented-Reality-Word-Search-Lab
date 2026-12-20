import numpy as np

GLYPH_SIZE = 32   # templates and the Reader must use the same size, so it is a constant, not a config


def extract_letter(cell_gray: np.ndarray) -> np.ndarray | None:
    """Separate the letter from the cell background (connected components). None if no letter found."""
    raise NotImplementedError


def normalize_glyph(letter: np.ndarray) -> np.ndarray:
    """Crop to the letter's bounding box, resize to GLYPH_SIZE x GLYPH_SIZE keeping aspect ratio, center.
    Used by BOTH the template generator and the Letter Reader."""
    raise NotImplementedError