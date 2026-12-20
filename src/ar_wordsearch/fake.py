"""Fake data shared by all stubs, so the pipeline runs before any real algorithm exists."""

import numpy as np

from ar_wordsearch.models import (
    CellReading,
    GridOutput,
    RecognitionOutput,
    SolverOutput,
    WordMatch,
)

# The 12x12 example grid from the course handout.
FAKE_LETTERS = [
    "MINTPJQFXCEH",
    "PRUTTCIGGXAC",
    "IPNOHRENROCB",
    "BICAMERAFJLB",
    "QXSECKLEOKLV",
    "XEWEQSEESUBA",
    "PLLGWJRRRBAT",
    "UCPDCEXHNJKE",
    "CCOETRLXCEBX",
    "XWELZKLCVTLP",
    "CNIZAPSATVAM",
    "MFSATCCCUDIM",
]


def fake_grid(image_shape, cell_size: int = 48) -> GridOutput:
    """A 12x12 grid occupying the middle of the frame, upright, with a blank warped image."""
    h, w = image_shape[:2]
    x0, y0, x1, y1 = 0.2 * w, 0.1 * h, 0.8 * w, 0.9 * h
    rows = cols = 12
    size = rows * cell_size
    sx, sy = size / (x1 - x0), size / (y1 - y0)
    homography = np.array(
        [[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1]]
    )  # frame -> grid
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    return GridOutput(
        found=True,
        corners=corners,
        homography=homography,
        warped=np.full((size, size), 255, np.uint8),
        rows=rows,
        cols=cols,
        cell_size=cell_size,
        confidence=1.0,
    )


def fake_recognition(rows: int, cols: int) -> RecognitionOutput:
    cells = []
    for r in range(rows):
        row = []
        for c in range(cols):
            letter = FAKE_LETTERS[r % 12][c % 12]
            row.append(CellReading([(letter, 0.95), ("O", 0.50), ("Q", 0.40)]))
        cells.append(row)
    return RecognitionOutput(cells)


def fake_solution(words: list[str]) -> SolverOutput:
    """First word 'found' along the top row, second 'uncertain' down the right column, rest missing."""
    matches = []
    for i, word in enumerate(words):
        n = len(word)
        if i == 0 and n <= 12:
            matches.append(WordMatch(word, "found", [(0, c) for c in range(n)]))
        elif i == 1 and n <= 12:
            matches.append(WordMatch(word, "uncertain", [(r, 11) for r in range(n)]))
        else:
            matches.append(WordMatch(word, "missing"))
    return SolverOutput(matches, solver_type="stub")
