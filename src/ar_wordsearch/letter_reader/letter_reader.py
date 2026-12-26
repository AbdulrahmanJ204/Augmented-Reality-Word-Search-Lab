
from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.assets.fonts import LETTERS, load_templates
from ar_wordsearch.models import CellReading, GridOutput, RecognitionOutput
from ar_wordsearch.utils.glyph import count_holes, extract_letter, normalize_glyph


HOLES = {
    **{c: 0 for c in LETTERS},
    **{c: 1 for c in "ADOPQR"},
    "B": 2,
}


def fallback_templates() -> dict[str, dict[str, np.ndarray]]:
    """Generate fallback templates using OpenCV built-in fonts."""

    fonts = {
        "simplex": cv2.FONT_HERSHEY_SIMPLEX,
        "duplex": cv2.FONT_HERSHEY_DUPLEX,
        "complex": cv2.FONT_HERSHEY_COMPLEX,
        "triplex": cv2.FONT_HERSHEY_TRIPLEX,
    }

    result = {}

    for name, font in fonts.items():
        result[name] = {}

        for letter in LETTERS:
            canvas = np.zeros((192, 192), np.uint8)

            (w, h), _ = cv2.getTextSize(
                letter,
                font,
                4.0,
                8,
            )

            cv2.putText(
                canvas,
                letter,
                ((192 - w) // 2, (192 + h) // 2),
                font,
                4.0,
                255,
                8,
                cv2.LINE_AA,
            )

            result[name][letter] = canvas

    return result


@dataclass
class ReaderConfig:
    cell_margin: float = param(
        0.1,
        minimum=0.0,
        maximum=0.3,
        step=0.05,
        help="Fraction of the cell border ignored",
    )

    use_hole_feature: bool = param(
        True,
        help="Use hole count as a secondary feature",
    )

    min_confidence: float = param(
        0.5,
        minimum=0.0,
        maximum=1.0,
        step=0.05,
    )


@register
class LetterReader(Stage[GridOutput, RecognitionOutput]):
    """Read every cell of the rectified grid using template matching."""

    role = "reader"
    name = "template"
    Config = ReaderConfig

    def __init__(self, config=None):
        super().__init__(config)
        self._letters, self._matrix = self._load_template_matrix()

    @staticmethod
    def _unit_rows(images: list[np.ndarray]) -> np.ndarray:
        """Convert glyphs to zero-mean unit-length vectors."""

        rows = np.array(
            [g.astype(np.float32).ravel() for g in images]
        )

        rows -= rows.mean(axis=1, keepdims=True)

        return rows / (
            np.linalg.norm(rows, axis=1, keepdims=True) + 1e-6
        )

    def _load_template_matrix(self):
        """Load templates once and prepare their normalized vectors."""

        try:
            templates = load_templates()
        except Exception:
            templates = fallback_templates()

        letters = []
        glyphs = []

        for font_letters in templates.values():
            for letter, image in font_letters.items():
                letters.append(letter)
                glyphs.append(normalize_glyph(image))

        return np.array(letters), self._unit_rows(glyphs)

    def process(
        self,
        inp: GridOutput,
        ctx: StageContext,
    ) -> StageResult[RecognitionOutput]:

        cfg = self.config

        warped = inp.warped

        # Binarize the complete grid only once.
        ink = cv2.threshold(
            warped,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        cell = inp.cell_size
        margin = int(cell * cfg.cell_margin)

        cells = []
        glyphs = []
        positions = []

        # Extract glyphs from every cell.
        for r in range(inp.rows):
            cells.append([None] * inp.cols)

            for c in range(inp.cols):

                crop = ink[
                    r * cell + margin:(r + 1) * cell - margin,
                    c * cell + margin:(c + 1) * cell - margin,
                ]

                letter = extract_letter(crop, crop)

                if letter is None:
                    cells[r][c] = CellReading([
                        ("E", 0.0),
                        ("T", 0.0),
                        ("A", 0.0),
                    ])

                else:
                    glyphs.append(normalize_glyph(letter))
                    positions.append((r, c))

        # Match all extracted glyphs in one vectorized operation.
        if glyphs:

            queries = self._unit_rows(glyphs)

            scores = queries @ self._matrix.T

            for (r, c), glyph, row in zip(
                positions,
                glyphs,
                scores,
            ):
                cells[r][c] = self._reading(row, glyph)

        output = RecognitionOutput(cells)

        debug = {}
        metrics = {}

        if ctx.debug:

            view = cv2.cvtColor(
                warped,
                cv2.COLOR_GRAY2BGR,
            )

            for r in range(inp.rows):
                for c in range(inp.cols):

                    reading = cells[r][c]

                    color = (
                        (0, 160, 0)
                        if reading.confidence >= 0.75
                        else (0, 0, 255)
                    )

                    cv2.putText(
                        view,
                        reading.letter,
                        (
                            c * cell + cell // 4,
                            r * cell + 3 * cell // 4,
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        cell / 40,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

            debug["letters"] = view

            metrics["mean_confidence"] = float(
                np.mean([
                    x.confidence
                    for row in cells
                    for x in row
                ])
            )

        return StageResult(output, debug, metrics)

    def _reading(
        self,
        scores: np.ndarray,
        glyph: np.ndarray,
    ) -> CellReading:

        # Keep the highest score for each letter across all fonts.
        best = {}

        for letter, score in zip(
            self._letters,
            scores,
        ):

            if score > best.get(letter, -2.0):
                best[letter] = float(score)

        # Apply hole-count penalty as a secondary feature.
        if self.config.use_hole_feature:

            holes = count_holes(glyph)

            for letter in best:

                if HOLES[letter] != holes:
                    best[letter] -= 0.15

        # Return the three best candidates.
        top = sorted(
            best.items(),
            key=lambda item: -item[1],
        )[:3]

        return CellReading([
            (
                letter,
                float(np.clip(score, 0.0, 1.0)),
            )
            for letter, score in top
        ])
