from dataclasses import dataclass
import numpy as np
import cv2
from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.fake import fake_recognition

from ar_wordsearch.assets.fonts import load_templates
from ar_wordsearch.utils.glyph import normalize_glyph
from ar_wordsearch.utils.glyph import extract_letter
from ar_wordsearch.models import GridOutput, RecognitionOutput, CellReading


@dataclass
class ReaderConfig:
    cell_margin: float = param(
        0.1,
        minimum=0.0,
        maximum=0.3,
        step=0.05,
        help="Fraction of the cell border ignored",
    )
    use_hole_feature: bool = param(True, help="Second feature for O/Q/D, I/L, U/V")
    hole_penalty: float = param(
    0.08,
    minimum=0.0,
    maximum=0.3,
    step=0.01,
    help="Score penalty when candidate hole count differs from input glyph",
)
    min_confidence: float = param(0.5, minimum=0.0, maximum=1.0, step=0.05)


@register
class LetterReader(Stage[GridOutput, RecognitionOutput]):
    """Reads every cell of the rectified grid.

    Steps per cell: crop (using grid.cell_size and cell_margin) -> separate the letter from
    the background (connected components) -> normalize size and position (utils/glyph, shared
    with the template generator) -> template matching against all fonts.
    Returns for each cell the TOP 3 candidates with confidences, best first.
    Reads the image exactly as given; trying the four grid rotations is the controller's job.
    Needs the one-time templates (tools/generate_templates.py).
    Helpers (signatures only): utils/glyph.
    """

    role = "reader"
    name = "template"
    Config = ReaderConfig
    is_stub = True
    _templates = None

    def _load_normalized_templates(self):
        if self._templates is None:
            raw_templates = load_templates()

            self._templates = {
                letter: [
                    normalize_glyph(image)
                    for font_templates in raw_templates.values()
                    if letter in font_templates
                    for image in [font_templates[letter]]
                ]
                for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            }

        return self._templates
    def _match_glyph(self, glyph: np.ndarray) -> list[tuple[str, float]]:
        templates = self._load_normalized_templates()

        scores = {}

        for letter, images in templates.items():
            best_score = -1.0

            for template in images:
                result = cv2.matchTemplate(
                    glyph,
                    template,
                    cv2.TM_CCOEFF_NORMED,
                )

                score = float(result[0, 0])

                if score > best_score:
                    best_score = score

            scores[letter] = best_score

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return ranked[:3]
    def _read_cell(self, cell_gray: np.ndarray) -> list[tuple[str, float]]:
        glyph = extract_letter(cell_gray)

        if glyph is None:
            return []

        normalized = normalize_glyph(glyph)

        return self._match_glyph(normalized)

    # def process(
    #     self, inp: GridOutput, ctx: StageContext
    # ) -> StageResult[RecognitionOutput]:
    #     # STUB: returns the handout's example letters, tiled to the grid size.
    #     return StageResult(fake_recognition(inp.rows, inp.cols))
    def process(
        self, inp: GridOutput, ctx: StageContext
    ) -> StageResult[RecognitionOutput]:

        if not inp.found or inp.warped is None:
            return StageResult(RecognitionOutput(cells=[]))

        cell_size = inp.cell_size
        margin = int(cell_size * self.config.cell_margin)

        cells = []

        for row in range(inp.rows):
            row_readings = []

            for col in range(inp.cols):
                y1 = row * cell_size + margin
                y2 = (row + 1) * cell_size - margin

                x1 = col * cell_size + margin
                x2 = (col + 1) * cell_size - margin

                cell_gray = inp.warped[y1:y2, x1:x2]

                candidates = self._read_cell(cell_gray)

                row_readings.append(
                    CellReading(candidates=candidates)
                )

            cells.append(row_readings)

        return StageResult(
            RecognitionOutput(cells=cells)
        )
