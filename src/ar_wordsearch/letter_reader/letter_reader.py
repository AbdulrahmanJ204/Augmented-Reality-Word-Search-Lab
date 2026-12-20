from dataclasses import dataclass

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.fake import fake_recognition
from ar_wordsearch.models import GridOutput, RecognitionOutput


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

    def process(
        self, inp: GridOutput, ctx: StageContext
    ) -> StageResult[RecognitionOutput]:
        # STUB: returns the handout's example letters, tiled to the grid size.
        return StageResult(fake_recognition(inp.rows, inp.cols))
