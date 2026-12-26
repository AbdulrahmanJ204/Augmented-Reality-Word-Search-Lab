import cv2
import numpy as np

from ar_wordsearch.core import StageContext
from ar_wordsearch.letter_reader.letter_reader import LetterReader
from ar_wordsearch.models import GridOutput


def glyph(character):
    image = np.zeros((32, 32), np.uint8)
    cv2.putText(
        image,
        character,
        (3, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        255,
        2,
        cv2.LINE_AA,
    )
    return image


def test_reader_returns_three_ranked_template_candidates():
    templates = {letter: [glyph(letter)] for letter in "ABCD"}
    stage = LetterReader()
    stage._templates = templates

    candidates = stage._match_glyph(glyph("A"))

    assert len(candidates) == 3
    assert candidates[0][0] == "A"
    assert len({letter for letter, _ in candidates}) == 3
    assert [score for _, score in candidates] == sorted(
        (score for _, score in candidates), reverse=True
    )


def test_reader_returns_no_cells_when_grid_was_not_detected():
    result = LetterReader().run(
        GridOutput(found=False), StageContext()
    ).output

    assert result.cells == []
