from dataclasses import dataclass, field
from typing import Literal
from .puzzle_definition import PuzzleDefinition
from .recognition import RecognitionOutput


from .grid import Cell


@dataclass
class WordMatch:
    """One entry per word in the list. Only the first occurrence is reported."""

    word: str
    status: Literal[
        "found", "uncertain", "missing"
    ]  # "uncertain" = only found by tolerant search
    cells: list[Cell] = field(default_factory=list)  # first letter -> last letter

    @property
    def start(self) -> Cell | None:
        return self.cells[0] if self.cells else None

    @property
    def direction(self) -> Cell | None:  # (d_row, d_col), e.g. (0, 1) = left to right
        if len(self.cells) < 2:
            return None
        return (
            self.cells[1][0] - self.cells[0][0],
            self.cells[1][1] - self.cells[0][1],
        )


@dataclass
class SolverOutput:
    matches: list[WordMatch]
    solver_type: str  # e.g. "exact", "exact+tolerant", later "free_path"


@dataclass
class SolverInput:
    letters: RecognitionOutput
    puzzle: PuzzleDefinition