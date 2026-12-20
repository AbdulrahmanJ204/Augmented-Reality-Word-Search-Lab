from dataclasses import dataclass


@dataclass
class CellReading:
    candidates: list[
        tuple[str, float]
    ]  # best first, top 3: [("O", 0.85), ("G", 0.82), ("B", 0.71)]

    @property
    def letter(self) -> str:
        return self.candidates[0][0]

    @property
    def confidence(self) -> float:
        return self.candidates[0][1]


@dataclass
class RecognitionOutput:
    cells: list[list[CellReading]]  # cells[row][col]; every cell holds a letter

    def letter_matrix(self) -> list[list[str]]:
        return [[cell.letter for cell in row] for row in self.cells]
