"""Reader evaluation: ground truth, confusion matrix (as a picture, a CSV and an error list).

No GUI code here, so the Lab, the CLI and tools/evaluate_reader.py all share it.
"""
import csv
import string
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.models import RecognitionOutput

LETTERS = string.ascii_uppercase


def load_truth(path: str | Path) -> list[list[str]]:
    """grid.txt: one grid row per line, letters only (spaces ignored). All rows must have the same length."""
    rows = [[ch for ch in line.upper() if ch in LETTERS]
            for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError("The ground-truth file must be a rectangle of letters, one grid row per line")
    return rows


def align_truth(predicted: list[list[str]], truth: list[list[str]]) -> list[list[str]] | None:
    """Rotate the truth by 0/90/180/270 degrees so it matches how the camera saw the paper.

    Returns the rotation with the most matching cells, or None if no rotation has the right shape."""
    pred = np.array(predicted)
    base = np.array(truth)
    best, best_score = None, -1
    for k in range(4):
        candidate = np.rot90(base, -k)                         # k clockwise quarter turns
        if candidate.shape == pred.shape:
            score = int((candidate == pred).sum())
            if score > best_score:
                best, best_score = candidate, score
    return None if best is None else best.tolist()


class ConfusionMatrix:
    """counts[true][predicted] over every cell of every reading added."""

    def __init__(self):
        self.counts = np.zeros((26, 26), np.int64)
        self.readings = 0
        self.examples: dict[tuple[str, str], list[str]] = {}
        self._image: np.ndarray | None = None

    # ----- collecting -----

    def add(self, output: RecognitionOutput, truth: list[list[str]], label: str = "") -> float | None:
        """Add one reading. Returns its accuracy, or None if the grid size does not match the truth."""
        pred = output.letter_matrix()
        aligned = align_truth(pred, truth)
        if aligned is None:
            return None
        correct = 0
        for r, row in enumerate(aligned):
            for c, true_letter in enumerate(row):
                reading = output.cells[r][c]
                self.counts[LETTERS.index(true_letter), LETTERS.index(reading.letter)] += 1
                if true_letter == reading.letter:
                    correct += 1
                else:
                    pair = (true_letter, reading.letter)
                    options = ", ".join(f"{l} {s:.2f}" for l, s in reading.candidates)
                    notes = self.examples.setdefault(pair, [])
                    if len(notes) < 4:
                        notes.append(f"{label or 'reading ' + str(self.readings + 1)} row {r} col {c}: candidates {options}")
        self.readings += 1
        self._image = None
        return correct / (len(aligned) * len(aligned[0]))

    def clear(self) -> None:
        self.__init__()

    # ----- numbers -----

    @property
    def total(self) -> int:
        return int(self.counts.sum())

    @property
    def correct(self) -> int:
        return int(np.trace(self.counts))

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def top_confusions(self, n: int = 10) -> list[tuple[str, str, int]]:
        pairs = [(LETTERS[i], LETTERS[j], int(self.counts[i, j]))
                 for i in range(26) for j in range(26) if i != j and self.counts[i, j] > 0]
        return sorted(pairs, key=lambda item: -item[2])[:n]

    # ----- picture -----

    def render(self) -> np.ndarray:
        """BGR image: rows = true letter, columns = predicted letter."""
        if self._image is not None:
            return self._image
        cell, left, top, bottom = 28, 56, 84, 70
        size = 26 * cell
        image = np.full((top + size + bottom, left + size + 12, 3), 255, np.uint8)
        off_max = max([n for _, _, n in self.top_confusions(1)] or [1])
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i in range(26):
            row_max = max(int(self.counts[i].max()), 1)
            for j in range(26):
                n = int(self.counts[i, j])
                x, y = left + j * cell, top + i * cell
                if n:
                    if i == j:                                                  # correct: green
                        shade = 0.25 + 0.75 * n / row_max
                        color = (int(255 - 120 * shade), 255 - int(40 * shade), int(255 - 160 * shade))
                    else:                                                       # wrong: red
                        shade = 0.4 + 0.6 * np.log1p(n) / np.log1p(off_max)
                        color = (int(255 - 200 * shade), int(255 - 200 * shade), 255)
                    cv2.rectangle(image, (x, y), (x + cell, y + cell), color, -1)
                    cv2.putText(image, str(n), (x + 3, y + cell - 9), font, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.rectangle(image, (x, y), (x + cell, y + cell), (215, 215, 215), 1)
        for i, letter in enumerate(LETTERS):
            cv2.putText(image, letter, (left + i * cell + 8, top - 8), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(image, letter, (left - 22, top + i * cell + 19), font, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(image, f"Confusion matrix   accuracy {self.accuracy:.1%}   "
                           f"({self.correct}/{self.total} cells, {self.readings} readings)",
                    (10, 26), font, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(image, "columns: predicted letter", (left, 52), font, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(image, "rows: true", (4, 52), font, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
        worst = "  ".join(f"{t}>{p} x{n}" for t, p, n in self.top_confusions(8)) or "no errors"
        cv2.putText(image, "most confused (true>read):", (10, top + size + 24), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(image, worst, (10, top + size + 48), font, 0.45, (0, 0, 200), 1, cv2.LINE_AA)
        self._image = image
        return image

    # ----- saving -----

    def save(self, folder: str | Path, name: str = "confusion") -> list[Path]:
        """Writes <name>.png, <name>.csv and <name>_errors.txt. Returns the paths."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        png, table, errors = folder / f"{name}.png", folder / f"{name}.csv", folder / f"{name}_errors.txt"
        cv2.imencode(".png", self.render())[1].tofile(str(png))      # works on any Windows path
        with open(table, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["true\\predicted", *LETTERS])
            for i, letter in enumerate(LETTERS):
                writer.writerow([letter, *self.counts[i].tolist()])
        lines = [f"Accuracy {self.accuracy:.2%} ({self.correct}/{self.total} cells, {self.readings} readings)", "",
                 "Most confused pairs, with example cells (use these for the error analysis in the report):"]
        for true_letter, read_letter, n in self.top_confusions(15):
            lines.append(f"\n{true_letter} read as {read_letter}: {n} times")
            lines += [f"    {note}" for note in self.examples.get((true_letter, read_letter), [])]
        errors.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return [png, table, errors]
