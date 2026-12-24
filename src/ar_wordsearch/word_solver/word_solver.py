from dataclasses import dataclass

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import SolverInput, SolverOutput, WordMatch

DIRECTIONS = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, -1),
    (-1, 0),
    (-1, -1),
    (1, -1),
]  # the 8 directions


@dataclass
class SolverConfig:
    allow_tolerant: bool = param(
        True, group="Tolerant search", help="Retry missing words allowing wrong letters"
    )
    max_substitutions: int = param(2, group="Tolerant search", minimum=1, maximum=2)
    low_confidence: float = param(
        0.8,
        group="Tolerant search",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="Only cells below this may be substituted",
    )


@register
class WordSolver(Stage[SolverInput, SolverOutput]):
    """Finds each word of the list in the letter matrix.

    Exact search in 8 directions (palindromes, crossing words, words not in the grid).
    For missing words: tolerant search substituting up to max_substitutions low-confidence
    cells using their next candidates; such matches get status "uncertain".
    Never reports a missing word as found. One WordMatch per word, first occurrence only.
    Set solver_type in the output ("exact", "exact+tolerant").
    """

    role = "solver"
    name = "straight lines"
    Config = SolverConfig

    def process(self, inp: SolverInput, ctx: StageContext) -> StageResult[SolverOutput]:
        cfg = self.config
        cells = inp.letters.cells
        rows, cols = len(cells), len(cells[0])
        matches = [self._exact(word, cells, rows, cols) for word in inp.puzzle.words]
        solver_type = "exact"
        if cfg.allow_tolerant:
            solver_type = "exact+tolerant"
            for i, match in enumerate(matches):
                if match.status == "missing":
                    matches[i] = self._tolerant(match.word, cells, rows, cols)
        metrics = (
            {
                "found": float(sum(m.status == "found" for m in matches)),
                "uncertain": float(sum(m.status == "uncertain" for m in matches)),
            }
            if ctx.debug
            else {}
        )
        return StageResult(SolverOutput(matches, solver_type), metrics=metrics)

    @staticmethod
    def _path(word, r, c, d, rows, cols):
        """Cells of `word` starting at (r, c) going in direction d, or None if it leaves the grid."""
        end_r, end_c = r + d[0] * (len(word) - 1), c + d[1] * (len(word) - 1)
        if not (0 <= end_r < rows and 0 <= end_c < cols):
            return None
        return [(r + d[0] * i, c + d[1] * i) for i in range(len(word))]

    def _exact(self, word, cells, rows, cols) -> WordMatch:
        for r in range(rows):
            for c in range(cols):
                if cells[r][c].letter != word[0]:
                    continue
                for d in DIRECTIONS:
                    path = self._path(word, r, c, d, rows, cols)
                    if path and all(
                        cells[y][x].letter == ch for (y, x), ch in zip(path, word)
                    ):
                        return WordMatch(word, "found", [path])
        return WordMatch(word, "missing")

    def _tolerant(self, word, cells, rows, cols) -> WordMatch:
        """Allow wrong letters in low-confidence cells when the right letter is one of their candidates."""
        cfg = self.config
        if len(word) < 4:  # short words match by luck
            return WordMatch(word, "missing")
        best_path, best_cost = None, cfg.max_substitutions + 1
        for r in range(rows):
            for c in range(cols):
                for d in DIRECTIONS:
                    path = self._path(word, r, c, d, rows, cols)
                    if not path:
                        continue
                    cost = 0
                    for (y, x), ch in zip(path, word):
                        reading = cells[y][x]
                        if reading.letter == ch:
                            continue
                        known = {letter for letter, _ in reading.candidates}
                        if ch in known and reading.confidence < cfg.low_confidence:
                            cost += 1
                        else:
                            cost = best_cost  # impossible: stop this path
                            break
                        if cost >= best_cost:
                            break
                    if cost < best_cost:
                        best_path, best_cost = path, cost
        if best_path is None:
            return WordMatch(word, "missing")
        return WordMatch(word, "uncertain", [best_path])
