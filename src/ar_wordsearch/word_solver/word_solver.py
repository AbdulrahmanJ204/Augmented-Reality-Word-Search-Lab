from dataclasses import dataclass

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.fake import fake_solution
from ar_wordsearch.models import SolverInput, SolverOutput


@dataclass
class SolverConfig:
    allow_tolerant: bool = param(
        True, group="Tolerant search", help="Retry missing words allowing wrong letters"
    )
    max_substitutions: int = param(2, group="Tolerant search", minimum=1, maximum=2)
    low_confidence: float = param(
        0.8, group="Tolerant search",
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
    name = "default"
    Config = SolverConfig
    is_stub = True

    def process(self, inp: SolverInput, ctx: StageContext) -> StageResult[SolverOutput]:
        # STUB: first word found on the top row, second "uncertain", the rest missing.
        return StageResult(fake_solution(inp.puzzle.words))
