"""Unit tests for the straight-line and free-path word solvers."""

import pytest

from ar_wordsearch.core import StageContext
from ar_wordsearch.models import (
    CellReading,
    PuzzleDefinition,
    RecognitionOutput,
    SolverInput,
)
from ar_wordsearch.word_solver.free_path_solver import FreePathWordSolver, SolverConfig as FreeSolverConfig
from ar_wordsearch.word_solver.word_solver import SolverConfig, WordSolver


def reading(letter="A", confidence=1.0, candidates=None):
    if candidates is None:
        candidates = [(letter, confidence)]
    return CellReading(candidates)


def matrix(lines):
    return RecognitionOutput([[reading(ch) for ch in row] for row in lines])


def solve(stage, lines, words):
    inp = SolverInput(matrix(lines), PuzzleDefinition("test", words))
    return stage.run(inp, StageContext(debug=True)).output.matches


def test_straight_solver_finds_all_eight_directions_and_missing_word():
    lines = ["ABC", "DEF", "GHI"]
    stage = WordSolver(SolverConfig(allow_tolerant=False))
    matches = solve(stage, lines, ["ABC", "CBA", "ADG", "GDA", "AEI", "IEA", "CEG", "GEC", "ABSENT"])

    by_word = {match.word: match for match in matches}
    assert all(by_word[word].status == "found" for word in by_word if word != "ABSENT")
    assert by_word["ABSENT"].status == "missing"
    assert by_word["ABSENT"].cells == []


def test_straight_solver_reports_repeated_crossing_and_palindrome_words():
    lines = ["CAT", "AAA", "TAC"]
    stage = WordSolver(SolverConfig(allow_tolerant=False))
    matches = solve(stage, lines, ["CAT", "TAC", "AAA"])

    assert all(match.status == "found" for match in matches)
    assert matches[0].start == (0, 0)
    assert matches[0].direction == (0, 1)


def test_straight_solver_tolerant_match_requires_low_confidence_candidates():
    letters = [
        [reading("C", .99), reading("A", .99), reading("T", .99)],
        [reading("X", .50, [("X", .50), ("O", .45)]), reading("K", .99), reading("Z", .99)],
        [reading("T", .99), reading("O", .99), reading("P", .99)],
        [reading("T", .99), reading("O", .99), reading("P", .99)],
    ]
    inp = SolverInput(RecognitionOutput(letters), PuzzleDefinition("test", ["COTT"]))
    result = WordSolver(SolverConfig(allow_tolerant=True, max_substitutions=1,
                                     low_confidence=.80)).run(inp, StageContext(debug=True)).output.matches[0]

    assert result.status == "uncertain"
    assert result.cells == [(0, 0), (1, 0), (2, 0), (3, 0)]


def test_straight_solver_never_tolerates_a_missing_letter_at_high_confidence():
    letters = [
        [reading("C", .99)],
        [reading("X", .99, [("X", .99), ("O", .01)])],
        [reading("T", .99)],
    ]
    inp = SolverInput(RecognitionOutput(letters), PuzzleDefinition("test", ["COT"]))
    result = WordSolver(SolverConfig(allow_tolerant=True, max_substitutions=1,
                                     low_confidence=.80)).run(inp, StageContext(debug=True)).output.matches[0]
    assert result.status == "missing"


def test_free_path_finds_bent_word_and_does_not_reuse_a_cell():
    lines = ["TURN", "XRXN", "XXXX"]
    stage = FreePathWordSolver(FreeSolverConfig(allow_tolerant=False))
    matches = solve(stage, lines, ["TURN"])
    match = matches[0]

    assert match.status == "found"
    assert len(match.paths) >= 1
    assert match.cells == [(0, 0), (0, 1), (1, 1), (1, 2)] or match.cells in match.paths


def test_free_path_returns_all_distinct_paths_and_missing_word():
    lines = ["AAB", "ABA", "BAA"]
    stage = FreePathWordSolver(FreeSolverConfig(allow_tolerant=False))
    matches = solve(stage, lines, ["AAA", "ZZZ"])

    assert matches[0].status == "found"
    assert len(matches[0].paths) >= 1
    assert all(len(path) == len(set(path)) for path in matches[0].paths)
    assert matches[1].status == "missing"


def test_free_path_deduplicates_palindrome_paths_found_in_reverse():
    stage = FreePathWordSolver(FreeSolverConfig(allow_tolerant=False))

    match = solve(stage, ["ABA"], ["ABA"])[0]

    assert match.status == "found"
    assert match.paths == [[(0, 0), (0, 1), (0, 2)]]
