"""Unit tests for ar_rendering/renderer.py. Run: uv run pytest"""
import numpy as np
import pytest

from ar_wordsearch import testbench
from ar_wordsearch.ar_rendering import renderer as R
from ar_wordsearch.core import StageContext
from ar_wordsearch.models import Frame, RenderInput, SolverOutput, WordMatch


@pytest.fixture
def grid():
    return testbench.true_grid(0)


@pytest.fixture
def make_input(grid):
    def make(**changes):
        values = dict(frame=Frame(testbench.SampleSource().read().image, 0, 0.0), homography=grid.homography,
                      grid=grid, solution=testbench.true_solution(), state="TRACK", fps=20.0)
        return RenderInput(**{**values, **changes})
    return make


# ----- lesson 2: drawing on the flat grid -----

def flat_colors(grid, solution):
    drawn = R.draw_overlay(grid, solution, 16)
    return drawn[0] if isinstance(drawn, tuple) else drawn


def test_line_covers_the_center_of_every_letter(grid):
    solution = testbench.true_solution()
    for i, match in enumerate(solution.matches):
        colors = flat_colors(grid, SolverOutput([WordMatch("X", "missing")] * i + [match], "t"))
        for cell in match.cells:
            x, y = grid.cell_center_grid(cell)
            assert tuple(colors[int(y), int(x)]) == R.COLORS[i]


def test_line_has_round_ends(grid):
    colors = flat_colors(grid, SolverOutput([WordMatch("AB", "found", [(4, 4), (4, 5)])], "t"))
    x, y = (int(v) for v in grid.cell_center_grid((4, 4)))
    assert colors[y, x - 6].any()           # the line goes a little past the first center
    assert not colors[y - 7, x - 7].any()   # but its corner is cut: round, not square


def test_missing_words_are_not_drawn(grid):
    assert not flat_colors(grid, SolverOutput([WordMatch("ROBOT", "missing")], "t")).any()


def test_overlay_is_redrawn_only_when_something_changes(make_input, monkeypatch):
    calls = []
    original = R.draw_overlay
    monkeypatch.setattr(R, "draw_overlay", lambda *args: calls.append(1) or original(*args))
    stage = R.Renderer()
    for _ in range(3):
        stage.run(make_input())
    assert len(calls) == 1
    stage.run(make_input(solution=SolverOutput([WordMatch("AB", "found", [(4, 4), (4, 5)])], "t")))
    assert len(calls) == 2
    stage.config.line_thickness = 20
    stage.run(make_input(solution=SolverOutput([WordMatch("AB", "found", [(4, 4), (4, 5)])], "t")))
    assert len(calls) == 3


def test_works_before_the_puzzle_is_solved_and_keeps_the_camera_frame(make_input):
    inp = make_input(homography=None, grid=None, solution=None, state="SEARCH")
    before = inp.frame.image.copy()
    out = R.Renderer().run(inp, StageContext(debug=True)).output.image
    assert out.shape == before.shape
    assert np.array_equal(inp.frame.image, before)  # it draws on a copy
