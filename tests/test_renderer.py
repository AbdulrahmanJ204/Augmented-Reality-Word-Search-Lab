"""Unit tests for ar_rendering/renderer.py. Run: uv run pytest"""
import numpy as np
import pytest

from ar_wordsearch import testbench
from ar_wordsearch.ar_rendering import demo
from ar_wordsearch.ar_rendering import renderer as R
from ar_wordsearch.ar_rendering.measure import renderer_alone, reprojection_error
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
    return R.draw_overlay(grid, solution, 16)[0]


def test_line_covers_the_center_of_every_letter(grid):
    solution = testbench.true_solution()
    for i, match in enumerate(solution.matches):
        colors = flat_colors(grid, SolverOutput([WordMatch("X", "missing")] * i + [match], "t"))
        for cell in match.cells:
            x, y = grid.cell_center_grid(cell)
            assert tuple(colors[int(y), int(x)]) == R.COLORS[i]


def test_line_has_round_ends(grid):
    colors = flat_colors(grid, SolverOutput([WordMatch("AB", "found", [[(4, 4), (4, 5)]])], "t"))
    x, y = (int(v) for v in grid.cell_center_grid((4, 4)))
    assert colors[y, x - 6].any()           # the line goes a little past the first center
    assert not colors[y - 7, x - 7].any()   # but its corner is cut: round, not square


def test_word_line_has_an_arrowhead_at_its_last_letter(grid):
    colors = flat_colors(
        grid,
        SolverOutput([WordMatch("AB", "found", [[(4, 4), (4, 5)]])], "t"),
    )
    end_x, end_y = (int(v) for v in grid.cell_center_grid((4, 5)))
    assert colors[end_y - 5, end_x - 9].any()


def test_uncertain_word_has_question_mark_badge_above_start(grid):
    match = WordMatch("AB", "uncertain", [[(4, 4), (4, 5)]])
    colors, coverage = R.draw_overlay(grid, SolverOutput([match], "t"), 16)
    start_x, start_y = (int(v) for v in grid.cell_center_grid((4, 4)))
    radius = max(16, round(grid.cell_size * 0.19))
    badge_x = int(np.clip(start_x, radius + 1, grid.cols * grid.cell_size - radius - 2))
    badge_y = max(radius + 1, start_y - radius - 2)

    assert tuple(colors[badge_y, badge_x]) == R.RED
    assert coverage[badge_y, badge_x] == 255


def test_found_word_does_not_have_question_mark_badge(grid):
    match = WordMatch("AB", "found", [[(4, 4), (4, 5)]])
    colors, _ = R.draw_overlay(grid, SolverOutput([match], "t"), 16)
    start_x, start_y = (int(v) for v in grid.cell_center_grid((4, 4)))
    radius = max(4, round(grid.cell_size * 0.19))
    badge_y = start_y - radius - 2
    badge_x = start_x + radius - 3

    assert not colors[badge_y, badge_x].any()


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
    stage.run(make_input(solution=SolverOutput([WordMatch("AB", "found", [[(4, 4), (4, 5)]])], "t")))
    assert len(calls) == 2
    stage.config.line_thickness = 20
    stage.run(make_input(solution=SolverOutput([WordMatch("AB", "found", [[(4, 4), (4, 5)]])], "t")))
    assert len(calls) == 3


def test_works_before_the_puzzle_is_solved_and_keeps_the_camera_frame(make_input):
    inp = make_input(homography=None, grid=None, solution=None, state="SEARCH")
    before = inp.frame.image.copy()
    out = R.Renderer().run(inp, StageContext(debug=True)).output.image
    assert out.shape == before.shape
    assert np.array_equal(inp.frame.image, before)  # it draws on a copy


# ----- lesson 3: homography -----

def test_projected_point_lands_where_the_letter_is_on_the_frame(grid):
    for cell in [(0, 0), (0, 9), (5, 5), (9, 0), (9, 9)]:
        dot = np.zeros((480, 480), np.uint8)
        x, y = (int(v) for v in grid.cell_center_grid(cell))
        dot[y - 3:y + 4, x - 3:x + 4] = 255
        ys, xs = np.nonzero(R.project(dot, grid.homography, (720, 1280)) > 127)
        true_x, true_y = grid.cell_center_frame(cell)
        assert abs(xs.mean() - true_x) < 1 and abs(ys.mean() - true_y) < 1


def test_lines_change_the_letters_on_the_frame_and_nothing_far_away(make_input, grid):
    inp = make_input()
    image = R.Renderer().run(inp).output.image
    changed = (image != inp.frame.image).any(axis=2)
    for cell in testbench.EXPECTED["CAMERA"]:
        x, y = grid.cell_center_frame(cell)
        assert changed[int(y) - 2:int(y) + 3, int(x) - 2:int(x) + 3].any()
    x, y = grid.cell_center_frame((5, 0))  # no word goes through this cell
    assert not changed[int(y), int(x)]


# ----- lesson 4: masks and blending -----

@pytest.mark.parametrize("alpha", [0.1, 0.5, 1.0])
def test_blend_follows_the_formula_inside_a_line(alpha):
    image = np.full((1, 2, 3), 200, np.uint8)
    colors = np.zeros((1, 2, 3), np.uint8)
    colors[0, 0] = (60, 76, 231)
    R.blend(image, colors, np.uint8([[255, 0]]), alpha)
    assert np.abs(image[0, 0] - ((1 - alpha) * 200 + alpha * np.array([60, 76, 231]))).max() <= 1
    assert (image[0, 1] == 200).all()       # no line here: unchanged


def test_blend_changes_every_line_pixel_and_only_those():
    rng = np.random.default_rng(0)
    before = rng.integers(0, 256, (60, 80, 3), np.uint8)
    coverage = np.zeros((60, 80), np.uint8)
    coverage[10:20, 5:30], coverage[40:59, 50:80] = 255, 128      # two separate parts, one at the picture's edge
    colors = np.uint8(np.full((60, 80, 3), (60, 76, 231)) * (coverage[..., None] / 255.0))
    image = before.copy()
    R.blend(image, colors, coverage, 0.5)
    weight = 0.5 * coverage[..., None] / 255.0
    assert np.abs(image - (before * (1 - weight) + colors * 0.5)).max() <= 1
    assert np.array_equal(image[coverage == 0], before[coverage == 0])


def test_blend_without_any_line_changes_nothing():
    image = np.full((20, 20, 3), 90, np.uint8)
    R.blend(image, np.zeros((20, 20, 3), np.uint8), np.zeros((20, 20), np.uint8), 0.5)
    assert (image == 90).all()


def test_line_edges_are_not_darker_than_both_the_paper_and_the_line(make_input, grid):
    white = Frame(np.full((720, 1280, 3), 255, np.uint8), 0, 0.0)
    stage = R.Renderer()
    stage.config.alpha = 1.0
    image = stage.run(make_input(frame=white)).output.image.astype(int)
    x, y = (int(v) for v in grid.cell_center_frame((0, 3)))   # the middle of CAMERA, a nearly flat line
    column = image[y - 14:y + 15, x]
    assert (column >= np.array(R.COLORS[0]) - 3).all()        # dark edges would fall below the line color
    assert (column[[0, -1]] == 255).all()


# ----- lesson 5: smoothing over time -----

SIZE = testbench.SIZE


def moved(dx):
    """frame -> grid homography of the sample paper shifted dx pixels to the right."""
    return testbench.true_grid(0).homography @ np.array([[1, 0, -dx], [0, 1, 0], [0, 0, 1.0]])


def smooth(smoother, dx, amount=0.5, max_jump=40.0):
    smoother.smooth(moved(dx), SIZE, SIZE, amount, max_jump)
    return smoother.corners - testbench.corners_at(0)


def test_smoothing_averages_the_old_and_the_new_position():
    s = R.PoseSmoother()
    smooth(s, 0)
    assert np.allclose(smooth(s, 10), [5, 0], atol=0.05)
    assert s.gap == pytest.approx(5, abs=0.05)
    assert np.allclose(smooth(s, 10), [7.5, 0], atol=0.05)


def test_no_averaging_on_a_big_jump_or_when_smoothing_is_off():
    s = R.PoseSmoother()
    smooth(s, 0)
    assert np.allclose(smooth(s, 60), [60, 0], atol=0.05)
    assert np.allclose(smooth(s, 70, amount=0.0), [70, 0], atol=0.05)


def test_smoothing_reduces_shaking():
    rng, s, drawn, given = np.random.default_rng(0), R.PoseSmoother(), [], []
    for _ in range(200):
        given.append(rng.normal(0, 2))
        drawn.append(smooth(s, given[-1])[0, 0])
    assert np.std(drawn) < 0.7 * np.std(given)


def test_old_position_is_forgotten_when_the_paper_is_lost(make_input):
    stage = R.Renderer()
    stage.run(make_input())
    stage.run(make_input(homography=None))
    assert stage._smoother.corners is None


# ----- lesson 6: not drawing over a hand -----

def test_line_stops_at_a_covered_cell_and_continues_elsewhere(make_input, grid):
    inp = make_input()
    x, y = (int(v) for v in grid.cell_center_frame((0, 3)))      # the third letter of CAMERA
    inp.frame.image[y - 26:y + 27, x - 26:x + 27] = (125, 160, 215)
    stage = R.Renderer()
    result = stage.run(inp, StageContext(debug=True))
    changed = (result.output.image != inp.frame.image).any(axis=2)
    assert not changed[y - 8:y + 9, x - 8:x + 9].any()
    x2, y2 = (int(v) for v in grid.cell_center_frame((0, 5)))
    assert changed[y2 - 8:y2 + 9, x2 - 8:x2 + 9].any()
    assert result.metrics["covered_percent"] > 0.5

    stage.config.hide_covered = False
    changed = (stage.run(inp).output.image != inp.frame.image).any(axis=2)
    assert changed[y - 5:y + 6, x - 5:x + 6].all()


@pytest.fixture(scope="module")
def hand_frames():
    """10 frames without the hand (some methods learn from them), then one with it."""
    scene = demo.Scene("hand")
    return [scene.input(i) for i in (*range(10), 45)]


@pytest.mark.parametrize("method", R.OCCLUSION_METHODS)
def test_every_occlusion_method_runs_from_the_renderer(method, hand_frames):
    stage = R.Renderer()
    stage.config.occlusion_method = method
    for inp in hand_frames:
        result = stage.run(inp, StageContext(debug=True))
    covered = result.debug_images["covered"]
    assert covered.shape == inp.grid.warped.shape and covered.dtype == np.uint8
    assert set(np.unique(covered)) <= {0, 255}
    assert 5 < result.metrics["covered_percent"] < 60


# ----- status bar and mirror -----

def has_color(image, color):
    return (image == np.array(color, np.uint8)).all(axis=2).any()


def test_status_bar_shows_found_words_in_their_color_and_missing_ones_in_another():
    image = np.full((720, 1280, 3), 255, np.uint8)
    solution = SolverOutput([WordMatch("CAMERA", "found", [(0, 0)]), WordMatch("ROBOT", "missing")], "t")
    R.draw_status_bar(image, solution, "TRACK", 20)
    assert has_color(image, R.COLORS[0])
    assert not has_color(image, R.COLORS[1])    # a missing word does not get its line color
    assert has_color(image, (90, 90, 255))
    assert (image[:600] == 255).all()           # only the bottom changes


def test_status_bar_wraps_ten_long_words_inside_a_narrow_picture():
    image = np.full((480, 640, 3), 255, np.uint8)
    words = SolverOutput([WordMatch("HOMOGRAPHYXYZ", "found", [(0, 0)]) for _ in range(10)], "t")
    R.draw_status_bar(image, words, "TRACK", 20)
    assert all(has_color(image, color) for color in R.COLORS)
    assert not any(has_color(image[:, -4:], color) for color in R.COLORS)


def test_mirror_flips_the_picture_but_not_the_status_bar(make_input):
    normal, mirrored = R.Renderer(), R.Renderer()
    mirrored.config.mirror = True
    a, b = normal.run(make_input()).output.image, mirrored.run(make_input()).output.image
    assert np.array_equal(a[:640], b[:640, ::-1])
    assert np.array_equal(a[-20:, :60], b[-20:, :60])


# ----- reprojection error -----

def test_reprojection_error_is_the_distance_at_each_corner():
    true = testbench.corners_at(0)
    assert np.allclose(reprojection_error(true, true), 0)
    assert np.allclose(reprojection_error(true + [3, 4], true), 5)


def test_drawn_corners_are_exact_without_smoothing_and_close_with_it():
    assert np.max(renderer_alone("clean", 0.0, 20)) < 0.1
    assert np.max(renderer_alone("clean", 0.5, 20)) < 5
