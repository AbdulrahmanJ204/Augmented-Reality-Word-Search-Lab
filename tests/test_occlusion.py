"""Unit tests for utils/occlusion.py. Run: uv run pytest"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ar_wordsearch import testbench
from ar_wordsearch.ar_rendering import demo
from ar_wordsearch.utils import occlusion
from ar_wordsearch.utils.occlusion import occlusion_mask

CELL = testbench.CELL


@pytest.fixture
def scene():
    """The sample's gray frame, its true homography, and the clean grid read from it."""
    gray = cv2.cvtColor(testbench.SampleSource().read().image, cv2.COLOR_BGR2GRAY)
    grid = testbench.true_grid(0, gray)
    return gray, grid


def covered_cells(gray, grid, **options):
    mask = occlusion_mask(grid.warped, gray, grid.homography, CELL, **options)
    assert mask.shape == grid.warped.shape and mask.dtype == np.uint8
    return {(int(r), int(c)) for r, c in np.argwhere(mask[::CELL, ::CELL] > 0)}


def cover(gray, grid, cells, value=170):
    """Paint whole cells with a flat color, on the camera frame."""
    out = gray.copy()
    for r, c in cells:
        square = np.float32([[c, r], [c + 1, r], [c + 1, r + 1], [c, r + 1]]).reshape(-1, 1, 2) * CELL
        cv2.fillConvexPoly(out, cv2.perspectiveTransform(square, grid.homography_inv).astype(np.int32), value)
    return out


def test_nothing_is_covered_on_a_clean_frame(scene):
    assert covered_cells(*scene) == set()


@pytest.mark.parametrize("value", [30, 170, 250])  # dark sleeve, skin, white
def test_finds_exactly_the_covered_cells(scene, value):
    gray, grid = scene
    cells = {(4, 4), (4, 5), (5, 4), (5, 5), (9, 9)}
    assert covered_cells(cover(gray, grid, cells, value), grid) == cells


def test_darker_light_and_a_shadow_are_not_a_hand(scene):
    gray, grid = scene
    assert covered_cells((gray * 0.5 + 10).astype(np.uint8), grid) == set()
    shadow = np.tile(np.linspace(0.4, 1.0, gray.shape[1]), (gray.shape[0], 1))
    assert covered_cells((gray * shadow).astype(np.uint8), grid) == set()


def test_noise_and_a_small_position_error_are_not_a_hand(scene):
    gray, grid = scene
    noisy = np.clip(gray + np.random.default_rng(0).normal(0, 10, gray.shape), 0, 255).astype(np.uint8)
    assert covered_cells(np.roll(noisy, 3, axis=1), grid) == set()


# ----- pixel methods, on the flattened grid with a simulated hand -----

@pytest.fixture(scope="module")
def hand():
    """flat: with the hand (BGR). clean: the same frame without it. reference: gray, when it was read."""
    i, with_hand, without = 45, demo.Scene("hand"), demo.Scene("clean")
    inp = with_hand.input(i)

    def flatten(image):
        return cv2.warpPerspective(image, inp.homography, with_hand.grid.warped.shape[::-1])

    truth = flatten(demo.add_hand(np.zeros_like(inp.frame.image), i))
    return SimpleNamespace(flat=flatten(inp.frame.image), clean=flatten(without.input(i).frame.image),
                           reference=with_hand.grid.warped, truth=truth)


def score(mask, hand):
    """(part of the hand found, part of the paper wrongly hidden). The hand's soft edge is not counted."""
    assert mask.shape == hand.truth.shape and mask.dtype == np.uint8
    mask = occlusion.clean_mask(mask, 5, 13) > 0
    kernel = np.ones((7, 7), np.uint8)
    inside, outside = cv2.erode(hand.truth, kernel) > 250, cv2.dilate(hand.truth, kernel) < 5
    return mask[inside].mean(), mask[outside].mean()


def test_cleaning_removes_dots_and_fills_holes_and_can_be_turned_off():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:12, 10:12] = 255            # a dot
    mask[40:80, 40:80] = 255
    mask[58:61, 58:61] = 0              # a hole
    cleaned = occlusion.clean_mask(mask, 5, 13)
    assert not cleaned[:30].any() and cleaned[58:61, 58:61].all()
    assert np.array_equal(occlusion.clean_mask(mask, 0, 0), mask)


def test_color_finds_the_hand_but_not_a_shadow_or_a_gray_object(hand):
    found, wrong = score(occlusion.color_mask(hand.flat), hand)
    assert found > 0.95 and wrong < 0.03
    shadow = np.linspace(0.45, 1, hand.clean.shape[1])[None, :, None]
    assert not occlusion.color_mask((hand.clean * shadow).astype(np.uint8)).any()
    gray = hand.clean.copy()
    gray[100:200, 100:200] = 120
    assert not occlusion.color_mask(gray).any()     # its known limit


def test_color_follows_the_color_of_the_light(hand):
    warm = (hand.flat * np.array([0.75, 0.92, 1.0])).astype(np.uint8)
    found, wrong = score(occlusion.color_mask(warm), hand)
    assert found > 0.9 and wrong < 0.05


def test_difference_finds_a_change_of_brightness_above_the_limit(hand):
    changed = hand.reference.copy()
    changed[100:200, 100:200] = 90
    mask = occlusion.difference_mask(hand.reference, changed, 40)
    white = hand.reference > 200
    assert mask[100:200, 100:200][white[100:200, 100:200]].all()
    assert not mask[250:].any()
    assert not occlusion.difference_mask(hand.reference, changed, 200).any()


def test_cells_and_difference_finds_the_hand_also_in_weaker_light(hand):
    for light in (1.0, 0.6):
        now = (cv2.cvtColor(hand.flat, cv2.COLOR_BGR2GRAY) * light).astype(np.uint8)
        found, wrong = score(occlusion.cells_difference_mask(hand.reference, now, CELL), hand)
        assert found > 0.8 and wrong < 0.08
    darker = (hand.reference * 0.6).astype(np.uint8)    # weaker light and no hand
    assert not occlusion.cells_difference_mask(hand.reference, darker, CELL).any()


def test_skin_finds_skin_but_not_a_blue_pen(hand):
    found, wrong = score(occlusion.skin_mask(hand.flat), hand)
    assert found > 0.95 and wrong < 0.03
    pen = hand.clean.copy()
    pen[100:200, 100:200] = (150, 60, 30)
    assert not occlusion.skin_mask(pen)[100:200, 100:200].any()     # its known limit


def test_otsu_finds_the_hand_and_needs_its_minimum_when_there_is_none(hand):
    found, wrong = score(occlusion.otsu_mask(hand.flat), hand)
    assert found > 0.9 and wrong < 0.03
    tinted = hand.clean.copy()
    tinted[:, :240, 0] = np.clip(tinted[:, :240, 0] * 0.96, 0, 255)     # a slightly yellow half, as real paper has
    assert occlusion.otsu_mask(tinted, minimum=0).mean() > 255 * 0.2
    assert not occlusion.otsu_mask(tinted, minimum=10).any()


def test_hysteresis_keeps_a_weak_region_only_next_to_a_strong_one(hand):
    found, wrong = score(occlusion.hysteresis_mask(hand.flat), hand)
    assert found > 0.95 and wrong < 0.03
    flat = np.full((200, 200, 3), 200, np.uint8)
    weak, strong = (182, 200, 205), (125, 160, 215)
    flat[20:60, 20:60], flat[120:160, 20:60], flat[120:160, 60:100] = weak, weak, strong
    distance = occlusion.paper_distance(flat, 0)
    assert 9 < distance[40, 40] <= 18 < distance[140, 80]
    mask = occlusion.hysteresis_mask(flat, 9, 18, 0)
    assert not mask[20:60, 20:60].any()
    assert mask[120:160, 20:100].all()


def test_p_tile_hides_about_the_given_part_of_the_grid():
    flat = np.full((100, 100, 3), 200, np.uint8)
    for column in range(100):
        flat[:, column, 0] = 200 - column       # more and more yellow to the right
    for percent in (10, 30):
        assert occlusion.p_tile_mask(flat, percent, 0).mean() / 255 == pytest.approx(percent / 100, abs=0.04)


def test_adaptive_finds_what_is_darker_than_its_surroundings():
    now = np.tile(np.linspace(120, 220, 300).astype(np.uint8), (300, 1))     # uneven light is not a hand
    assert not occlusion.adaptive_mask(now).any()
    now[140:160, 140:160] -= 60
    mask = occlusion.adaptive_mask(now, 100, 10)      # an even size is accepted too
    assert mask[142:158, 142:158].all() and not mask[:100].any()


def test_k_means_finds_the_hand_and_nothing_on_a_clean_grid(hand):
    found, wrong = score(occlusion.k_means_mask(hand.flat), hand)
    assert found > 0.9 and wrong < 0.03
    assert not occlusion.k_means_mask(hand.clean).any()


def test_mean_shift_finds_the_hand_and_nothing_on_a_clean_grid(hand):
    found, wrong = score(occlusion.mean_shift_mask(hand.flat), hand)
    assert found > 0.95 and wrong < 0.03
    assert not occlusion.mean_shift_mask(hand.clean).any()


def test_mog2_learns_the_paper_and_then_sees_the_hand(hand):
    model = occlusion.BackgroundModel()
    for _ in range(20):
        assert not model.mask(hand.clean).any()
    found, wrong = score(model.mask(hand.flat), hand)
    assert found > 0.9 and wrong < 0.05
    model.reset()
    assert not model.mask(hand.flat).any()      # it starts again from nothing


def test_grabcut_finds_the_hand_and_nothing_on_a_clean_grid(hand):
    now = cv2.cvtColor(hand.flat, cv2.COLOR_BGR2GRAY)
    found, wrong = score(occlusion.grabcut_mask(hand.reference, now, hand.flat, CELL), hand)
    assert found > 0.9 and wrong < 0.05
    clean = cv2.cvtColor(hand.clean, cv2.COLOR_BGR2GRAY)
    assert not occlusion.grabcut_mask(hand.reference, clean, hand.clean, CELL).any()
