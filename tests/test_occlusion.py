"""Unit tests for utils/occlusion.py. Run: uv run pytest"""
import cv2
import numpy as np
import pytest

from ar_wordsearch import testbench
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
