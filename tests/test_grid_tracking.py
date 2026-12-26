"""Unit tests for grid geometry, row/column estimation, and tracking."""

import cv2
import numpy as np
import pytest

from ar_wordsearch import testbench
from ar_wordsearch.core import StageContext
from ar_wordsearch.grid_processing.detection import (
    estimate_grid_size,
    grid_confidence,
)
from ar_wordsearch.grid_processing.grid_processor import GridProcessor
from ar_wordsearch.models import PreprocessOutput
from ar_wordsearch.tracking.lk import LKConfig, LKTracker
from ar_wordsearch.tracking.trackers import (
    _TrackingFailure,
    _check_geometry,
    _seed,
)
from ar_wordsearch.utils.perspective import order_corners


def text_grid(rows, cols, cell_size=48):
    image = np.full((rows * cell_size, cols * cell_size), 255, np.uint8)
    for row in range(rows):
        for col in range(cols):
            letter = chr(65 + (row * cols + col) % 26)
            (width, height), _ = cv2.getTextSize(
                letter, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
            )
            origin = (
                col * cell_size + (cell_size - width) // 2,
                row * cell_size + (cell_size + height) // 2,
            )
            cv2.putText(
                image, letter, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2,
                cv2.LINE_AA,
            )
    return image


def test_corners_are_ordered_consistently_for_any_rotation():
    tl, tr, br, bl = np.float32([[10, 20], [90, 10], [100, 80], [20, 90]])
    ordered = order_corners(np.array([br, tl, bl, tr]))
    assert np.array_equal(ordered, np.array([tl, tr, br, bl]))


def test_grid_size_is_inferred_for_the_known_ten_by_ten_warp():
    grid = testbench.true_grid(0)
    rows, cols = estimate_grid_size(grid.warped, min_cells=8, max_cells=16)
    assert (rows, cols) == (10, 10)
    assert grid_confidence(grid.warped, rows, cols) >= 0.0


@pytest.mark.parametrize("rows,cols", [(12, 10), (8, 16), (16, 8)])
def test_projection_profiles_recover_rectangular_grid_dimensions(rows, cols):
    assert estimate_grid_size(text_grid(rows, cols)) == (rows, cols)


def test_projection_profile_rejects_an_empty_uniform_image():
    empty = np.full((320, 320), 255, np.uint8)
    rows, cols = estimate_grid_size(empty, min_cells=8, max_cells=16)
    assert rows == cols == 8


def test_grid_confidence_scores_center_ink_against_cell_margins():
    cell_size = 48
    warped = np.full((2 * cell_size, 2 * cell_size), 255, np.uint8)
    for row in range(2):
        for col in range(2):
            x = col * cell_size + cell_size // 2
            y0 = row * cell_size + cell_size // 4
            y1 = row * cell_size + 3 * cell_size // 4
            warped[y0:y1, x - 2:x + 2] = 0

    assert grid_confidence(warped, 2, 2) == 1.0
    warped[5:43, 5:12] = 0
    assert grid_confidence(warped, 2, 2) < 1.0


def test_grid_processor_rejects_an_empty_surface():
    blank = np.full((320, 320), 255, np.uint8)
    preprocessed = PreprocessOutput(
        gray=blank,
        binary=np.zeros_like(blank),
        small_gray=blank,
        small_binary=np.zeros_like(blank),
        scale=1.0,
        motion_score=0.0,
        sharpness=0.0,
        is_stable=True,
    )

    result = GridProcessor().run(preprocessed, StageContext()).output

    assert not result.found


def test_neighbor_map_returns_all_present_eight_neighbors():
    grid = testbench.true_grid(0)
    assert grid.neighbors((0, 0)) == [(0, 1), (1, 0), (1, 1)]
    assert len(grid.neighbors((5, 5))) == 8
    assert len(grid.neighbors((9, 9))) == 3


def test_cell_center_maps_grid_to_the_full_frame_with_homography_inverse():
    grid = testbench.true_grid(0)
    x, y = grid.cell_center_grid((5, 5))
    fx, fy = grid.cell_center_frame((5, 5))
    projected = cv2.perspectiveTransform(np.float32([[[x, y]]]), grid.homography_inv)
    assert np.allclose(projected[0, 0], (fx, fy), atol=1e-4)


def test_tracker_seed_accepts_the_grid_pose_and_rejects_bad_arrays():
    grid = testbench.true_grid(0)
    homography, reference = _seed(grid)
    assert homography.shape == (3, 3)
    assert reference.shape == (4, 2)

    bad = testbench.true_grid(0)
    bad.corners = np.zeros((4, 2), np.float32)
    with pytest.raises(_TrackingFailure):
        _seed(bad)


def test_tracker_geometry_rejects_degenerate_or_partly_visible_grid():
    cfg = LKConfig()
    center = np.float32([[400, 100], [600, 100], [600, 300], [400, 300]])
    assert _check_geometry(center, (720, 1280), None, cfg) > 2500

    flipped = np.float32([[400, 100], [400, 300], [600, 300], [600, 100]])
    with pytest.raises(_TrackingFailure):
        _check_geometry(flipped, (720, 1280), None, cfg)


def test_tracker_ransac_rejects_outlier_correspondences():
    tracker = LKTracker(LKConfig(min_points=30, ransac_threshold=2.0))
    grid_points = np.float32(
        [(x, y) for y in np.linspace(0, 200, 5) for x in np.linspace(0, 400, 10)]
    )
    grid_to_frame = np.float64(
        [[1.1, 0.12, 100], [-0.05, 0.95, 80], [0.0001, -0.00008, 1]]
    )
    frame_points = cv2.perspectiveTransform(
        grid_points.reshape(-1, 1, 2), grid_to_frame
    ).reshape(-1, 2)
    observed_grid = grid_points.copy()
    observed_grid[-10:] += [90, -70]

    homography, inliers = tracker._fit(frame_points, observed_grid)
    recovered = cv2.perspectiveTransform(
        frame_points[:40].reshape(-1, 1, 2), homography
    ).reshape(-1, 2)

    assert inliers.sum() == 40
    assert np.allclose(recovered, grid_points[:40], atol=1e-3)
