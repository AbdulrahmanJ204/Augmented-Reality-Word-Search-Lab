import cv2
import numpy as np
import pytest

from ar_wordsearch.core import StageContext
from ar_wordsearch.models import Frame
from ar_wordsearch.preprocessing.preprocessor import PreprocessConfig, Preprocessor
from ar_wordsearch.utils.filters import motion_blur
from ar_wordsearch.utils.quality import psnr


def test_motion_blur_preserves_constant_images_and_changes_edges():
    constant = np.full((32, 32), 127, np.uint8)
    assert np.array_equal(motion_blur(constant, 15, 35), constant)

    edge = np.zeros((32, 32), np.uint8)
    edge[:, 16:] = 255
    blurred = motion_blur(edge, 15, 0)
    assert not np.array_equal(blurred, edge)
    assert 0 < int(blurred[16, 16]) < 255
    assert not np.array_equal(motion_blur(edge, 3, 45), edge)


def test_psnr_reports_identical_images_and_rejects_mismatched_shapes():
    image = np.zeros((8, 8), np.uint8)
    assert psnr(image, image) == float("inf")
    with pytest.raises(ValueError, match="matching shapes"):
        psnr(image, np.zeros((4, 4), np.uint8))


def test_preprocessor_reports_filter_metrics_and_artificial_blur_view():
    image = np.full((128, 128, 3), 255, np.uint8)
    cv2.rectangle(image, (20, 20), (106, 106), (0, 0, 0), 3)
    stage = Preprocessor(
        PreprocessConfig(
            denoise="none",
            artificial_motion_blur=True,
            motion_blur_length=15,
            motion_blur_angle_degrees=0,
            illumination_method="none",
            threshold="otsu",
            pyramid_levels=0,
            check_motion=False,
            min_sharpness=0.0,
        )
    )

    result = stage.run(Frame(image, 0, 0.0), StageContext(debug=True))

    assert result.metrics["filter_time_ms"] >= 0.0
    assert result.metrics["filter_psnr_db"] < float("inf")
    assert result.metrics["artificial_motion_blur"] == 1.0
    assert "motion_blurred" in result.debug_images
    assert not np.array_equal(
        result.debug_images["gray"], result.debug_images["motion_blurred"]
    )
