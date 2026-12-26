from dataclasses import asdict, dataclass
import time

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import Frame, PreprocessOutput
from ar_wordsearch.utils.filters import DENOISE_METHODS, denoise, motion_blur
from ar_wordsearch.utils.illumination import ILLUMINATION_METHODS, correct_illumination
from ar_wordsearch.utils.threshold import THRESHOLD_METHODS, binarize
from ar_wordsearch.utils.pyramid import downscale, downscale_binary
from ar_wordsearch.utils.quality import motion_score, psnr, sharpness


@dataclass
class PreprocessConfig:
    denoise: str = param("gaussian", group="Denoise", choices=DENOISE_METHODS)
    denoise_ksize: int = param(5, group="Denoise", minimum=3, maximum=15, step=2)
    artificial_motion_blur: bool = param(
        False, group="Filter experiment", help="Blur the input before denoising"
    )
    motion_blur_length: int = param(
        15,
        group="Filter experiment",
        minimum=3,
        maximum=51,
        step=2,
        help="Length of the simulated motion trail in pixels",
    )
    motion_blur_angle_degrees: int = param(
        0,
        group="Filter experiment",
        minimum=0,
        maximum=180,
        step=5,
        help="Direction of the simulated motion trail",
    )

    illumination_method: str = param(
        "clahe", group="Illumination", choices=ILLUMINATION_METHODS
    )
    # Contrast Limited Adaptive Histogram Equlaization
    clahe_clip: float = param(
        2.0, group="Illumination", minimum=1.0, maximum=8.0, step=0.5
    )
    clahe_tile_grid_size: int = param(
        8, group="Illumination", minimum=2, maximum=32, step=2
    )
    # Background method
    background_ksize: int = param(
        41, group="Illumination", minimum=15, maximum=101, step=2
    )

    threshold: str = param("adaptive", group="Threshold", choices=THRESHOLD_METHODS)
    threshold_block_size: int = param(
        31, group="Threshold", minimum=3, maximum=101, step=2
    )
    threshold_c: int = param(10, group="Threshold", minimum=0, maximum=30)

    pyramid_levels: int = param(
        1, group="Speed", minimum=0, maximum=3, help="0 = no downscaling"
    )
    binary_downscale_thresh: int = param(
        40,
        group="Speed",
        minimum=5,
        maximum=200,
        step=5,
        help="Low threshold keeps thin grid lines when downscaling binary image",
    )

    check_motion: bool = param(
        True, group="Frame quality", help="Turn off for image folders"
    )
    max_motion: float = param(
        8.0, group="Frame quality", minimum=0.0, maximum=50.0, step=0.5
    )
    min_sharpness: float = param(
        5.0, group="Frame quality", minimum=0.0, maximum=50.0, step=1.0
    )


@register
class Preprocessor(Stage[Frame, PreprocessOutput]):
    """Turns a raw frame into a clean one and says whether the frame is usable.

    Does NOT rotate, warp, or find any geometry.
    Steps: gray -> denoise -> measure sharpness -> correct illumination -> binarize
           -> downscale (small_*) -> measure motion against the previous frame -> is_stable.
    Memory: remember the previous small gray image for the motion check; clear it in reset().
    Helpers (signatures only): utils/filters, illumination, threshold, pyramid, quality.
    """

    role = "preprocess"
    name = "default"
    Config = PreprocessConfig
    config: PreprocessConfig
    _prev_small_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_small_gray = None

    def process(self, inp: Frame, ctx: StageContext) -> StageResult[PreprocessOutput]:
        cfg = self.config

        reference_gray = cv2.cvtColor(inp.image, cv2.COLOR_BGR2GRAY)
        gray = (
            motion_blur(
                reference_gray,
                cfg.motion_blur_length,
                cfg.motion_blur_angle_degrees,
            )
            if cfg.artificial_motion_blur
            else reference_gray
        )
        filter_started = time.perf_counter()
        denoised = denoise(gray, cfg.denoise, cfg.denoise_ksize, **asdict(cfg))
        filter_time_ms = (time.perf_counter() - filter_started) * 1000.0
        filter_psnr_db = psnr(reference_gray, denoised)
        illuminated = correct_illumination(denoised, **asdict(cfg))
        binary = binarize(
            illuminated,
            cfg.threshold,
            cfg.threshold_block_size,
            cfg.threshold_c,
        )

        small_gray, scale = downscale(illuminated, cfg.pyramid_levels)
        small_binary = downscale_binary(
            binary,
            cfg.pyramid_levels,
            thresh=cfg.binary_downscale_thresh,
        )

        sharp_val = sharpness(denoised)
        motion_val = (
            motion_score(self._prev_small_gray, small_gray) if cfg.check_motion else 0.0
        )
        self._prev_small_gray = small_gray

        is_stable = (sharp_val >= cfg.min_sharpness) and (
            not cfg.check_motion or motion_val <= cfg.max_motion
        )

        out = PreprocessOutput(
            gray=illuminated,
            binary=binary,
            small_gray=small_gray,
            small_binary=small_binary,
            scale=scale,
            motion_score=motion_val,
            sharpness=sharp_val,
            is_stable=is_stable,
        )

        images, metrics = {}, {}
        if ctx.debug:
            images = {
                "gray": reference_gray,
                "denoised": denoised,
                "illuminated": illuminated,
                "binary": binary,
                "small_gray": small_gray,
                "small_binary": small_binary,
            }
            if cfg.artificial_motion_blur:
                images["motion_blurred"] = gray
            metrics = {
                "sharpness": sharp_val,
                "motion_score": motion_val,
                "is_stable": float(is_stable),
                "scale": scale,
                "filter_psnr_db": filter_psnr_db,
                "filter_time_ms": filter_time_ms,
                "artificial_motion_blur": float(cfg.artificial_motion_blur),
            }

        return StageResult(out, images, metrics)
