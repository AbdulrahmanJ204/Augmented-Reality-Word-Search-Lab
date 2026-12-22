from dataclasses import asdict, dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import Frame, PreprocessOutput
from ar_wordsearch.utils.filters import DENOISE_METHODS, denoise
from ar_wordsearch.utils.illumination import ILLUMINATION_METHODS, correct_illumination
from ar_wordsearch.utils.pyramid import downscale, downscale_binary
from ar_wordsearch.utils.threshold import THRESHOLD_METHODS, binarize


@dataclass
class PreprocessConfig:
    denoise: str = param("gaussian", group="Denoise", choices=DENOISE_METHODS)
    denoise_ksize: int = param(5, group="Denoise", minimum=3, maximum=15, step=2)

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
        4.0, group="Frame quality", minimum=0.0, maximum=50.0, step=0.5
    )
    min_sharpness: float = param(
        50.0, group="Frame quality", minimum=0.0, maximum=1000.0, step=10.0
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
    is_stub = True
    config: PreprocessConfig

    def reset(self) -> None:
        pass  # TODO: forget the previous frame

    def process(self, inp: Frame, ctx: StageContext) -> StageResult[PreprocessOutput]:
        cfg = self.config

        # 1. Grayscale & Denoise
        gray = cv2.cvtColor(inp.image, cv2.COLOR_BGR2GRAY)
        denoised = denoise(gray, cfg.denoise, cfg.denoise_ksize, **asdict(cfg))

        # 2. Correct Illumination (none / clahe / background)
        illuminated = correct_illumination(denoised, **asdict(cfg))

        # 3. Binarize
        binary = binarize(
            illuminated,
            cfg.threshold,
            cfg.threshold_block_size,
            cfg.threshold_c,
        )

        # 4. Downscale (Pyramid)
        small_gray, scale = downscale(illuminated, cfg.pyramid_levels)
        small_binary = downscale_binary(
            binary,
            cfg.pyramid_levels,
            thresh=cfg.binary_downscale_thresh,
        )
        # Placeholder metrics until pyramid and quality helpers are wired up
        sharpness = 100.0
        motion_score = 0.0
        scale = 1.0
        is_stable = True

        out = PreprocessOutput(
            gray=illuminated,
            binary=binary,
            small_gray=small_gray,
            small_binary=small_binary,
            scale=scale,
            motion_score=motion_score,
            sharpness=sharpness,
            is_stable=is_stable,
        )

        images, metrics = {}, {}
        if ctx.debug:
            images = {
                "gray": gray,
                "denoised": denoised,
                "illuminated": illuminated,
                "binary": binary,
                "small_gray": small_gray,
                "small_binary": small_binary,
            }
            metrics = {
                "sharpness": sharpness,
                "motion_score": motion_score,
                "is_stable": float(is_stable),
                "scale": scale,
            }

        return StageResult(out, images, metrics)
