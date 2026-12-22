from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import Frame, PreprocessOutput
from ar_wordsearch.utils.filters import DENOISE_METHODS
from ar_wordsearch.utils.illumination import ILLUMINATION_METHODS
from ar_wordsearch.utils.threshold import THRESHOLD_METHODS


@dataclass
class PreprocessConfig:
    denoise: str = param("gaussian", group="Denoise", choices=DENOISE_METHODS)
    denoise_ksize: int = param(5, group="Denoise", minimum=3, maximum=15, step=2)
    illumination: str = param("clahe", group="Illumination", choices=ILLUMINATION_METHODS)
    clahe_clip: float = param(2.0, group="Illumination", minimum=1.0, maximum=8.0, step=0.5)
    background_ksize: int = param(41, group="Illumination", minimum=15, maximum=101, step=2)
    threshold: str = param("adaptive", group="Threshold", choices=THRESHOLD_METHODS)
    block_size: int = param(31, group="Threshold", minimum=3, maximum=101, step=2)
    threshold_c: int = param(10, group="Threshold", minimum=0, maximum=30)
    pyramid_levels: int = param(1, group="Speed", minimum=0, maximum=3, help="0 = no downscaling")
    check_motion: bool = param(True, group="Frame quality", help="Turn off for image folders")
    max_motion: float = param(4.0, group="Frame quality", minimum=0.0, maximum=50.0, step=0.5)
    min_sharpness: float = param(50.0, group="Frame quality", minimum=0.0, maximum=1000.0, step=10.0)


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

    def reset(self) -> None:
        pass   # TODO: forget the previous frame

    def process(self, inp: Frame, ctx: StageContext) -> StageResult[PreprocessOutput]:
        # STUB: replace this body.
        gray = cv2.cvtColor(inp.image, cv2.COLOR_BGR2GRAY)
        blank = np.zeros_like(gray)
        out = PreprocessOutput(gray=gray, binary=blank, small_gray=gray, small_binary=blank,
                               scale=1.0, motion_score=0.0, sharpness=100.0, is_stable=True)
        return StageResult(out, {"gray": gray} if ctx.debug else {})