from dataclasses import dataclass

import numpy as np


@dataclass
class PreprocessOutput:
    """A cleaned frame. No rotation, no warping, no geometry of any kind.

    small_* are downscaled copies for grid detection and tracking.
    Coordinates found in them are multiplied by `scale` to get frame coordinates.
    """

    gray: np.ndarray  # denoised + illumination-corrected, full size
    binary: np.ndarray  # full size, ink = 255
    small_gray: np.ndarray
    small_binary: np.ndarray
    scale: float  # e.g. 2.0 when one pyramid level was used
    motion_score: float  # 0 = same as previous frame; 0 when motion check is off
    sharpness: float  # variance of the Laplacian; low = blurry
    is_stable: bool  # sharp enough and (if checked) not moving
