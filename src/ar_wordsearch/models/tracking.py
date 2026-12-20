from dataclasses import dataclass

import numpy as np


@dataclass
class TrackingOutput:
    ok: bool
    tracker_type: str  # e.g. "lk_flow", "orb"
    homography: np.ndarray | None = None  # 3x3, frame -> grid, updated for this frame
    corners: np.ndarray | None = (
        None  # (4, 2) float32, frame coords, same order as GridOutput
    )
    quality: float = 0.0  # 0..1; the FSM uses this to leave TRACK
    reprojection_error: float = 0.0  # pixels
