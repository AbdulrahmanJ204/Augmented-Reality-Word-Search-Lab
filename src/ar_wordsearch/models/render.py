from dataclasses import dataclass

import numpy as np

from .frame import Frame
from .grid import GridOutput
from .solver import SolverOutput



@dataclass
class RenderInput:
    frame: Frame                # the original frame to draw on
    homography: np.ndarray      # 3x3, frame -> grid; from the Grid stage or the Tracker
    grid: GridOutput | None     # in TRACK: the grid as read; grid.warped is the clean reference
    solution: SolverOutput | None      # None until the puzzle is solved
    state: str                  # FSM state name, for the status bar
    fps: float


@dataclass
class RenderOutput:
    image: np.ndarray           # frame with the overlay and status bar drawn