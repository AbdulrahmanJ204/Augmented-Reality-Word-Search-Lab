from dataclasses import dataclass

import numpy as np

from ar_wordsearch.core import StageResult
from ar_wordsearch.models import Frame, State


@dataclass
class FrameReport:
    """Everything the Lab or the Demo needs from one processed frame."""
    frame: Frame
    state: State                        # the state AFTER this frame was processed
    results: dict[str, StageResult]     # role -> result, only for stages that ran on this frame
    fps: float
    total_ms: float

    @property
    def image(self) -> np.ndarray:
        return self.results["render"].output.image