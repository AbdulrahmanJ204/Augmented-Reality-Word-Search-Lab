from dataclasses import dataclass

import numpy as np


@dataclass
class RenderOutput:
    image: np.ndarray                      # frame with the AR overlay and status bar drawn