from dataclasses import dataclass, field
from typing import Generic, TypeVar

import numpy as np

O = TypeVar("O")


@dataclass
class StageResult(Generic[O]):
    """What every stage returns: its typed output plus things the Lab can display.

    debug_images and metrics should be filled only when ctx.debug is True.
    timing_ms is filled by Stage.run(), not by the stage author.
    """

    output: O
    debug_images: dict[str, np.ndarray] = field(default_factory=dict)  # name -> image
    metrics: dict[str, float] = field(default_factory=dict)  # name -> number
    timing_ms: float = 0.0
