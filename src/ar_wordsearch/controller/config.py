from dataclasses import dataclass

from ar_wordsearch.core import param


@dataclass
class ControllerConfig:
    """FSM thresholds. Not a Stage, but the Lab builds widgets from it the same way."""
    lock_frames: int = param(5, group="Lock", minimum=1, maximum=30, help="Frames with a steady grid before reading")
    lock_tolerance_px: float = param(3.0, group="Lock", minimum=0.5, maximum=20.0, step=0.5,
                                     help="Max corner movement between frames to count as steady")
    vote_frames: int = param(5, group="Read", minimum=1, maximum=30, help="Stable frames whose readings are combined")
    max_bad_frames: int = param(5, group="Track", minimum=1, maximum=30, help="Consecutive bad frames before LOST")
    min_track_quality: float = param(0.5, group="Track", minimum=0.0, maximum=1.0, step=0.05)
    max_reprojection_error: float = param(5.0, group="Track", minimum=0.5, maximum=30.0, step=0.5)
    recheck_interval_frames: int = param(
        30, group="Track", minimum=1, maximum=300, help="Good tracking frames between paper-content checks"
    )
    recheck_cells: int = param(
        8, group="Track", minimum=1, maximum=64, help="Cells sampled to detect a changed puzzle sheet"
    )
    recheck_mismatch_ratio: float = param(
        0.5, group="Track", minimum=0.1, maximum=1.0, step=0.05,
        help="Fraction of sampled cells that must disagree before reading again",
    )
    try_rotations: bool = param(False, group="Read", help="Try the 4 grid rotations, keep the one that finds most words")