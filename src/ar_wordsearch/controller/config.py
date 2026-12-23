from dataclasses import dataclass

from ar_wordsearch.core import param


@dataclass
class ControllerConfig:
    """FSM thresholds. Not a Stage, but the Lab builds widgets from it the same way."""
    skip_read: bool = param(False, group="States", help="SEARCH goes straight to TRACK (no LOCK or READ). For testing the tracker alone")
    lock_frames: int = param(5, group="Lock", minimum=1, maximum=30, help="Frames with a steady grid before reading")
    lock_tolerance_px: float = param(3.0, group="Lock", minimum=0.5, maximum=20.0, step=0.5,
                                     help="Max corner movement between frames to count as steady")
    vote_frames: int = param(5, group="Read", minimum=1, maximum=30, help="Stable frames whose readings are combined")
    max_bad_frames: int = param(5, group="Track", minimum=1, maximum=30, help="Consecutive bad frames before LOST")
    min_track_quality: float = param(0.5, group="Track", minimum=0.0, maximum=1.0, step=0.05)
    max_reprojection_error: float = param(5.0, group="Track", minimum=0.5, maximum=30.0, step=0.5)
    try_rotations: bool = param(False, group="Read", help="Try the 4 grid rotations, keep the one that finds most words")