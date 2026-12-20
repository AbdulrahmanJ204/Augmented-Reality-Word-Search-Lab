from dataclasses import dataclass
from typing import Literal


@dataclass
class SourceInfo:
    kind: Literal["camera", "video", "folder"]
    name: str  # camera index, file name, or folder name
    width: int
    height: int
    fps: float | None  # None for folders
    length: int | None  # number of frames/images; None for a live camera
