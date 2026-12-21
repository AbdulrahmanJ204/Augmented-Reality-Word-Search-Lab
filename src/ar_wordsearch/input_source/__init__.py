from pathlib import Path

from .base import Source
from .camera import CameraSource
from .folder import IMAGE_EXTENSIONS, ImageFolderSource
from .video import VideoSource


def open_source(spec: str, max_width: int = 1280) -> Source:
    """Turn the --source argument into a Source: '0' camera, a folder or image, or a video file."""
    head = spec.split(":")[0]
    if head.isdigit() and not Path(spec).exists():      # camera: "0" or "0:Media Foundation:MJPG"
        parts = spec.split(":")
        return CameraSource(int(parts[0]), *parts[1:3])
    path = Path(spec)
    if path.is_dir() or path.suffix.lower() in IMAGE_EXTENSIONS:
        return ImageFolderSource(path, max_width)
    if path.is_file():
        return VideoSource(path, max_width=max_width)
    raise FileNotFoundError(f"Source not found: {spec}")