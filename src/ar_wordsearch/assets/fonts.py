import io
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ASSETS_DIR = Path(__file__).parent
FONT_CACHE = ASSETS_DIR / "fonts_cache"  # downloaded on first run, gitignored
TEMPLATE_DIR = ASSETS_DIR / "templates"  # generated once, committed

FONT_ARCHIVE_URL = "https://github.com" "liberation-fonts-ttf-2.1.5.tar.gz"

# Fonts the Reader learns from. Each must exist as <name>.ttf inside the archive above.
TEMPLATE_FONTS = [
    "LiberationSans-Regular",
    "LiberationSerif-Regular",
    "LiberationMono-Regular",
    "LiberationSans-Bold",
]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Fallback system fonts (metric-compatible equivalents on Windows & Linux)
SYSTEM_FONT_FALLBACKS = {
    "LiberationSans-Regular.ttf": [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ],
    "LiberationSerif-Regular.ttf": [
        Path("C:/Windows/Fonts/times.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    ],
    "LiberationMono-Regular.ttf": [
        Path("C:/Windows/Fonts/cour.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    ],
    "LiberationSans-Bold.ttf": [
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ],
}


def _copy_system_fallbacks(wanted: set[str]) -> None:
    """Copy local metric-compatible system fonts into FONT_CACHE."""
    for target_name in wanted:
        dest = FONT_CACHE / target_name
        if dest.exists():
            continue
        for candidate in SYSTEM_FONT_FALLBACKS.get(target_name, []):
            if candidate.exists():
                shutil.copy(candidate, dest)
                break


def ensure_fonts() -> None:
    """Download the font archive on first use, falling back to system fonts if offline/blocked."""
    wanted = {f"{name}.ttf" for name in TEMPLATE_FONTS}
    if all((FONT_CACHE / name).exists() for name in wanted):
        return

    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    print("Downloading fonts (one time)...")

    try:
        request = urllib.request.Request(
            FONT_ARCHIVE_URL, headers={"User-Agent": "ar-wordsearch"}
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            data = response.read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar.getmembers():
                base = Path(member.name).name  # ignore the folder the file sits in
                if member.isfile() and (base in wanted or base == "LICENSE"):
                    (FONT_CACHE / base).write_bytes(tar.extractfile(member).read())
    except (urllib.error.URLError, TimeoutError, OSError, tarfile.TarError) as exc:
        print(f"Font download failed ({exc}). Falling back to local system fonts...")
        _copy_system_fallbacks(wanted)

    missing = sorted(name for name in wanted if not (FONT_CACHE / name).exists())
    if missing:
        raise RuntimeError(
            f"Fonts not found online or in system directories: {missing}"
        )


def read_font_bytes(font_name: str) -> bytes:
    return (FONT_CACHE / f"{font_name}.ttf").read_bytes()


def load_templates() -> dict[str, dict[str, np.ndarray]]:
    """font name -> letter -> raw template image (uint8, letter = 255 on black, NOT normalized).

    The Reader must pass each one through utils.glyph.normalize_glyph, the same function it
    uses on cell images.
    """
    templates: dict[str, dict[str, np.ndarray]] = {}
    for font in TEMPLATE_FONTS:
        templates[font] = {}
        for letter in LETTERS:
            path = TEMPLATE_DIR / font / f"{letter}.png"
            # imdecode + fromfile works on Windows paths with non-ASCII characters
            data = np.fromfile(str(path), dtype=np.uint8)
            templates[font][letter] = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return templates
