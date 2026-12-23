"""Shows the renderer alone on simulated scenes the Lab sample does not have: shaking, a hand, a missing word.

Run:  uv run python -m ar_wordsearch.ar_rendering.demo --scene hand
Keys: n next scene, space pause, d debug images on/off, m mirror, q quit.
Add --save out.png (one frame) or --save out.mp4 (6 seconds) to write a file instead of opening a window.
Any setting can be changed from the command line: --set pose_smoothing=0 alpha=0.8
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch import testbench
from ar_wordsearch.ar_rendering.renderer import Renderer
from ar_wordsearch.core import StageContext
from ar_wordsearch.models import Frame, RenderInput, SolverOutput, WordMatch

SCENES = {"clean": "the paper moves", "shake": "the paper is still, the estimated position shakes",
          "hand": "a hand moves over the paper", "all": "moving, shaking and a hand"}
FPS = 15
SHAKE_PX = 2.0  # standard deviation of the simulated error of each corner


def solution() -> SolverOutput:
    """The sample's true words, one of them uncertain, plus one that is not in the grid."""
    matches = testbench.true_solution().matches
    matches[-1].status = "uncertain"
    return SolverOutput(matches + [WordMatch("ROBOT", "missing")], "demo")


def add_hand(image: np.ndarray, i: int) -> np.ndarray:
    """Draw a hand that comes in from the right and goes back. Returns its mask (255 = hand)."""
    reach = 330 * (0.5 - 0.5 * np.cos(i / 20))  # 0 = outside the grid
    x, y = int(1010 - reach), 430
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.line(mask, (x + 60, y + 20), (1400, y + 160), 255, 120, cv2.LINE_AA)  # arm
    cv2.ellipse(mask, (x + 40, y), (85, 70), 10, 0, 360, 255, -1, cv2.LINE_AA)  # palm
    for dx, dy in ((-110, -75), (-135, -30), (-130, 15), (-100, 55)):  # fingers
        cv2.line(mask, (x, y + dy // 3), (x + dx, y + dy), 255, 28, cv2.LINE_AA)
    skin = np.full_like(image, (125, 160, 215))
    weight = mask[..., None] / 255.0
    image[:] = (image * (1 - weight) + skin * weight).astype(np.uint8)
    return mask


class Scene:
    """Makes the RenderInput of frame i, as the pipeline would give it in the TRACK state."""

    def __init__(self, name: str):
        self.name = name
        self.source = testbench.SampleSource()
        noise = np.random.default_rng(0).normal(0, 4, (720, 1280)).astype(np.int16)  # camera noise
        self.noise = np.dstack([noise] * 3)
        first = self._photo(0)
        # like the pipeline: the grid as it was read, before any hand came in
        self.grid = testbench.true_grid(0, cv2.cvtColor(first, cv2.COLOR_BGR2GRAY))
        self.solution = solution()

    def _photo(self, i: int) -> np.ndarray:
        self.source.seek(i)
        image = self.source.read().image
        noise = np.roll(self.noise, 37 * i, axis=0)  # made once and shifted: much faster than new noise
        return cv2.add(image, noise, dtype=cv2.CV_8U)

    def input(self, i: int, fps: float = FPS) -> RenderInput:
        position = 0 if self.name == "shake" else i % testbench.SampleSource.LENGTH
        image = self._photo(position)
        if self.name in ("hand", "all"):
            add_hand(image, i)
        corners = testbench.corners_at(position)
        if self.name in ("shake", "all"):
            corners = corners + np.random.default_rng(1000 + i).normal(0, SHAKE_PX, (4, 2)).astype(np.float32)
        size = self.grid.cols * self.grid.cell_size
        square = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
        homography = cv2.getPerspectiveTransform(corners, square)
        return RenderInput(Frame(image, i, i / FPS), homography, self.grid, self.solution, "TRACK", fps)


def compose(result) -> np.ndarray:
    """The AR picture, with the debug images (if any) in a column on its right."""
    image = result.output.image
    if not result.debug_images:
        return image
    height, side = image.shape[0], 330
    column = np.full((height, side, 3), 40, np.uint8)
    y = 0
    for name, debug in result.debug_images.items():
        if debug.ndim == 2:
            debug = cv2.cvtColor(debug, cv2.COLOR_GRAY2BGR)
        small = cv2.resize(debug, (side - 20, (side - 20) * debug.shape[0] // debug.shape[1]))
        if y + 30 + small.shape[0] > height:
            break
        cv2.putText(column, name, (10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        column[y + 30:y + 30 + small.shape[0], 10:10 + small.shape[1]] = small
        y += 40 + small.shape[0]
    return np.hstack([image, column])


def make_renderer(settings: list[str]) -> Renderer:
    renderer = Renderer()
    for item in settings:
        name, _, text = item.partition("=")
        if not hasattr(renderer.config, name):
            raise SystemExit(f"Unknown setting {name}. Settings: {', '.join(vars(renderer.config))}")
        kind = type(getattr(renderer.config, name))
        setattr(renderer.config, name, text.lower() in ("1", "true") if kind is bool else kind(text))
    return renderer


def save(path: Path, scene: Scene, renderer: Renderer, debug: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    video = path.suffix == ".mp4"
    writer = None
    for i in range(6 * FPS if video else 46):  # a picture shows frame 45: the hand is well inside
        picture = compose(renderer.run(scene.input(i), StageContext(debug=debug)))
        if video:
            if writer is None:
                size = (picture.shape[1], picture.shape[0])
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
            writer.write(picture)
    if video:
        writer.release()
    else:
        cv2.imencode(path.suffix, picture)[1].tofile(str(path))
    print(f"Saved {path}")


def show(scene: Scene, renderer: Renderer, debug: bool) -> None:
    window = "Renderer demo"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 580)
    i, paused, duration = 0, False, 0.0
    while True:
        started = time.perf_counter()
        fps = 1 / duration if duration else 0.0
        result = renderer.run(scene.input(i, fps), StageContext(debug=debug))
        cv2.imshow(window, compose(result))
        cv2.setWindowTitle(window, f"Renderer demo: {scene.name} ({SCENES[scene.name]})   n = next scene")
        wait = max(1, int(1000 / FPS - (time.perf_counter() - started) * 1000))
        key = cv2.waitKey(wait) & 0xFF
        duration = time.perf_counter() - started
        if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            debug = not debug
        elif key == ord("m"):
            renderer.config.mirror = not renderer.config.mirror
        elif key == ord("n"):
            names = list(SCENES)
            scene = Scene(names[(names.index(scene.name) + 1) % len(names)])
            renderer.reset()
            i = 0
            continue
        if not paused:
            i += 1
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=list(SCENES), default="clean")
    parser.add_argument("--save", type=Path, help="write a .png or .mp4 instead of opening a window")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="change renderer settings")
    parser.add_argument("--no-debug", action="store_true", help="hide the debug images")
    args = parser.parse_args()
    scene, renderer = Scene(args.scene), make_renderer(args.set)
    if args.save:
        save(args.save, scene, renderer, not args.no_debug)
    else:
        show(scene, renderer, not args.no_debug)


if __name__ == "__main__":
    main()
