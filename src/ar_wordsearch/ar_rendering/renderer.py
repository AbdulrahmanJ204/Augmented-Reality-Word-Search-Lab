from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import GridOutput, RenderInput, RenderOutput, SolverOutput

# BGR, one color per word (the puzzle has at most 10 words)
COLORS = [(60, 76, 231), (219, 134, 46), (96, 174, 39), (18, 156, 243), (173, 68, 142),
          (133, 160, 22), (153, 67, 232), (45, 110, 143), (160, 80, 40), (30, 120, 120)]


@dataclass
class RenderConfig:
    mirror: bool = param(False, group="Drawing", help="For webcams that mirror the image")
    line_thickness: int = param(16, group="Drawing", minimum=2, maximum=40)
    alpha: float = param(0.5, group="Drawing", minimum=0.1, maximum=1.0, step=0.05)
    pose_smoothing: float = param(0.5, group="Drawing", minimum=0.0, maximum=0.95, step=0.05, help="0 = no smoothing")
    max_jump: float = param(40.0, group="Drawing", minimum=5.0, maximum=200.0, step=5.0,
                            help="A corner that moves more than this (px) is not smoothed")


def draw_overlay(grid: GridOutput, solution: SolverOutput, thickness: int):
    """Draw the word lines on a flat canvas the size of the warped grid.

    Returns (colors, coverage). colors: BGR lines on black. coverage: 0..255, how much
    of each pixel a line fills (in between on the smooth edges).
    """
    size = (grid.rows * grid.cell_size, grid.cols * grid.cell_size)
    colors = np.zeros((*size, 3), np.uint8)
    coverage = np.zeros(size, np.uint8)
    for i, match in enumerate(solution.matches):
        if match.status == "missing":
            continue
        start = tuple(int(v) for v in grid.cell_center_grid(match.cells[0]))
        end = tuple(int(v) for v in grid.cell_center_grid(match.cells[-1]))
        cv2.line(colors, start, end, COLORS[i % len(COLORS)], thickness, cv2.LINE_AA)
        cv2.line(coverage, start, end, 255, thickness, cv2.LINE_AA)
    return colors, coverage


class PoseSmoother:
    """Exponential moving average of the 4 grid corners in the frame."""

    def __init__(self):
        self.corners = None
        self.gap = 0.0  # pixels between the used corners and the newest estimate

    def reset(self) -> None:
        self.corners = None
        self.gap = 0.0

    def smooth(self, homography, width, height, amount, max_jump):
        square = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        new = cv2.perspectiveTransform(square.reshape(-1, 1, 2), np.linalg.inv(homography))
        new = new.reshape(4, 2)
        if self.corners is None or np.linalg.norm(new - self.corners, axis=1).max() > max_jump:
            self.corners = new  # first frame or a big jump: do not average
        else:
            self.corners = amount * self.corners + (1 - amount) * new
        self.gap = float(np.linalg.norm(new - self.corners, axis=1).max())
        return cv2.getPerspectiveTransform(self.corners.astype(np.float32), square)


def project(image: np.ndarray, homography: np.ndarray, frame_shape) -> np.ndarray:
    """Move a flat grid image onto the frame. homography is frame -> grid, so invert it."""
    height, width = frame_shape[:2]
    return cv2.warpPerspective(image, np.linalg.inv(homography), (width, height))


def blend(image: np.ndarray, colors: np.ndarray, coverage: np.ndarray, alpha: float) -> None:
    """Mix the lines into the picture, in place. Only pixels under a line change."""
    mask = coverage > 0
    weight = alpha * coverage[mask][:, None] / 255.0
    # `colors` was drawn on black, so its edge pixels are already scaled by the coverage
    mixed = image[mask] * (1 - weight) + colors[mask] * alpha
    image[mask] = np.clip(mixed, 0, 255).astype(np.uint8)


@register
class Renderer(Stage[RenderInput, RenderOutput]):
    """Draws the result on the camera frame itself.

    Overlay canvas the size of the warped grid, one semi-transparent colored thick line per found
    word through its cell centers with round ends (redrawn only when the solution changes);
    projected onto the frame with the inverse homography, with the pose smoothed over time.
    Status bar: found words in their colors, missing words in another color, state, FPS.
    Must not draw over cells covered by a hand or pen.
    """
    role = "render"
    name = "default"
    Config = RenderConfig

    def __init__(self, config=None):
        super().__init__(config)
        self.reset()

    def reset(self) -> None:
        self._smoother = PoseSmoother()
        self._overlay_key = None
        self._overlay = None

    def process(self, inp: RenderInput, ctx: StageContext) -> StageResult[RenderOutput]:
        image = inp.frame.image.copy()
        metrics = {}

        if inp.homography is None:  # no paper: forget the old position
            self._smoother.reset()
        elif inp.grid is not None and inp.solution is not None:
            self._draw_words(image, inp)
            if ctx.debug:
                metrics["smoothing_gap_px"] = self._smoother.gap

        cv2.putText(image, f"{inp.state}  {inp.fps:.0f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return StageResult(RenderOutput(image), metrics=metrics)

    def _draw_words(self, image: np.ndarray, inp: RenderInput) -> None:
        """Blend the word lines into `image`, in place."""
        cfg, grid = self.config, inp.grid
        width, height = grid.cols * grid.cell_size, grid.rows * grid.cell_size
        colors, coverage = self._overlay_for(grid, inp.solution)

        steady = self._smoother.smooth(inp.homography, width, height, cfg.pose_smoothing, cfg.max_jump)
        frame_colors = project(colors, steady, image.shape)
        frame_coverage = project(coverage, steady, image.shape)
        blend(image, frame_colors, frame_coverage, cfg.alpha)

    def _overlay_for(self, grid: GridOutput, solution: SolverOutput):
        """The flat canvas, redrawn only when something that affects it changes."""
        key = (grid.rows, grid.cols, grid.cell_size, self.config.line_thickness,
               tuple((m.word, m.status, tuple(map(tuple, m.cells))) for m in solution.matches))
        if key != self._overlay_key:
            self._overlay_key = key
            self._overlay = draw_overlay(grid, solution, self.config.line_thickness)
        return self._overlay
