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


def draw_overlay(grid: GridOutput, solution: SolverOutput, thickness: int) -> np.ndarray:
    """Draw the word lines on a flat canvas the size of the warped grid. Returns BGR lines on black."""
    size = (grid.rows * grid.cell_size, grid.cols * grid.cell_size)
    colors = np.zeros((*size, 3), np.uint8)
    for i, match in enumerate(solution.matches):
        if match.status == "missing":
            continue
        start = tuple(int(v) for v in grid.cell_center_grid(match.cells[0]))
        end = tuple(int(v) for v in grid.cell_center_grid(match.cells[-1]))
        cv2.line(colors, start, end, COLORS[i % len(COLORS)], thickness, cv2.LINE_AA)
    return colors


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
    is_stub = True  # the lines are not on the camera frame yet

    def __init__(self, config=None):
        super().__init__(config)
        self.reset()

    def reset(self) -> None:
        self._overlay_key = None
        self._overlay = None

    def process(self, inp: RenderInput, ctx: StageContext) -> StageResult[RenderOutput]:
        image = inp.frame.image.copy()
        debug_images = {}
        if inp.grid is not None and inp.solution is not None:
            colors = self._overlay_for(inp.grid, inp.solution)
            if ctx.debug:
                debug_images["flat lines"] = colors
                if inp.grid.warped is not None:
                    paper = cv2.cvtColor(inp.grid.warped, cv2.COLOR_GRAY2BGR)
                    debug_images["flat lines on the flat grid"] = cv2.addWeighted(paper, 0.5, colors, 0.5, 0)
        cv2.putText(image, f"{inp.state}  {inp.fps:.0f} FPS", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return StageResult(RenderOutput(image), debug_images)

    def _overlay_for(self, grid: GridOutput, solution: SolverOutput) -> np.ndarray:
        """The flat canvas, redrawn only when something that affects it changes."""
        key = (grid.rows, grid.cols, grid.cell_size, self.config.line_thickness,
               tuple((m.word, m.status, tuple(map(tuple, m.cells))) for m in solution.matches))
        if key != self._overlay_key:
            self._overlay_key = key
            self._overlay = draw_overlay(grid, solution, self.config.line_thickness)
        return self._overlay
