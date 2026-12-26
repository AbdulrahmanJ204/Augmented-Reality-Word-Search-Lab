from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import GridOutput, RenderInput, RenderOutput, SolverOutput
from ar_wordsearch.utils import occlusion

# BGR, one color per word (the puzzle has at most 10 words)
COLORS = [
    (60, 76, 231),
    (219, 134, 46),
    (96, 174, 39),
    (18, 156, 243),
    (173, 68, 142),
    (133, 160, 22),
    (153, 67, 232),
    (45, 110, 143),
    (160, 80, 40),
    (30, 120, 120),
]
WHITE = (255, 255, 255)
RED = (0, 0, 255)
OCCLUSION_METHODS = [
    "color",
    "cells",
    "difference",
    "cells + difference",
    "skin",
    "otsu",
    "hysteresis",
    "p-tile",
    "adaptive",
    "k-means",
    "mean shift",
    "mog2",
    "grabcut",
]


@dataclass
class RenderConfig:
    mirror: bool = param(
        False, group="Drawing", help="Flip the shown picture, for mirrored webcams"
    )
    line_thickness: int = param(16, group="Drawing", minimum=2, maximum=40)
    alpha: float = param(0.5, group="Drawing", minimum=0.1, maximum=1.0, step=0.05)
    pose_smoothing: float = param(
        0.5,
        group="Drawing",
        minimum=0.0,
        maximum=0.95,
        step=0.05,
        help="0 = no smoothing",
    )
    max_jump: float = param(
        40.0,
        group="Drawing",
        minimum=5.0,
        maximum=200.0,
        step=5.0,
        help="A corner that moves more than this (px) is not smoothed",
    )
    hide_covered: bool = param(
        True, group="Occlusion", help="Do not draw over a hand or pen"
    )
    occlusion_method: str = param(
        "color",
        group="Occlusion",
        choices=OCCLUSION_METHODS,
        help="How the covered part is found",
    )
    clean_open: int = param(
        5,
        group="Occlusion",
        minimum=0,
        maximum=31,
        step=1,
        help="Remove covered dots smaller than this. Not used by cells",
    )
    clean_close: int = param(
        13,
        group="Occlusion",
        minimum=0,
        maximum=41,
        step=1,
        help="Fill holes smaller than this. Not used by cells",
    )
    color_blur: int = param(
        5,
        group="Occlusion",
        minimum=0,
        maximum=21,
        step=1,
        help="Blur before comparing colors with the paper. 0 = off",
    )
    color_limit: int = param(
        14,
        group="Occlusion: color",
        minimum=2,
        maximum=60,
        help="A pixel whose color is farther than this from the paper is covered. "
        "Also used by k-means and mean shift",
    )
    occlusion_threshold: float = param(
        0.5,
        group="Occlusion: cells",
        minimum=0.1,
        maximum=0.9,
        step=0.05,
        help="A cell scoring below this is covered",
    )
    difference_limit: int = param(
        40,
        group="Occlusion: difference",
        minimum=5,
        maximum=150,
        help="A pixel whose brightness changed more than this is covered",
    )
    both_threshold: float = param(
        0.75,
        group="Occlusion: cells + difference",
        minimum=0.1,
        maximum=0.9,
        step=0.05,
        help="Look for the hand around cells scoring below this",
    )
    both_limit: int = param(
        25,
        group="Occlusion: cells + difference",
        minimum=5,
        maximum=150,
        help="A pixel there whose brightness changed more than this is covered",
    )
    skin_cr_min: int = param(
        135, group="Occlusion: skin", minimum=0, maximum=255, help="Cr: how red"
    )
    skin_cr_max: int = param(180, group="Occlusion: skin", minimum=0, maximum=255)
    skin_cb_min: int = param(
        77, group="Occlusion: skin", minimum=0, maximum=255, help="Cb: how blue"
    )
    skin_cb_max: int = param(127, group="Occlusion: skin", minimum=0, maximum=255)
    otsu_minimum: int = param(
        10,
        group="Occlusion: otsu",
        minimum=0,
        maximum=60,
        help="Never use a lower threshold than this. 0 = plain Otsu",
    )
    hysteresis_low: int = param(
        9,
        group="Occlusion: hysteresis",
        minimum=1,
        maximum=60,
        help="Color distance that continues a covered region",
    )
    hysteresis_high: int = param(
        18,
        group="Occlusion: hysteresis",
        minimum=1,
        maximum=60,
        help="Color distance that starts a covered region",
    )
    p_tile_percent: int = param(
        20,
        group="Occlusion: p-tile",
        minimum=1,
        maximum=80,
        help="How much of the grid the hand is expected to cover (%)",
    )
    adaptive_block: int = param(
        101,
        group="Occlusion: adaptive",
        minimum=3,
        maximum=301,
        step=2,
        help="Size of the surroundings (px, odd)",
    )
    adaptive_c: int = param(
        10,
        group="Occlusion: adaptive",
        minimum=-10,
        maximum=60,
        help="A pixel darker than its surroundings by more than this is covered",
    )
    k_means_clusters: int = param(
        4,
        group="Occlusion: k-means",
        minimum=2,
        maximum=8,
        help="Number of colors. A cluster farther than color_limit from the paper is covered",
    )
    mean_shift_position: int = param(
        8,
        group="Occlusion: mean shift",
        minimum=2,
        maximum=20,
        help="How far (px) similar pixels are searched. Uses color_limit too",
    )
    mean_shift_color: int = param(
        24,
        group="Occlusion: mean shift",
        minimum=4,
        maximum=60,
        help="How different colors may be and still join one region",
    )
    mog2_history: int = param(
        200,
        group="Occlusion: mog2",
        minimum=10,
        maximum=1000,
        step=10,
        help="Frames it learns from. Lower = a still hand is forgotten sooner",
    )
    mog2_variance: int = param(
        16,
        group="Occlusion: mog2",
        minimum=2,
        maximum=100,
        help="Higher = less sensitive",
    )
    mog2_ignore_shadows: bool = param(
        True, group="Occlusion: mog2", help="Keep drawing in a shadow"
    )
    grabcut_iterations: int = param(
        2, group="Occlusion: grabcut", minimum=1, maximum=5, help="More = slower"
    )
    grabcut_threshold: float = param(
        0.75,
        group="Occlusion: grabcut",
        minimum=0.1,
        maximum=0.9,
        step=0.05,
        help="Start from the cells scoring below this",
    )
    grabcut_margin: int = param(
        25,
        group="Occlusion: grabcut",
        minimum=3,
        maximum=61,
        step=2,
        help="Size of the search area around those cells",
    )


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
        # cv2.line(colors, start, end, COLORS[i % len(COLORS)], thickness, cv2.LINE_AA)
        # cv2.line(coverage, start, end, 255, thickness, cv2.LINE_AA)
        points = np.array(
            [grid.cell_center_grid(cell) for cell in match.cells],
            dtype=np.int32,
        )
        cv2.polylines(
            colors, [points], False, COLORS[i % len(COLORS)], thickness, cv2.LINE_AA
        )
        cv2.polylines(coverage, [points], False, 255, thickness, cv2.LINE_AA)
        if len(points) >= 2:
            cv2.arrowedLine(
                colors,
                tuple(points[-2]),
                tuple(points[-1]),
                COLORS[i % len(COLORS)],
                thickness,
                cv2.LINE_AA,
                tipLength=0.35,
            )
            cv2.arrowedLine(
                coverage,
                tuple(points[-2]),
                tuple(points[-1]),
                255,
                thickness,
                cv2.LINE_AA,
                tipLength=0.35,
            )
        if match.status == "uncertain":
            radius = max(16, round(grid.cell_size * 0.19))
            badge_x = int(np.clip(points[0, 0], radius + 1, size[1] - radius - 2))
            badge_y = max(radius + 1, int(points[0, 1]) - radius - 2)
            center = (badge_x, badge_y)
            color = RED
            cv2.circle(colors, center, radius, color, -1, cv2.LINE_AA)
            cv2.circle(coverage, center, radius, 255, -1, cv2.LINE_AA)

            font_scale = radius / 10.0 * 0.7
            text_size, baseline = cv2.getTextSize(
                "?", cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, radius // 4)
            )
            text_origin = (
                badge_x - text_size[0] // 2,
                badge_y + (text_size[1] - baseline) // 2,
            )
            cv2.putText(
                colors,
                "?",
                text_origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                WHITE,
                max(1, radius // 4),
                cv2.LINE_AA,
            )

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
        new = cv2.perspectiveTransform(
            square.reshape(-1, 1, 2), np.linalg.inv(homography)
        )
        new = new.reshape(4, 2)
        if (
            self.corners is None
            or np.linalg.norm(new - self.corners, axis=1).max() > max_jump
        ):
            self.corners = new  # first frame or a big jump: do not average
        else:
            self.corners = amount * self.corners + (1 - amount) * new
        self.gap = float(np.linalg.norm(new - self.corners, axis=1).max())
        return cv2.getPerspectiveTransform(self.corners.astype(np.float32), square)


def project(image: np.ndarray, homography: np.ndarray, frame_shape) -> np.ndarray:
    """Move a flat grid image onto the frame. homography is frame -> grid, so invert it."""
    height, width = frame_shape[:2]
    return cv2.warpPerspective(image, np.linalg.inv(homography), (width, height))


def blend(
    image: np.ndarray, colors: np.ndarray, coverage: np.ndarray, alpha: float
) -> None:
    """Mix the lines into the picture, in place. Only pixels under a line change."""
    x, y, width, height = cv2.boundingRect(
        coverage
    )  # look only at the part that has lines (faster)
    area = (slice(y, y + height), slice(x, x + width))
    image, colors, coverage = (
        image[area],
        colors[area],
        coverage[area],
    )  # views: `image` still changes in place
    at = np.nonzero(coverage)
    weight = alpha * coverage[at][:, None] / 255.0
    # `colors` was drawn on black, so its edge pixels are already scaled by the coverage
    mixed = image[at] * (1 - weight) + colors[at] * alpha
    image[at] = np.clip(mixed, 0, 255).astype(np.uint8)


def draw_status_bar(
    image: np.ndarray, solution: SolverOutput | None, state: str, fps: float
) -> None:
    """State, FPS and one box per word at the bottom of the picture."""
    boxes = [(f"{state}  {fps:.0f} FPS", None, None)]  # (text, fill, border)
    if solution is not None:
        missing = []
        for i, match in enumerate(solution.matches):
            if match.status == "missing":
                missing.append((match.word, (110, 110, 110), (90, 90, 255)))
            else:
                mark = "?" if match.status == "uncertain" else ""
                boxes.append((match.word + mark, COLORS[i % len(COLORS)], None))
        if missing:
            boxes.append(("NOT FOUND:", None, None))
            boxes.extend(missing)

    height, width = image.shape[:2]
    font, scale, pad, row_height = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 8, 30
    placed, x, row = [], pad, 0
    for text, fill, border in boxes:
        box_width = cv2.getTextSize(text, font, scale, 1)[0][0] + 2 * pad
        if x + box_width > width - pad and x > pad:  # wrap to the next row
            x, row = pad, row + 1
        placed.append((x, row, box_width, text, fill, border))
        x += box_width + pad

    top = max(0, height - (row + 1) * row_height - pad)
    image[top:] = (image[top:] * 0.35).astype(np.uint8)  # darken so text is readable
    for x, row, box_width, text, fill, border in placed:
        y = top + pad // 2 + row * row_height
        corner = (x + box_width, y + row_height - 6)
        if fill is not None:
            cv2.rectangle(image, (x, y), corner, fill, -1)
        if border is not None:
            cv2.rectangle(image, (x, y), corner, border, 2)
        cv2.putText(
            image,
            text,
            (x + pad, y + row_height - 13),
            font,
            scale,
            WHITE,
            1,
            cv2.LINE_AA,
        )


@register
class Renderer(Stage[RenderInput, RenderOutput]):
    """Draws the result on the camera frame itself.

    Overlay canvas the size of the warped grid, one semi-transparent colored thick line per found
    word through its cell centers with round ends (redrawn only when the solution changes);
    projected onto the frame with the inverse homography, with the pose smoothed over time.
    Status bar: found words in their colors, missing words in another color, state, FPS.
    Does not draw over what a hand or pen covers, found by `occlusion_method`.
    """

    role = "render"
    name = "default"
    Config = RenderConfig

    def __init__(self, config=None):
        super().__init__(config)
        self.reset()

    def reset(self) -> None:
        self._smoother = PoseSmoother()
        self._background = occlusion.BackgroundModel()
        self._overlay_key = None
        self._overlay = None

    def process(self, inp: RenderInput, ctx: StageContext) -> StageResult[RenderOutput]:
        image = inp.frame.image.copy()
        debug_images, metrics = {}, {}

        if inp.homography is None:  # no paper: forget the old position
            self._smoother.reset()
            self._background.reset()
        elif inp.grid is not None and inp.solution is not None:
            covered = self._draw_words(image, inp)
            if ctx.debug:
                metrics["smoothing_gap_px"] = self._smoother.gap
                if covered is not None:
                    debug_images["covered"] = covered
                    metrics["covered_percent"] = (
                        100.0 * cv2.countNonZero(covered) / covered.size
                    )

        if self.config.mirror:  # before the status bar, so its text stays readable
            image = cv2.flip(image, 1)
        draw_status_bar(image, inp.solution, inp.state, inp.fps)
        return StageResult(RenderOutput(image), debug_images, metrics)

    def _draw_words(self, image: np.ndarray, inp: RenderInput) -> np.ndarray | None:
        """Blend the word lines into `image`. Returns the covered mask (grid coordinates)."""
        cfg, grid = self.config, inp.grid
        width, height = grid.cols * grid.cell_size, grid.rows * grid.cell_size
        colors, coverage = self._overlay_for(grid, inp.solution)

        steady = self._smoother.smooth(
            inp.homography, width, height, cfg.pose_smoothing, cfg.max_jump
        )
        frame_colors = project(colors, steady, image.shape)
        frame_coverage = project(coverage, steady, image.shape)

        covered = None
        if cfg.hide_covered and grid.warped is not None:
            covered = self._covered_mask(inp)
            # the UNsmoothed homography: the hand is where the camera sees it now
            hidden = project(covered, inp.homography, image.shape) > 0
            frame_colors[hidden] = 0
            frame_coverage[hidden] = 0

        blend(image, frame_colors, frame_coverage, cfg.alpha)
        return covered

    def _covered_mask(self, inp: RenderInput) -> np.ndarray:
        """Where something covers the paper (grid coordinates, 255 = covered), by the chosen method."""
        cfg, grid = self.config, inp.grid
        if cfg.occlusion_method != "mog2":
            self._background.reset()  # do not keep an old model for later
        if cfg.occlusion_method == "cells":
            gray = cv2.cvtColor(inp.frame.image, cv2.COLOR_BGR2GRAY)
            return occlusion.occlusion_mask(
                grid.warped,
                gray,
                inp.homography,
                grid.cell_size,
                cfg.occlusion_threshold,
            )

        flat = cv2.warpPerspective(
            inp.frame.image, inp.homography, grid.warped.shape[::-1]
        )
        now = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        match cfg.occlusion_method:
            case "color":
                mask = occlusion.color_mask(flat, cfg.color_limit, cfg.color_blur)
            case "difference":
                mask = occlusion.difference_mask(grid.warped, now, cfg.difference_limit)
            case "cells + difference":
                mask = occlusion.cells_difference_mask(
                    grid.warped, now, grid.cell_size, cfg.both_threshold, cfg.both_limit
                )
            case "skin":
                mask = occlusion.skin_mask(
                    flat,
                    cfg.skin_cr_min,
                    cfg.skin_cr_max,
                    cfg.skin_cb_min,
                    cfg.skin_cb_max,
                )
            case "otsu":
                mask = occlusion.otsu_mask(flat, cfg.otsu_minimum, cfg.color_blur)
            case "hysteresis":
                mask = occlusion.hysteresis_mask(
                    flat, cfg.hysteresis_low, cfg.hysteresis_high, cfg.color_blur
                )
            case "p-tile":
                mask = occlusion.p_tile_mask(flat, cfg.p_tile_percent, cfg.color_blur)
            case "adaptive":
                mask = occlusion.adaptive_mask(now, cfg.adaptive_block, cfg.adaptive_c)
            case "k-means":
                mask = occlusion.k_means_mask(
                    flat, cfg.k_means_clusters, cfg.color_limit, cfg.color_blur
                )
            case "mean shift":
                mask = occlusion.mean_shift_mask(
                    flat,
                    cfg.mean_shift_position,
                    cfg.mean_shift_color,
                    cfg.color_limit,
                    cfg.color_blur,
                )
            case "mog2":
                mask = self._background.mask(
                    flat, cfg.mog2_history, cfg.mog2_variance, cfg.mog2_ignore_shadows
                )
            case "grabcut":
                mask = occlusion.grabcut_mask(
                    grid.warped,
                    now,
                    flat,
                    grid.cell_size,
                    cfg.grabcut_iterations,
                    cfg.grabcut_threshold,
                    cfg.grabcut_margin,
                )
            case unknown:
                raise ValueError(f"Unknown occlusion_method {unknown!r}")
        return occlusion.clean_mask(mask, cfg.clean_open, cfg.clean_close)

    def _overlay_for(self, grid: GridOutput, solution: SolverOutput):
        """The flat canvas, redrawn only when something that affects it changes."""
        key = (
            grid.rows,
            grid.cols,
            grid.cell_size,
            self.config.line_thickness,
            tuple(
                (m.word, m.status, tuple(map(tuple, m.cells))) for m in solution.matches
            ),
        )
        if key != self._overlay_key:
            self._overlay_key = key
            self._overlay = draw_overlay(grid, solution, self.config.line_thickness)
        return self._overlay
