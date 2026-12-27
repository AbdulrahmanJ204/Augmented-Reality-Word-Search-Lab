from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.grid_processing.debug import debug_grid_processor
from ar_wordsearch.grid_processing.detection import (
    estimate_grid_size,
    find_candidates,
    grid_confidence,
    grid_regularity,
)
from ar_wordsearch.models import GridOutput, PreprocessOutput
from ar_wordsearch.utils.perspective import (
    compute_homography,
    order_corners,
    refine_corners,
    warp_to_grid,
)


@dataclass
class GridConfig:
    debug_every_step: bool = param(
            False, group="Debugging", help="Debug every step, makes grid stage takes 4 - 7 seconds"
        )
    # --- Grid size ---
    min_cells: int = param(
        8, group="Grid size", minimum=4, maximum=16, help="Smallest grid size accepted"
    )
    max_cells: int = param(16, group="Grid size", minimum=4, maximum=32)
    cell_size: int = param(
        48,
        group="Grid size",
        minimum=16,
        maximum=128,
        step=8,
        help="Pixels per cell in the warped image",
    )

    # --- Candidates ---
    min_area_ratio: float = param(
        0.05,
        group="Candidates",
        minimum=0.01,
        maximum=0.50,
        step=0.01,
        help="Min quad area vs frame area",
    )
    max_area_ratio: float = param(
        0.92,
        group="Candidates",
        minimum=0.50,
        maximum=0.99,
        step=0.01,
        help="Max quad area (ignores paper edge)",
    )
    poly_epsilon: float = param(
        0.02,
        group="Candidates",
        minimum=0.005,
        maximum=0.08,
        step=0.005,
        help="approxPolyDP tolerance",
    )
    close_kernel: int = param(
        3,
        group="Candidates",
        minimum=1,
        maximum=11,
        step=2,
        help="Morph close kernel to heal broken borders",
    )

    # --- Detection ---
    min_regularity: float = param(
        0.20,
        group="Detection",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="Min periodicity score for candidates",
    )
    min_confidence: float = param(
        0.70,
        group="Detection",
        minimum=0.0,
        maximum=1.0,
        step=0.05,
        help="Below this: no grid",
    )
    border_trim: float = param(
        0.03,
        group="Detection",
        minimum=0.0,
        maximum=0.10,
        step=0.005,
        help="Outer fraction trimmed before profiling",
    )
    ink_thresh_offset: int = param(
        0,
        group="Detection",
        minimum=-40,
        maximum=40,
        step=2,
        help="Offset on Otsu threshold for ink mask",
    )
    subpixel: bool = param(
        True, group="Detection", help="Refine corners to sub-pixel accuracy"
    )

    # --- Verification ---
    center_box_ratio: float = param(
        0.50,
        group="Verification",
        minimum=0.25,
        maximum=0.80,
        step=0.05,
        help="Inner cell fraction checked for ink",
    )
    min_cell_ink: float = param(
        0.08,
        group="Verification",
        minimum=0.01,
        maximum=0.40,
        step=0.01,
        help="Min ink density in cell center",
    )
    max_cell_ink: float = param(
        0.90,
        group="Verification",
        minimum=0.60,
        maximum=1.0,
        step=0.01,
        help="Max ink density in cell center",
    )
    margin_contrast: float = param(
        1.30,
        group="Verification",
        minimum=1.0,
        maximum=3.0,
        step=0.10,
        help="Center-to-margin ink ratio",
    )


@register
class GridProcessor(Stage[PreprocessOutput, GridOutput]):
    """Finds the word-search grid and rectifies it.

    Steps:
      1. Candidates: convex quadrilaterals from pre.small_binary.
      2. Validation: pick the one with regular rows and columns of ink (NOT the largest;
         the paper edge is also a quadrilateral). If none passes: found=False.
      3. Corners: order TL,TR,BR,BL as seen in the view, multiply by pre.scale to get
         full-frame coordinates, refine on pre.gray, place on the INNER edge of the frame line.
      4. Warp pre.gray into `warped` (rows*cell_size x cols*cell_size) and store the homography.
      5. Size: infer rows and cols (projection profile or cell lines).
      6. Confidence: 0..1, how grid-like the candidate is.
    Must return found=False for frames without a grid (text page, empty surface).
    Helpers (signatures only): utils/perspective, utils/skeleton, grid_processing/detection.
    """

    role = "grid"
    name = "default"
    Config = GridConfig
    config: GridConfig
    def process(
        self, inp: PreprocessOutput, ctx: StageContext
    ) -> StageResult[GridOutput]:
        cfg = self.config
        # debug: dict[str, np.ndarray] = {}
        debug: dict[str, np.ndarray] = (
            debug_grid_processor(inp, cfg) if ctx.debug and cfg.debug_every_step else {}
        )
        metrics: dict[str, float] = {}
        raw_quads = find_candidates(
            inp.small_binary,
            min_area_ratio=cfg.min_area_ratio,
            max_area_ratio=cfg.max_area_ratio,
            poly_epsilon=cfg.poly_epsilon,
            close_kernel=cfg.close_kernel,
        )
        scored: list[tuple[float, np.ndarray]] = []
        for quad in raw_quads:
            ordered = order_corners(quad)
            sides_x, sides_y = self.estimate_sides(ordered)
            w = int(np.clip(round(sides_x), 128, 640))
            h = int(np.clip(round(sides_y), 128, 640))
            H_tmp = compute_homography(ordered, w, h)
            work = warp_to_grid(inp.small_gray, H_tmp, w, h)
            reg = grid_regularity(
                work,
                min_cells=cfg.min_cells,
                max_cells=cfg.max_cells,
                border_trim=cfg.border_trim,
                ink_thresh_offset=cfg.ink_thresh_offset,
            )
            scored.append((reg, ordered))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_reg = scored[0][0] if scored else 0.0

        if ctx.debug:
            metrics["candidates"] = float(len(scored))
            metrics["best_regularity"] = float(best_reg)
            cand_vis = cv2.cvtColor(inp.small_gray, cv2.COLOR_GRAY2BGR)
            for i, (reg, q) in enumerate(scored):
                color = (
                    (0, 255, 0)
                    if (i == 0 and reg >= cfg.min_regularity)
                    else (0, 165, 255)
                )
                cv2.polylines(
                    cand_vis, [q.astype(np.int32).reshape(-1, 1, 2)], True, color, 2
                )
            debug["candidates"] = cand_vis

        if not scored or best_reg < cfg.min_regularity:
            if ctx.debug:
                metrics["confidence"] = 0.0
            return StageResult(GridOutput(found=False, confidence=0.0), debug, metrics)

        _, best_quad = scored[0]
        raw_corners = (best_quad + 0.5) * inp.scale - 0.5
        corners = (
            refine_corners(inp.gray, raw_corners)
            if cfg.subpixel
            else raw_corners.astype(np.float32)
        )
        if ctx.debug:
            corner_vis = cv2.cvtColor(inp.gray, cv2.COLOR_GRAY2BGR)
            for pt in raw_corners.astype(np.int32):
                cv2.circle(corner_vis, tuple(pt), 6, (0, 0, 255), 2)
            for pt in corners.astype(np.int32):
                cv2.circle(corner_vis, tuple(pt), 4, (255, 255, 0), -1)
            debug["corners"] = corner_vis

        sides_x, sides_y = self.estimate_sides(corners)
        est_w = int(np.clip(round(sides_x), 256, 1024))
        est_h = int(np.clip(round(sides_y), 256, 1024))
        work_full = warp_to_grid(
            inp.gray, compute_homography(corners, est_w, est_h), est_w, est_h
        )

        rows, cols = estimate_grid_size(
            work_full,
            min_cells=cfg.min_cells,
            max_cells=cfg.max_cells,
            border_trim=cfg.border_trim,
            ink_thresh_offset=cfg.ink_thresh_offset,
        )

        size_w = cols * cfg.cell_size
        size_h = rows * cfg.cell_size
        homography = compute_homography(corners, size_w, size_h)
        warped = warp_to_grid(inp.gray, homography, size_w, size_h)

        confidence = grid_confidence(
            warped,
            rows,
            cols,
            center_box_ratio=cfg.center_box_ratio,
            min_cell_ink=cfg.min_cell_ink,
            max_cell_ink=cfg.max_cell_ink,
            margin_contrast=cfg.margin_contrast,
            ink_thresh_offset=cfg.ink_thresh_offset,
        )
        if ctx.debug:
            metrics["rows"] = float(rows)
            metrics["cols"] = float(cols)
            metrics["confidence"] = float(confidence)
            debug["warped"] = warped

        in_range = (cfg.min_cells <= rows <= cfg.max_cells) and (
            cfg.min_cells <= cols <= cfg.max_cells
        )
        if not in_range or confidence < cfg.min_confidence:
            return StageResult(
                GridOutput(found=False, confidence=confidence), debug, metrics
            )

        grid = GridOutput(
            found=True,
            corners=corners.astype(np.float32),
            homography=homography,
            warped=warped,
            rows=rows,
            cols=cols,
            cell_size=cfg.cell_size,
            confidence=confidence,
        )
        return StageResult(grid, debug, metrics)

    def estimate_sides(self, ordered):
        top_len = np.linalg.norm(ordered[1] - ordered[0])
        bottom_len = np.linalg.norm(ordered[2] - ordered[3])
        sides_x = (top_len + bottom_len) / 2.0
        right_len = np.linalg.norm(ordered[2] - ordered[1])
        left_len = np.linalg.norm(ordered[3] - ordered[0])
        sides_y = (right_len + left_len) / 2.0
        return sides_x, sides_y
