from dataclasses import dataclass

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.fake import fake_grid
from ar_wordsearch.models import GridOutput, PreprocessOutput


@dataclass
class GridConfig:
    min_cells: int = param(8, group="Grid size", minimum=4, maximum=16, help="Smallest grid size accepted")
    max_cells: int = param(16, group="Grid size", minimum=4, maximum=32)
    min_confidence: float = param(
        0.8, group="Detection", minimum=0.0, maximum=1.0, step=0.05, help="Below this: no grid"
    )
    cell_size: int = param(
        48, group="Grid size", minimum=16, maximum=128, step=8, help="Pixels per cell in the warped image"
    )
    subpixel: bool = param(True, group="Detection", help="Refine corners to sub-pixel accuracy")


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
    is_stub = True

    def process(
        self, inp: PreprocessOutput, ctx: StageContext
    ) -> StageResult[GridOutput]:
        # STUB: always "finds" a 12x12 grid in the middle of the frame.
        grid = fake_grid(inp.gray.shape, self.config.cell_size)
        return StageResult(grid, {"warped": grid.warped} if ctx.debug else {})
