from dataclasses import dataclass

import numpy as np

Cell = tuple[int, int]  # (row, col)


@dataclass
class GridOutput:
    """Result of grid detection and rectification.

    corners: ordered by position in the view (TL, TR, BR, BL as seen on screen),
        NOT by paper rotation. They lie on the inner edge of the black frame line,
        in full-resolution frame coordinates (even if detection ran on a downscaled copy).
    warped: grayscale image containing only the grid after perspective correction.
        Its size is (rows * cell_size, cols * cell_size). It may be rotated by
        90/180 degrees relative to the text until a rotation-fix step exists.
    confidence: 0..1, how much the candidate looks like a real grid.
        Computed by the Grid stage; used to reject "no grid" frames.

    The helper methods below are only valid when found is True.
    """
    found: bool
    corners: np.ndarray | None = None      # (4, 2) float32
    homography: np.ndarray | None = None   # 3x3, frame -> grid
    warped: np.ndarray | None = None
    rows: int = 0
    cols: int = 0
    cell_size: int = 0
    confidence: float = 0.0

    @property
    def homography_inv(self) -> np.ndarray:
        return np.linalg.inv(self.homography)  # grid -> frame

    def cell_center_grid(self, cell: Cell) -> tuple[float, float]:
        r, c = cell
        return ((c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size)

    def cell_center_frame(self, cell: Cell) -> tuple[float, float]:
        x, y = self.cell_center_grid(cell)
        p = self.homography_inv @ np.array([x, y, 1.0])
        return (p[0] / p[2], p[1] / p[2])
  
    def neighbors(self, cell: Cell) -> list[Cell]:
        r, c = cell
        around = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
        return [(a, b) for a, b in around if 0 <= a < self.rows and 0 <= b < self.cols]