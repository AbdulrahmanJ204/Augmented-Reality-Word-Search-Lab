import numpy as np


def find_candidates(small_binary: np.ndarray) -> list[np.ndarray]:
    """Convex quadrilaterals as (4,2) arrays, in small-image coordinates."""
    raise NotImplementedError


def grid_regularity(warped: np.ndarray) -> float:
    """0..1, how regular the rows and columns of ink are."""
    raise NotImplementedError


def estimate_grid_size(warped: np.ndarray) -> tuple[int, int]:
    """(rows, cols) from the projection profile of ink."""
    raise NotImplementedError


def grid_confidence(warped: np.ndarray, rows: int, cols: int) -> float:
    """0..1: the fraction of cells with ink in the center and clear margins."""
    raise NotImplementedError