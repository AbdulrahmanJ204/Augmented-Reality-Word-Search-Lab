import cv2
import numpy as np


def find_candidates(
    small_binary: np.ndarray,
    min_area_ratio: float = 0.05,
    max_area_ratio: float = 0.92,
    poly_epsilon: float = 0.02,
    close_kernel: int = 3,
) -> list[np.ndarray]:
    """Convex quadrilaterals as (4,2) arrays, in small-image coordinates."""
    h, w = small_binary.shape[:2]
    img_area = float(h * w)
    min_area = min_area_ratio * img_area
    max_area = max_area_ratio * img_area

    work = small_binary
    if close_kernel > 1:
        k = close_kernel if close_kernel % 2 == 1 else close_kernel + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        work = cv2.morphologyEx(small_binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(work, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quads: list[np.ndarray] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, poly_epsilon * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        quad = approx.reshape(4, 2).astype(np.float32)

        # If a thick border yields both an outer and inner quad (~12px apart), keep the smaller inner one
        duplicate_idx = -1
        for i, existing in enumerate(quads):
            if (
                np.mean(np.abs(np.sort(quad, axis=0) - np.sort(existing, axis=0)))
                < 12.0
            ):
                duplicate_idx = i
                break

        if duplicate_idx >= 0:
            if cv2.contourArea(quad) < cv2.contourArea(quads[duplicate_idx]):
                quads[duplicate_idx] = quad
        else:
            quads.append(quad)

    return quads


def _ink_mask(
    warped: np.ndarray,
    border_trim: float = 0.03,
    ink_thresh_offset: int = 0,
) -> np.ndarray:
    """Binary ink mask (1 = ink, 0 = paper) with outer frame line trimmed."""
    otsu_val, _ = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = float(np.clip(otsu_val + ink_thresh_offset, 1, 254))
    ink = (warped < thresh).astype(np.float64)

    if border_trim > 0.0:
        h, w = ink.shape
        ty = int(round(h * border_trim))
        tx = int(round(w * border_trim))
        if h - 2 * ty > 8 and w - 2 * tx > 8:
            ink = ink[ty : h - ty, tx : w - tx]

    return ink


def _best_axis_count(
    profile: np.ndarray, min_cells: int, max_cells: int, span: float = 1.0
) -> tuple[int, float]:
    """Infer cell count N in [min_cells, max_cells] and periodicity score (0..1) from a 1D ink profile.

    span: the profile is only this fraction of the whole grid side (the border was trimmed), so it
    holds N * span periods, not N. Without it the count comes out too small (9 for a 10x10 grid).
    """
    n_samples = len(profile)
    if n_samples < max_cells * 2:
        return min_cells, 0.0

    p = profile.astype(np.float64) - np.mean(profile)
    std = float(np.std(p))
    if std < 1e-6:
        return min_cells, 0.0
    p /= std

    t = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
    best_n = min_cells
    best_score = 0.0

    for n in range(min_cells, max_cells + 1):
        # Fundamental frequency correlation (phase-invariant via sin & cos)
        f = n * span
        c1 = float(np.mean(p * np.cos(f * t)))
        s1 = float(np.mean(p * np.sin(f * t)))
        # 2nd harmonic sharpens narrow character peaks vs wide blobs
        c2 = float(np.mean(p * np.cos(2 * f * t)))
        s2 = float(np.mean(p * np.sin(2 * f * t)))
        score = float(np.hypot(c1, s1) + 0.35 * np.hypot(c2, s2))
        if score > best_score:
            best_score = score
            best_n = n

    return best_n, float(np.clip(best_score * 1.6, 0.0, 1.0))


def estimate_grid_size(
    warped: np.ndarray,
    min_cells: int = 8,
    max_cells: int = 16,
    border_trim: float = 0.03,
    ink_thresh_offset: int = 0,
) -> tuple[int, int]:
    """(rows, cols) from the projection profile of ink."""
    ink = _ink_mask(
        warped, border_trim=border_trim, ink_thresh_offset=ink_thresh_offset
    )
    if ink.size == 0:
        return min_cells, min_cells

    span_y, span_x = ink.shape[0] / warped.shape[0], ink.shape[1] / warped.shape[1]
    rows, _ = _best_axis_count(ink.mean(axis=1), min_cells, max_cells, span_y)
    cols, _ = _best_axis_count(ink.mean(axis=0), min_cells, max_cells, span_x)
    return rows, cols


def grid_regularity(
    warped: np.ndarray,
    min_cells: int = 8,
    max_cells: int = 16,
    border_trim: float = 0.03,
    ink_thresh_offset: int = 0,
) -> float:
    """0..1, how regular the rows and columns of ink are."""
    ink = _ink_mask(
        warped, border_trim=border_trim, ink_thresh_offset=ink_thresh_offset
    )
    if ink.size == 0:
        return 0.0

    span_y, span_x = ink.shape[0] / warped.shape[0], ink.shape[1] / warped.shape[1]
    _, row_reg = _best_axis_count(ink.mean(axis=1), min_cells, max_cells, span_y)
    _, col_reg = _best_axis_count(ink.mean(axis=0), min_cells, max_cells, span_x)
    return float(np.sqrt(row_reg * col_reg))


def grid_confidence(
    warped: np.ndarray,
    rows: int,
    cols: int,
    center_box_ratio: float = 0.50,
    min_cell_ink: float = 0.08,
    margin_contrast: float = 1.30,
    ink_thresh_offset: int = 0,
) -> float:
    """0..1: the fraction of cells with ink in the center and clear margins."""
    if rows <= 0 or cols <= 0:
        return 0.0

    # No border trimming here so cell slicing aligns strictly with (rows * cell_size, cols * cell_size)
    ink = _ink_mask(warped, border_trim=0.0, ink_thresh_offset=ink_thresh_offset)
    h, w = ink.shape
    cell_h = h / rows
    cell_w = w / cols

    pad = (1.0 - center_box_ratio) / 2.0
    valid_cells = 0
    total_cells = rows * cols

    for r in range(rows):
        y0, y1 = int(round(r * cell_h)), int(round((r + 1) * cell_h))
        for c in range(cols):
            x0, x1 = int(round(c * cell_w)), int(round((c + 1) * cell_w))
            cell = ink[y0:y1, x0:x1]
            ch, cw = cell.shape
            if ch < 6 or cw < 6:
                continue

            # Inner center box where the letter sits
            cy0, cy1 = int(round(ch * pad)), int(round(ch * (1.0 - pad)))
            cx0, cx1 = int(round(cw * pad)), int(round(cw * (1.0 - pad)))
            center = cell[cy0:cy1, cx0:cx1]
            center_ink = float(center.mean())

            # Surrounding margin ring (inset 10% from outer cell edge to ignore printed gridlines)
            oy0, oy1 = int(round(ch * 0.10)), int(round(ch * 0.90))
            ox0, ox1 = int(round(cw * 0.10)), int(round(cw * 0.90))
            outer = cell[oy0:oy1, ox0:ox1]
            ring_ink_sum = float(outer.sum() - center.sum())
            ring_area = max(1, outer.size - center.size)
            ring_ink = ring_ink_sum / ring_area

            if (
                min_cell_ink <= center_ink <= 0.80
                and center_ink >= ring_ink * margin_contrast
            ):
                valid_cells += 1

    return float(valid_cells / total_cells)
