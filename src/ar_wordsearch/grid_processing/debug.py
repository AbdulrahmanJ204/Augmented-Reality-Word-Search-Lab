
"""
Grid detection diagnostics.

This module is independent of the actual detection implementation.
It reproduces the calculations for visualization and returns images
that can be added directly to StageResult.debug.

It does not modify the original detection functions.
"""

from __future__ import annotations

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ar_wordsearch.grid_processing.detection import (
    find_candidates,
    grid_regularity,
    estimate_grid_size,
    grid_confidence,
)
from ar_wordsearch.utils.perspective import (
    compute_homography,
    order_corners,
    refine_corners,
    warp_to_grid,
)


# ============================================================
# General helpers
# ============================================================

def _save(debug, name, image):
    if image is None:
        return

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    debug[name] = image.copy()


def _save_plot(debug, name, fig):
    fig.tight_layout()
    fig.canvas.draw()

    rgba = np.asarray(fig.canvas.buffer_rgba())
    image = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    debug[name] = image
    plt.close(fig)


def _gray(image):
    if image.ndim == 2:
        return image

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _statistics(debug, name, values, title="Statistics"):
    fig, ax = plt.subplots(figsize=(11, max(2.5, len(values) * 0.35)))

    ax.axis("off")

    data = [
        [str(key), str(value)]
        for key, value in values.items()
    ]

    table = ax.table(
        cellText=data,
        colLabels=["Property", "Value"],
        loc="center",
        cellLoc="left",
        colWidths=[0.48, 0.52],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.45)

    ax.set_title(title, pad=15)

    _save_plot(debug, name, fig)


def _image_with_text(image, title):
    result = cv2.cvtColor(_gray(image), cv2.COLOR_GRAY2BGR)

    cv2.rectangle(
        result, (0, 0), (result.shape[1], 38),
        (30, 30, 30), -1
    )

    cv2.putText(
        result,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
    )

    return result


# ============================================================
# 1. Candidate detection diagnostics
# ============================================================

def _debug_candidates(binary, cfg, debug):

    h, w = binary.shape
    image_area = h * w

    min_area = cfg.min_area_ratio * image_area
    max_area = cfg.max_area_ratio * image_area

    _save(debug, "01_candidate_input", binary)

    # Morphological closing
    work = binary.copy()

    if cfg.close_kernel > 1:
        k = (
            cfg.close_kernel
            if cfg.close_kernel % 2 == 1
            else cfg.close_kernel + 1
        )

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (k, k)
        )

        work = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, kernel
        )

    _save(debug, "02_candidate_closing", work)

    # Contour extraction
    contours, _ = cv2.findContours(
        work.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    contour_vis = cv2.cvtColor(
        work, cv2.COLOR_GRAY2BGR
    )

    cv2.drawContours(
        contour_vis, contours, -1, (0, 255, 0), 1
    )

    _save(debug, "03_candidate_all_contours", contour_vis)

    # Area filtering
    area_vis = contour_vis.copy()
    area_accepted = []
    rejected_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if min_area <= area <= max_area:
            area_accepted.append(cnt)

            cv2.drawContours(
                area_vis, [cnt], -1, (0, 255, 0), 2
            )
        else:
            rejected_area += 1

            cv2.drawContours(
                area_vis, [cnt], -1, (0, 0, 255), 1
            )

    _save(debug, "04_candidate_area_filter", area_vis)

    # Polygon approximation
    polygon_vis = cv2.cvtColor(
        binary, cv2.COLOR_GRAY2BGR
    )

    polygon_accepted = []
    rejected_polygon = 0

    for cnt in area_accepted:
        perimeter = cv2.arcLength(cnt, True)

        approx = cv2.approxPolyDP(
            cnt,
            cfg.poly_epsilon * perimeter,
            True,
        )

        if len(approx) == 4 and cv2.isContourConvex(approx):
            polygon_accepted.append(
                approx.reshape(4, 2).astype(np.float32)
            )

            cv2.polylines(
                polygon_vis, [approx], True,
                (0, 255, 0), 2
            )
        else:
            rejected_polygon += 1

            cv2.drawContours(
                polygon_vis, [cnt], -1,
                (0, 0, 255), 1
            )

    _save(debug, "05_candidate_polygon_filter", polygon_vis)

    # Actual function result, including duplicate removal
    candidates = find_candidates(
        binary,
        min_area_ratio=cfg.min_area_ratio,
        max_area_ratio=cfg.max_area_ratio,
        poly_epsilon=cfg.poly_epsilon,
        close_kernel=cfg.close_kernel,
    )

    final_vis = cv2.cvtColor(
        binary, cv2.COLOR_GRAY2BGR
    )

    for i, quad in enumerate(candidates):
        pts = quad.astype(np.int32)

        cv2.polylines(
            final_vis,
            [pts],
            True,
            (0, 255, 0),
            2,
        )

        center = np.mean(pts, axis=0).astype(int)

        cv2.putText(
            final_vis,
            str(i + 1),
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    _save(debug, "06_candidate_final_quads", final_vis)

    _statistics(
        debug,
        "07_candidate_statistics",
        {
            "Image dimensions": f"{w} x {h}",
            "Image area": image_area,
            "Minimum contour area": round(min_area, 2),
            "Maximum contour area": round(max_area, 2),
            "Total contours": len(contours),
            "Rejected by area": rejected_area,
            "Accepted by area": len(area_accepted),
            "Rejected by polygon": rejected_polygon,
            "Polygon candidates": len(polygon_accepted),
            "Final candidates after duplicate removal": len(candidates),
            "Closing kernel": cfg.close_kernel,
            "Polygon epsilon": cfg.poly_epsilon,
        },
        "Candidate detection statistics",
    )

    return candidates


# ============================================================
# 2. Ink mask diagnostics
# ============================================================

def _make_ink_mask(
    warped,
    border_trim,
    ink_thresh_offset,
    debug,
    prefix,
):
    otsu_val, otsu_binary = cv2.threshold(
        warped,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    threshold = float(np.clip(
        otsu_val + ink_thresh_offset, 1, 254
    ))

    # Reproduce the original implementation exactly.
    ink = (warped < threshold).astype(np.float64)

    _save(debug, f"{prefix}_01_grayscale", warped)
    _save(debug, f"{prefix}_02_otsu_binary", otsu_binary)
    _save(
        debug,
        f"{prefix}_03_raw_ink",
        (ink * 255).astype(np.uint8),
    )

    # Histogram
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].hist(
        warped.ravel(), bins=256, range=(0, 256)
    )

    axes[0].axvline(
        otsu_val,
        color="red",
        linestyle="--",
        label=f"Otsu: {otsu_val}",
    )

    axes[0].axvline(
        threshold,
        color="green",
        linestyle="--",
        label=f"Final: {threshold}",
    )

    axes[0].set_title("Grayscale histogram")
    axes[0].set_xlabel("Pixel intensity")
    axes[0].set_ylabel("Pixel count")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].imshow(ink, cmap="gray")
    axes[1].set_title("Ink mask before trimming")

    _save_plot(
        debug, f"{prefix}_04_threshold_analysis", fig
    )

    # Border trimming
    h, w = ink.shape
    ty = int(round(h * border_trim))
    tx = int(round(w * border_trim))

    trim_vis = cv2.cvtColor(
        warped, cv2.COLOR_GRAY2BGR
    )

    if border_trim > 0.0:
        if h - 2 * ty > 8 and w - 2 * tx > 8:

            cv2.rectangle(
                trim_vis,
                (0, 0),
                (w - 1, h - 1),
                (0, 0, 255),
                2,
            )

            cv2.rectangle(
                trim_vis,
                (tx, ty),
                (w - tx - 1, h - ty - 1),
                (0, 255, 0),
                2,
            )

            ink = ink[ty:h-ty, tx:w-tx]

    _save(debug, f"{prefix}_05_trim_boundaries", trim_vis)

    _save(
        debug,
        f"{prefix}_06_final_ink",
        (ink * 255).astype(np.uint8),
    )

    _statistics(
        debug,
        f"{prefix}_07_statistics",
        {
            "Original width": w,
            "Original height": h,
            "Otsu threshold": otsu_val,
            "Threshold offset": ink_thresh_offset,
            "Final threshold": threshold,
            "Border trim": border_trim,
            "Removed horizontal pixels per side": tx,
            "Removed vertical pixels per side": ty,
            "Final width": ink.shape[1],
            "Final height": ink.shape[0],
            "Remaining horizontal span": round(
                ink.shape[1] / w, 5
            ),
            "Remaining vertical span": round(
                ink.shape[0] / h, 5
            ),
            "Ink density": round(float(ink.mean()), 5),
        },
        "Ink mask calculations",
    )

    return ink


# ============================================================
# 3. Complete frequency analysis
# ============================================================

def _debug_axis_count(
    profile,
    min_cells,
    max_cells,
    span,
    debug,
    prefix,
):
    """
    Reproduce _best_axis_count and visualize EVERY candidate N.

    One detailed image per candidate, plus score comparisons
    and a complete numerical table.
    """

    n_samples = len(profile)

    mean_value = float(np.mean(profile))
    centered = profile.astype(np.float64) - mean_value
    std = float(np.std(centered))

    _plot_profile = None

    # Original profile
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(profile)
    ax.set_title(f"{prefix}: original projection profile")
    ax.set_xlabel("Pixel position")
    ax.set_ylabel("Ink density")
    ax.grid(alpha=0.3)

    _save_plot(debug, f"{prefix}_01_original_profile", fig)

    # Centered signal
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(centered)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_title(
        f"Mean subtraction: mean = {mean_value:.6f}"
    )
    ax.set_xlabel("Pixel position")
    ax.grid(alpha=0.3)

    _save_plot(debug, f"{prefix}_02_centered_signal", fig)

    if n_samples < max_cells * 2 or std < 1e-6:
        _statistics(
            debug,
            f"{prefix}_03_early_exit",
            {
                "Samples": n_samples,
                "Required minimum samples": max_cells * 2,
                "Standard deviation": std,
                "Result": "Early exit",
            },
        )

        return min_cells, 0.0

    # Normalize
    p = centered / std

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(p)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_title(
        f"Normalized signal | mean={mean_value:.5f}, std={std:.5f}"
    )
    ax.set_xlabel("Pixel position")
    ax.set_ylabel("Normalized amplitude")
    ax.grid(alpha=0.3)

    _save_plot(debug, f"{prefix}_03_normalized_signal", fig)

    # Angular positions
    t = np.linspace(
        0.0, 2.0 * np.pi,
        n_samples,
        endpoint=False,
    )

    results = []

    # --------------------------------------------------------
    # Evaluate EVERY possible N
    # --------------------------------------------------------

    for n in range(min_cells, max_cells + 1):

        f = n * span

        # Fundamental
        cos1 = np.cos(f * t)
        sin1 = np.sin(f * t)

        c1 = float(np.mean(p * cos1))
        s1 = float(np.mean(p * sin1))

        magnitude1 = float(np.hypot(c1, s1))

        # Second harmonic
        cos2 = np.cos(2 * f * t)
        sin2 = np.sin(2 * f * t)

        c2 = float(np.mean(p * cos2))
        s2 = float(np.mean(p * sin2))

        magnitude2 = float(np.hypot(c2, s2))

        weighted_harmonic = 0.35 * magnitude2

        combined = magnitude1 + weighted_harmonic

        results.append({
            "n": n,
            "f": f,
            "c1": c1,
            "s1": s1,
            "magnitude1": magnitude1,
            "c2": c2,
            "s2": s2,
            "magnitude2": magnitude2,
            "weighted_harmonic": weighted_harmonic,
            "combined": combined,
        })

        # ----------------------------------------------------
        # Detailed visualization for THIS candidate N
        # ----------------------------------------------------

        fundamental = (
            c1 * cos1 + s1 * sin1
        )

        harmonic = (
            c2 * cos2 + s2 * sin2
        )

        combined_signal = (
            fundamental + 0.35 * harmonic
        )

        fig, axes = plt.subplots(
            3, 1, figsize=(13, 9)
        )

        # Input and fundamental reconstruction
        axes[0].plot(
            p, label="Normalized input", alpha=0.75
        )

        axes[0].plot(
            fundamental,
            label="Fundamental reconstruction",
        )

        axes[0].set_title(
            f"N={n}: fundamental frequency f={f:.4f}"
        )

        axes[0].legend()
        axes[0].grid(alpha=0.25)

        # Harmonic
        axes[1].plot(
            p, label="Normalized input", alpha=0.65
        )

        axes[1].plot(
            0.35 * harmonic,
            label="Weighted second harmonic",
        )

        axes[1].set_title(
            f"Second harmonic: 2f={2*f:.4f}"
        )

        axes[1].legend()
        axes[1].grid(alpha=0.25)

        # Combined signal
        axes[2].plot(
            p,
            label="Normalized input",
            alpha=0.5,
        )

        axes[2].plot(
            combined_signal,
            label="Fundamental + weighted harmonic",
        )

        axes[2].set_title(
            f"Combined signal | score={combined:.6f}"
        )

        axes[2].legend()
        axes[2].grid(alpha=0.25)

        fig.suptitle(
            f"{prefix} | Testing candidate N={n}",
            fontsize=14,
        )

        _save_plot(
            debug,
            f"{prefix}_candidate_N{n:02d}",
            fig,
        )

    # --------------------------------------------------------
    # Compare ALL candidate scores
    # --------------------------------------------------------

    scores = np.array([
        result["combined"] for result in results
    ])

    best_idx = int(np.argmax(scores))
    best_n = results[best_idx]["n"]

    best_raw = float(scores[best_idx])
    final_score = float(np.clip(
        best_raw * 1.6, 0.0, 1.0
    ))

    candidate_ns = [r["n"] for r in results]

    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        candidate_ns,
        scores,
        marker="o",
        linewidth=2,
    )

    ax.axvline(
        best_n,
        color="red",
        linestyle="--",
        label=f"Selected N={best_n}",
    )

    ax.set_xticks(candidate_ns)
    ax.set_title(
        f"{prefix}: ALL candidate scores"
    )
    ax.set_xlabel("Candidate cell count N")
    ax.set_ylabel("Combined score")
    ax.grid(alpha=0.3)
    ax.legend()

    _save_plot(
        debug, f"{prefix}_all_candidate_scores", fig
    )

    # Fundamental vs harmonic contribution
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.plot(
        candidate_ns,
        [r["magnitude1"] for r in results],
        marker="o",
        label="Fundamental magnitude",
    )

    ax.plot(
        candidate_ns,
        [r["magnitude2"] for r in results],
        marker="s",
        label="Second harmonic magnitude",
    )

    ax.plot(
        candidate_ns,
        [r["weighted_harmonic"] for r in results],
        marker="^",
        label="Weighted harmonic contribution (0.35)",
    )

    ax.plot(
        candidate_ns,
        scores,
        marker="x",
        linewidth=2,
        label="Combined score",
    )

    ax.set_xticks(candidate_ns)
    ax.set_title(f"{prefix}: signal contribution comparison")
    ax.set_xlabel("Candidate N")
    ax.set_ylabel("Magnitude")
    ax.legend()
    ax.grid(alpha=0.3)

    _save_plot(
        debug, f"{prefix}_signal_contributions", fig
    )

    # Complete calculation table
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.axis("off")

    columns = [
        "N",
        "f",
        "c1",
        "s1",
        "|H1|",
        "c2",
        "s2",
        "|H2|",
        "0.35|H2|",
        "Combined",
    ]

    table_data = []

    for r in results:
        table_data.append([
            r["n"],
            f'{r["f"]:.4f}',
            f'{r["c1"]:.5f}',
            f'{r["s1"]:.5f}',
            f'{r["magnitude1"]:.5f}',
            f'{r["c2"]:.5f}',
            f'{r["s2"]:.5f}',
            f'{r["magnitude2"]:.5f}',
            f'{r["weighted_harmonic"]:.5f}',
            f'{r["combined"]:.5f}',
        ])

    table = ax.table(
        cellText=table_data,
        colLabels=columns,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.7)

    ax.set_title(
        f"{prefix}: complete calculations for every N",
        pad=20,
    )

    _save_plot(
        debug, f"{prefix}_complete_calculation_table", fig
    )

    # Final winning statistics
    _statistics(
        debug,
        f"{prefix}_final_result",
        {
            "Samples": n_samples,
            "Mean subtracted": round(mean_value, 7),
            "Standard deviation": round(std, 7),
            "Span": round(span, 7),
            "Candidates tested": len(results),
            "Winning N": best_n,
            "Winning raw score": round(best_raw, 7),
            "Multiplier": 1.6,
            "Before clipping": round(best_raw * 1.6, 7),
            "Final score": round(final_score, 7),
        },
        f"{prefix}: final selection",
    )

    return best_n, final_score


# ============================================================
# 4. Grid-size estimation diagnostics
# ============================================================

def _debug_grid_size(warped, cfg, debug):

    ink = _make_ink_mask(
        warped,
        cfg.border_trim,
        cfg.ink_thresh_offset,
        debug,
        "size_ink",
    )

    if ink.size == 0:
        return cfg.min_cells, cfg.min_cells

    span_y = ink.shape[0] / warped.shape[0]
    span_x = ink.shape[1] / warped.shape[1]

    row_profile = ink.mean(axis=1)
    col_profile = ink.mean(axis=0)

    # Show both projections together
    fig, axes = plt.subplots(2, 1, figsize=(13, 7))

    axes[0].plot(row_profile)
    axes[0].set_title("Row projection: ink density per row")
    axes[0].set_xlabel("Y position")
    axes[0].grid(alpha=0.3)

    axes[1].plot(col_profile)
    axes[1].set_title("Column projection: ink density per column")
    axes[1].set_xlabel("X position")
    axes[1].grid(alpha=0.3)

    _save_plot(debug, "size_01_both_projections", fig)

    # Every possible row count
    rows, row_score = _debug_axis_count(
        row_profile,
        cfg.min_cells,
        cfg.max_cells,
        span_y,
        debug,
        "size_rows",
    )

    # Every possible column count
    cols, col_score = _debug_axis_count(
        col_profile,
        cfg.min_cells,
        cfg.max_cells,
        span_x,
        debug,
        "size_cols",
    )

    # Final estimated grid
    h, w = warped.shape

    grid_vis = cv2.cvtColor(
        warped, cv2.COLOR_GRAY2BGR
    )

    for r in range(1, rows):
        y = int(r * h / rows)
        cv2.line(
            grid_vis, (0, y), (w, y),
            (0, 255, 0), 1
        )

    for c in range(1, cols):
        x = int(c * w / cols)
        cv2.line(
            grid_vis, (x, 0), (x, h),
            (255, 0, 0), 1
        )

    cv2.putText(
        grid_vis,
        f"Estimated: {rows} x {cols}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )

    _save(debug, "size_02_estimated_grid", grid_vis)

    _statistics(
        debug,
        "size_03_final_statistics",
        {
            "Original width": w,
            "Original height": h,
            "Trimmed width": ink.shape[1],
            "Trimmed height": ink.shape[0],
            "Horizontal span (Y)": round(span_y, 6),
            "Vertical span (X)": round(span_x, 6),
            "Estimated rows": rows,
            "Estimated columns": cols,
            "Row score": round(row_score, 6),
            "Column score": round(col_score, 6),
        },
        "Grid size estimation",
    )

    return rows, cols


# ============================================================
# 5. Grid confidence diagnostics
# ============================================================

def _debug_confidence(warped, rows, cols, cfg, debug):

    ink = _make_ink_mask(
        warped,
        0.0,
        cfg.ink_thresh_offset,
        debug,
        "confidence_ink",
    )

    h, w = ink.shape
    cell_h = h // rows
    cell_w = w // cols

    if cell_h < 6 or cell_w < 6:
        return 0.0

    # Remove incomplete trailing pixels
    ink = ink[:rows * cell_h, :cols * cell_w]

    cells = ink.reshape(
        rows, cell_h, cols, cell_w
    ).transpose(0, 2, 1, 3)

    # Cell boundaries
    grid_vis = cv2.cvtColor(
        warped, cv2.COLOR_GRAY2BGR
    )

    for r in range(rows + 1):
        cv2.line(
            grid_vis,
            (0, r * cell_h),
            (cols * cell_w, r * cell_h),
            (255, 0, 0),
            1,
        )

    for c in range(cols + 1):
        cv2.line(
            grid_vis,
            (c * cell_w, 0),
            (c * cell_w, rows * cell_h),
            (255, 0, 0),
            1,
        )

    _save(debug, "confidence_01_cell_divisions", grid_vis)

    # Normalized coordinates
    ys, xs = np.mgrid[0:cell_h, 0:cell_w]

    fy = (ys + 0.5) / cell_h
    fx = (xs + 0.5) / cell_w

    # Center mask
    pad = (1.0 - cfg.center_box_ratio) / 2.0

    center = (
        (fy >= pad)
        & (fy < 1.0 - pad)
        & (fx >= pad)
        & (fx < 1.0 - pad)
    )

    # Outer region and margin ring
    outer = (
        (fy >= 0.10)
        & (fy < 0.90)
        & (fx >= 0.10)
        & (fx < 0.90)
    )

    ring = outer & ~center

    # Visualize masks
    masks = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)

    masks[center] = (0, 255, 0)
    masks[ring] = (0, 0, 255)

    _save(debug, "confidence_02_center_and_ring", masks)

    # Ink density
    center_ink = cells[..., center].mean(axis=-1)
    ring_ink = cells[..., ring].mean(axis=-1)

    # Validation conditions
    minimum_ok = center_ink >= cfg.min_cell_ink
    maximum_ok = center_ink <= cfg.max_cell_ink

    contrast_limit = ring_ink * cfg.margin_contrast

    contrast_ok = center_ink >= contrast_limit

    valid = minimum_ok & maximum_ok & contrast_ok

    # Heatmaps
    for name, data, title in [
        ("center_ink", center_ink, "Center ink density"),
        ("ring_ink", ring_ink, "Margin ring ink density"),
        ("contrast_limit", contrast_limit, "Required center ink"),
        ("center_minus_ring", center_ink - ring_ink, "Center minus ring"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 7))

        im = ax.imshow(data, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

        fig.colorbar(im, ax=ax)

        _save_plot(
            debug,
            f"confidence_03_{name}",
            fig,
        )

    # Separate conditions
    for name, condition in [
        ("minimum", minimum_ok),
        ("maximum", maximum_ok),
        ("contrast", contrast_ok),
        ("final", valid),
    ]:
        _save(
            debug,
            f"confidence_04_{name}_condition",
            condition.astype(np.uint8) * 255,
        )

    # Cell decision visualization
    result = cv2.cvtColor(
        warped, cv2.COLOR_GRAY2BGR
    )

    for r in range(rows):
        for c in range(cols):

            x1 = c * cell_w
            y1 = r * cell_h

            color = (
                (0, 255, 0)
                if valid[r, c]
                else (0, 0, 255)
            )

            cv2.rectangle(
                result,
                (x1, y1),
                (x1 + cell_w, y1 + cell_h),
                color,
                2,
            )

            label = (
                f"{center_ink[r,c]:.2f}/"
                f"{ring_ink[r,c]:.2f}"
            )

            cv2.putText(
                result,
                label,
                (x1 + 2, y1 + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.30,
                color,
                1,
            )

    _save(debug, "confidence_05_cell_decisions", result)

    confidence = float(valid.mean())

    _statistics(
        debug,
        "confidence_06_statistics",
        {
            "Rows": rows,
            "Columns": cols,
            "Total cells": rows * cols,
            "Cell width": cell_w,
            "Cell height": cell_h,
            "Center box ratio": cfg.center_box_ratio,
            "Minimum center ink": cfg.min_cell_ink,
            "Maximum center ink": cfg.max_cell_ink,
            "Margin contrast": cfg.margin_contrast,
            "Minimum condition passed": int(minimum_ok.sum()),
            "Maximum condition passed": int(maximum_ok.sum()),
            "Contrast condition passed": int(contrast_ok.sum()),
            "All conditions passed": int(valid.sum()),
            "Final confidence": round(confidence, 6),
        },
        "Grid confidence calculations",
    )

    # Condition comparison
    fig, ax = plt.subplots(figsize=(10, 4))

    names = ["Minimum", "Maximum", "Contrast", "All"]
    values = [
        minimum_ok.mean(),
        maximum_ok.mean(),
        contrast_ok.mean(),
        valid.mean(),
    ]

    ax.bar(names, values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction of cells passing")
    ax.set_title("Validation condition comparison")
    ax.grid(axis="y", alpha=0.3)

    _save_plot(debug, "confidence_07_condition_comparison", fig)

    return confidence


# ============================================================
# 6. Main debug entry point
# ============================================================

def debug_grid_processor(inp, cfg):
    """
    Run complete diagnostic analysis.

    Returns:
        dict[str, np.ndarray]

    The returned dictionary can be merged directly into
    StageResult.debug.

    This function is independent of GridProcessor's actual
    processing result.
    """

    debug = {}

    # --------------------------------------------------------
    # A. Input information
    # --------------------------------------------------------

    _save(debug, "00_input_gray", inp.gray)
    _save(debug, "00_input_small_gray", inp.small_gray)
    _save(debug, "00_input_small_binary", inp.small_binary)

    _statistics(
        debug,
        "00_input_statistics",
        {
            "Full image": str(inp.gray.shape),
            "Small image": str(inp.small_gray.shape),
            "Binary image": str(inp.small_binary.shape),
            "Scale": inp.scale,
            "Min cells": cfg.min_cells,
            "Max cells": cfg.max_cells,
            "Cell size": cfg.cell_size,
        },
        "Grid processor input",
    )

    # --------------------------------------------------------
    # B. Candidate detection
    # --------------------------------------------------------

    candidates = _debug_candidates(
        inp.small_binary, cfg, debug
    )

    if not candidates:
        _statistics(
            debug,
            "99_final_decision",
            {
                "Candidates": 0,
                "Result": "REJECTED",
                "Reason": "NO_CANDIDATES",
            },
        )
        return debug

    # --------------------------------------------------------
    # C. Candidate regularity scoring
    # --------------------------------------------------------

    scored = []

    candidate_vis = cv2.cvtColor(
        inp.small_gray, cv2.COLOR_GRAY2BGR
    )

    candidate_rows = []

    for i, quad in enumerate(candidates):

        ordered = order_corners(quad)

        top = np.linalg.norm(ordered[1] - ordered[0])
        bottom = np.linalg.norm(ordered[2] - ordered[3])

        right = np.linalg.norm(ordered[2] - ordered[1])
        left = np.linalg.norm(ordered[3] - ordered[0])

        sides_x = (top + bottom) / 2.0
        sides_y = (right + left) / 2.0

        debug_w = int(np.clip(round(sides_x), 128, 640))
        debug_h = int(np.clip(round(sides_y), 128, 640))

        H = compute_homography(
            ordered, debug_w, debug_h
        )

        candidate_warp = warp_to_grid(
            inp.small_gray, H, debug_w, debug_h
        )

        reg = grid_regularity(
            candidate_warp,
            min_cells=cfg.min_cells,
            max_cells=cfg.max_cells,
            border_trim=cfg.border_trim,
            ink_thresh_offset=cfg.ink_thresh_offset,
        )

        scored.append((reg, ordered))

        candidate_rows.append({
            "Candidate": i + 1,
            "Width": round(sides_x, 2),
            "Height": round(sides_y, 2),
            "Regularity": round(reg, 6),
            "Accepted": reg >= cfg.min_regularity,
        })

        color = (
            (0, 255, 0)
            if reg >= cfg.min_regularity
            else (0, 0, 255)
        )

        cv2.polylines(
            candidate_vis,
            [ordered.astype(np.int32).reshape(-1, 1, 2)],
            True,
            color,
            2,
        )

        center = np.mean(ordered, axis=0).astype(int)

        cv2.putText(
            candidate_vis,
            f"{i+1}: {reg:.2f}",
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )

        _save(
            debug,
            f"candidate_{i+1:02d}_warp",
            candidate_warp,
        )

    scored.sort(key=lambda item: item[0], reverse=True)

    _save(debug, "08_candidate_regularity_scores", candidate_vis)

    _statistics(
        debug,
        "08_candidate_regularity_table",
        {
            f"Candidate {r['Candidate']}": (
                f"Size={r['Width']}x{r['Height']}, "
                f"Regularity={r['Regularity']}, "
                f"Pass={r['Accepted']}"
            )
            for r in candidate_rows
        },
        "Candidate regularity ranking",
    )

    best_reg = scored[0][0]

    if best_reg < cfg.min_regularity:
        _statistics(
            debug,
            "99_final_decision",
            {
                "Candidates": len(candidates),
                "Best regularity": round(best_reg, 6),
                "Required regularity": cfg.min_regularity,
                "Result": "REJECTED",
                "Reason": "LOW_REGULARITY",
            },
        )
        return debug

    best_quad = scored[0][1]

    # --------------------------------------------------------
    # D. Corner transformation and refinement
    # --------------------------------------------------------

    raw_corners = (
        (best_quad + 0.5) * inp.scale - 0.5
    )

    corners = (
        refine_corners(inp.gray, raw_corners)
        if cfg.subpixel
        else raw_corners.astype(np.float32)
    )

    corner_vis = cv2.cvtColor(
        inp.gray, cv2.COLOR_GRAY2BGR
    )

    for i, (raw, refined) in enumerate(
        zip(raw_corners, corners)
    ):
        raw_pt = tuple(raw.astype(int))
        refined_pt = tuple(refined.astype(int))

        cv2.circle(
            corner_vis, raw_pt, 7,
            (0, 0, 255), 2
        )

        cv2.circle(
            corner_vis, refined_pt, 5,
            (0, 255, 0), -1
        )

        cv2.line(
            corner_vis, raw_pt, refined_pt,
            (255, 0, 0), 2
        )

        cv2.putText(
            corner_vis, str(i + 1),
            refined_pt,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )

    _save(debug, "09_corner_refinement", corner_vis)

    _statistics(
        debug,
        "09_corner_coordinates",
        {
            f"Corner {i+1} raw": str(raw_corners[i].round(3)),
            **{
                f"Corner {i+1} refined": str(corners[i].round(3))
                for i in range(4)
            },
        },
        "Corner coordinates",
    )

    # --------------------------------------------------------
    # E. Preliminary warp for grid-size estimation
    # --------------------------------------------------------

    top = np.linalg.norm(corners[1] - corners[0])
    bottom = np.linalg.norm(corners[2] - corners[3])

    right = np.linalg.norm(corners[2] - corners[1])
    left = np.linalg.norm(corners[3] - corners[0])

    est_w = int(np.clip(round((top + bottom) / 2), 256, 1024))
    est_h = int(np.clip(round((right + left) / 2), 256, 1024))

    preliminary_H = compute_homography(
        corners, est_w, est_h
    )

    work_full = warp_to_grid(
        inp.gray, preliminary_H, est_w, est_h
    )

    _save(debug, "10_preliminary_warp", work_full)

    # --------------------------------------------------------
    # F. Estimate grid size
    # --------------------------------------------------------

    rows, cols = _debug_grid_size(
        work_full, cfg, debug
    )

    # Compare actual grid lines with estimated grid
    size_comparison = cv2.cvtColor(
        work_full, cv2.COLOR_GRAY2BGR
    )

    h, w = work_full.shape

    for r in range(1, rows):
        y = int(r * h / rows)
        cv2.line(
            size_comparison,
            (0, y), (w, y),
            (0, 255, 0), 1
        )

    for c in range(1, cols):
        x = int(c * w / cols)
        cv2.line(
            size_comparison,
            (x, 0), (x, h),
            (255, 0, 0), 1
        )

    _save(
        debug,
        "11_preliminary_warp_grid",
        size_comparison,
    )

    # --------------------------------------------------------
    # G. Final warp at the configured cell size
    # --------------------------------------------------------

    size_w = cols * cfg.cell_size
    size_h = rows * cfg.cell_size

    homography = compute_homography(
        corners, size_w, size_h
    )

    warped = warp_to_grid(
        inp.gray, homography, size_w, size_h
    )

    _save(debug, "12_final_warp", warped)

    _statistics(
        debug,
        "12_warp_statistics",
        {
            "Estimated rows": rows,
            "Estimated columns": cols,
            "Configured cell size": cfg.cell_size,
            "Final width": size_w,
            "Final height": size_h,
            "Actual warped shape": str(warped.shape),
            "Best regularity": round(best_reg, 6),
        },
        "Final perspective transformation",
    )

    # --------------------------------------------------------
    # H. Final confidence
    # --------------------------------------------------------

    confidence = _debug_confidence(
        warped, rows, cols, cfg, debug
    )

    # --------------------------------------------------------
    # I. Final decision
    # --------------------------------------------------------

    in_range = (
        cfg.min_cells <= rows <= cfg.max_cells
        and cfg.min_cells <= cols <= cfg.max_cells
    )

    accepted = (
        in_range
        and confidence >= cfg.min_confidence
    )

    reason = (
        "ACCEPTED"
        if accepted
        else (
            "SIZE_OUT_OF_RANGE"
            if not in_range
            else "LOW_CONFIDENCE"
        )
    )

    _statistics(
        debug,
        "99_final_decision",
        {
            "Candidate count": len(candidates),
            "Best regularity": round(best_reg, 6),
            "Required regularity": cfg.min_regularity,
            "Estimated rows": rows,
            "Estimated columns": cols,
            "Dimensions in range": in_range,
            "Confidence": round(confidence, 6),
            "Required confidence": cfg.min_confidence,
            "Final result": reason,
        },
        "Grid processor final decision",
    )

    return debug
