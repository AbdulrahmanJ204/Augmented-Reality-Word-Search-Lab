from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.models import GridOutput, TrackInput, TrackingOutput


@dataclass(kw_only=True)
class _PoseConfig:
    min_inlier_ratio: float = param(0.5, minimum=0.1, maximum=1.0, step=0.05, group="RANSAC")
    min_coverage: float = param(0.2, minimum=0.05, maximum=0.8, step=0.05, group="Pose",
                                help="Minimum fraction of grid area spanned by the inliers")
    min_area: int = param(2500, minimum=100, maximum=50000, step=100, group="Pose",
                          help="Minimum projected grid area in square frame pixels")
    min_visible: float = param(0.5, minimum=0.1, maximum=1.0, step=0.05, group="Pose")
    max_area_change: float = param(2.0, minimum=1.1, maximum=5.0, step=0.1, group="Pose",
                                   help="Maximum area ratio in either direction between valid poses")
    max_iterations: int = param(1000, minimum=100, maximum=5000, step=100, group="RANSAC")
    confidence: float = param(0.995, minimum=0.9, maximum=0.999, step=0.001, group="RANSAC")



class _TrackingFailure(Exception):
    """Insufficient evidence for a pose in this frame."""


def _project(points, matrix):
    # A sign change means the polygon crosses the projective horizon.
    depths = points @ matrix[2, :2] + matrix[2, 2]
    if not (np.all(depths > 0) or np.all(depths < 0)):
        raise _TrackingFailure("Invalid projection")
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    if not np.isfinite(projected).all():
        raise _TrackingFailure("Non-finite projection")
    return projected


def _paper_mask(shape, corners):
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    return mask


def _check_geometry(corners, shape, previous_area, cfg):
    area = cv2.contourArea(corners, oriented=True)
    if not cv2.isContourConvex(corners) or not np.isfinite(area) or area < cfg.min_area:
        raise _TrackingFailure("Degenerate or flipped grid")
    if previous_area and not 1 / cfg.max_area_change <= area / previous_area <= cfg.max_area_change:
        raise _TrackingFailure("Implausible area change")
    h, w = shape
    frame = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    visible, _ = cv2.intersectConvexConvex(corners, frame)
    if not np.isfinite(visible) or visible < cfg.min_visible * area:
        raise _TrackingFailure("Grid outside frame")
    return area


def _seed(grid: GridOutput):
    dimensions = (grid.cols, grid.rows, grid.cell_size)
    if not grid.found or not all(isinstance(n, (int, np.integer)) and n > 0 for n in dimensions):
        raise _TrackingFailure("Missing grid")
    try:
        H = np.array(grid.homography, dtype=np.float64, copy=True)
        corners = np.array(grid.corners, dtype=np.float32, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise _TrackingFailure("Invalid grid arrays") from exc
    if (H.shape != (3, 3) or corners.shape != (4, 2)
            or not np.isfinite(H).all() or not np.isfinite(corners).all()):
        raise _TrackingFailure("Invalid grid")
    # Keep the detector's exact endpoints (size or last pixel) and physical corner order.
    reference = _project(corners, H)
    w, h = grid.cols * grid.cell_size, grid.rows * grid.cell_size
    expected = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    first = np.linalg.norm(expected - reference[0], axis=1).argmin()
    if not np.allclose(reference, np.roll(expected, -first, axis=0), atol=1.0):
        raise _TrackingFailure("Inconsistent grid coordinates")
    return H, reference


class _Tracker(Stage[TrackInput, TrackingOutput]):
    role = "tracker"

    def __init__(self, config=None):
        super().__init__(config)
        self.reset()

    def reset(self):
        self._reference = None
        self._grid_points = None
        self._shape = None
        self._area = None

    def process(self, inp: TrackInput, ctx: StageContext) -> StageResult[TrackingOutput]:
        starting = inp.start_from is not None
        if starting:
            self.reset()
        gray = getattr(inp.pre, "gray", None)
        valid = isinstance(gray, np.ndarray) and gray.ndim == 2 and gray.dtype == np.uint8 and gray.size > 0
        metrics = {}
        points = inliers = None
        reason = ""
        try:
            if not valid or (not starting and self._shape != gray.shape):
                raise _TrackingFailure("Invalid frame or no starting grid")
            if starting:
                H, reference = _seed(inp.start_from)
                corners = _project(reference, np.linalg.inv(H))
                area = _check_geometry(corners, gray.shape, None, self.config)
                points = self._initialize(gray, corners)
                grid_points = _project(points, H)
                inliers = np.ones(len(points), bool)
                error = 0.0  # Initial pose supplied by the detector, no motion fit yet.
            else:
                reference = self._reference
                points, grid_points = self._match(gray)
                metrics["tracked"] = len(points)
                H, inliers = self._fit(points, grid_points)
                inverse = np.linalg.inv(H)
                corners = _project(reference, inverse)
                area = _check_geometry(corners, gray.shape, self._area, self.config)
                residual = _project(grid_points[inliers], inverse) - points[inliers]
                error = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))

            quality = self._quality(grid_points, reference, inliers, error, metrics)
            if not starting:
                self._check_support(points, grid_points, inliers, inverse, metrics)
            # Commit only a verified observation. A transient failure leaves the
            # last good reference available until the controller calls reset().
            self._save(gray, points[inliers], grid_points[inliers], corners, H, metrics)
            self._reference = reference
            self._shape = gray.shape
            self._area = area
            out = TrackingOutput(True, self.name, H, corners, quality, error)
        except (_TrackingFailure, cv2.error, np.linalg.LinAlgError) as exc:
            if starting:
                self.reset()
            reason = str(exc)
            out = TrackingOutput(False, self.name, reprojection_error=float("inf"))

        if not ctx.debug:
            return StageResult(out)
        return self._debug(gray if valid else None, out, points, inliers, metrics, reason)

    def _debug(self, gray, out, points, inliers, metrics, reason):
        metrics["quality"] = out.quality
        images = {}
        if gray is not None:
            view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if points is not None:
                for i, point in enumerate(points):
                    color = (0, 200, 0) if inliers is not None and inliers[i] else (0, 0, 255)
                    cv2.circle(view, tuple(np.rint(point).astype(int)), 3, color, -1)
            if out.ok:
                cv2.polylines(view, [np.rint(out.corners).astype(np.int32)], True, (255, 160, 0), 2)
            cv2.putText(view, reason or f"{self.name}  quality {out.quality:.2f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 170, 255), 2)
            images["tracking"] = view
        return StageResult(out, images, metrics)

    def _fit(self, points, grid_points):
        cfg = self.config
        if len(points) < max(4, cfg.min_points):
            raise _TrackingFailure("Too few correspondences")
        # RANSAC measures distance in the destination (grid). Report the
        # inverse projection's RMS in camera pixels separately.
        H, mask = cv2.findHomography(points, grid_points, cv2.RANSAC, cfg.ransac_threshold,
                                     maxIters=cfg.max_iterations, confidence=cfg.confidence)
        if H is None or mask is None or not np.isfinite(H).all() or not mask.any():
            raise _TrackingFailure("No valid homography")
        return H, mask.ravel().astype(bool)

    def _quality(self, grid_points, reference, inliers, error, metrics):
        cfg = self.config
        count = int(inliers.sum())
        ratio = count / len(inliers)
        coverage = cv2.contourArea(cv2.convexHull(grid_points[inliers])) / cv2.contourArea(reference)
        metrics.update(points=len(inliers), inliers=count, inlier_ratio=ratio,
                       coverage=coverage, reprojection_error=error)
        if count < cfg.min_points or ratio < cfg.min_inlier_ratio:
            raise _TrackingFailure("Insufficient consensus")
        if coverage < cfg.min_coverage:
            raise _TrackingFailure("Features too localized")
        if not np.isfinite(error) or error > cfg.max_reprojection_error:
            raise _TrackingFailure("Large reprojection error")
        # Weakest evidence wins. At the minimum count/coverage or maximum
        # RMS error the corresponding score is 0.5. Twice the minimum support
        # gives full credit. Consensus is already a fraction in [0, 1].
        return min(ratio, count / (2 * cfg.min_points), coverage / (2 * cfg.min_coverage),
                   1 / (1 + (error / cfg.max_reprojection_error) ** 2))

    def _check_support(self, points, grid_points, inliers, inverse, metrics):
        """Optional checks specific to the source of the correspondences."""





