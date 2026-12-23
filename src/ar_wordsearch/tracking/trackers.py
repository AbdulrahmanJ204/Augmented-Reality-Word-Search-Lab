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


@dataclass
class LKConfig(_PoseConfig):
    max_points: int = param(200, minimum=20, maximum=500, step=10, group="Features")
    window_size: int = param(11, minimum=7, maximum=51, step=2, group="Flow")
    min_points: int = param(30, minimum=4, maximum=200, group="RANSAC", help="Minimum inliers")
    ransac_threshold: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5, group="RANSAC",
                                    help="Inlier distance in rectified grid pixels")
    max_reprojection_error: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5, group="Pose",
                                          help="Maximum RMS error in frame pixels")
    quality_level: float = param(0.01, minimum=0.001, maximum=0.1, step=0.001, group="Features")
    min_distance: int = param(12, minimum=2, maximum=40, group="Features")
    block_size: int = param(5, minimum=3, maximum=11, step=2, group="Features")
    tiles: int = param(4, minimum=1, maximum=8, group="Features",
                       help="Tiles per axis for balanced selection. 1 uses global Shi-Tomasi")
    refill_ratio: float = param(0.65, minimum=0.1, maximum=1.0, step=0.05, group="Features",
                                help="Replenish below this fraction of the point budget")
    max_level: int = param(2, minimum=0, maximum=5, group="Flow")
    flow_iterations: int = param(30, minimum=5, maximum=60, step=5, group="Flow")
    epsilon: float = param(0.01, minimum=0.001, maximum=0.1, step=0.001, group="Flow")
    min_eigenvalue: float = param(0.0001, minimum=0.00001, maximum=0.01, step=0.00001, group="Flow")
    max_flow_error: float = param(35.0, minimum=5.0, maximum=120.0, step=5.0, group="Flow",
                                  help="Maximum mean absolute intensity difference between patches")
    min_retained: float = param(0.4, minimum=0.1, maximum=1.0, step=0.05, group="Flow",
                                help="Fraction of previous points that must survive flow and RANSAC")
    forward_backward: bool = param(False, group="Flow")
    max_fb_error: float = param(1.5, minimum=0.25, maximum=5.0, step=0.25, group="Flow",
                                help="Maximum round-trip distance in frame pixels")
    min_axis_span: float = param(0.70, minimum=0.0, maximum=1.0, step=0.05, group="Pose",
                                 help="Check edge agreement when inliers span less of a grid axis")
    max_edge_gap: float = param(0.40, minimum=0.1, maximum=1.0, step=0.05, group="Pose",
                                help="Maximum unsupported margin as a fraction of grid width or height")
    edge_fraction: float = param(0.25, minimum=0.05, maximum=0.5, step=0.05, group="Pose",
                                 help="Fraction of the grid checked at each end of a weak axis")
    max_edge_error: float = param(6.0, minimum=1.0, maximum=20.0, step=0.5, group="Pose",
                                  help="Maximum median edge error in frame pixels, including outliers")


@dataclass
class ORBConfig(_PoseConfig):
    n_features: int = param(1000, minimum=100, maximum=2000, step=100, group="ORB")
    match_ratio: float = param(0.65, minimum=0.5, maximum=0.95, step=0.05, group="ORB")
    max_reprojection_error: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5, group="Pose",
                                          help="Maximum RMS error in frame pixels")
    min_points: int = param(12, minimum=4, maximum=200, group="RANSAC", help="Minimum inliers")
    ransac_threshold: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5, group="RANSAC",
                                    help="Inlier distance in rectified grid pixels")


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


@register
class LKTracker(_Tracker):
    """Follow Shi-Tomasi points, retaining their original rectified positions."""
    name = "lk_flow"
    Config = LKConfig

    def reset(self):
        super().reset()
        self._previous = None
        self._points = None
        self._feature_count = 0

    def _features(self, gray, corners, existing):
        cfg = self.config
        budget = cfg.max_points - len(existing)
        # Restrict the detector to the bounding box plus its filter support.
        pad = cfg.block_size
        x, y, w, h = cv2.boundingRect(corners)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        roi = gray[y0:y + h + pad, x0:x + w + pad]
        origin = np.float32([x0, y0])
        mask = _paper_mask(roi.shape, corners - origin)
        for point in existing:
            cv2.circle(mask, tuple(np.rint(point - origin).astype(int)), cfg.min_distance, 0, -1)

        # A single detector pass returns candidates in decreasing strength.
        # With tiles, take the best from each, then the second best, etc.
        candidates = cv2.goodFeaturesToTrack(
            roi, budget if cfg.tiles == 1 else 0, cfg.quality_level, cfg.min_distance,
            mask=mask, blockSize=cfg.block_size, useHarrisDetector=False)
        if candidates is None:
            return np.empty((0, 2), np.float32)
        points = candidates.reshape(-1, 2) + origin
        if len(points) <= budget:
            return points
        low = corners.min(axis=0)
        size = corners.max(axis=0) - low
        tiles = np.clip(((points - low) * cfg.tiles / size).astype(int), 0, cfg.tiles - 1)
        counts = np.zeros((cfg.tiles, cfg.tiles), int)
        ranks = np.empty(len(points), int)
        for i, (x, y) in enumerate(tiles):
            ranks[i] = counts[y, x]
            counts[y, x] += 1
        return points[np.argsort(ranks, kind="stable")[:budget]]

    def _initialize(self, gray, corners):
        points = self._features(gray, corners, ())
        if len(points) < self.config.min_points:
            raise _TrackingFailure("Too few Shi-Tomasi points")
        return points

    def _flow(self, src, dst, points):
        cfg = self.config
        moved, status, errors = cv2.calcOpticalFlowPyrLK(
            src, dst, points, None, winSize=(cfg.window_size, cfg.window_size),
            maxLevel=cfg.max_level, minEigThreshold=cfg.min_eigenvalue,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, cfg.flow_iterations, cfg.epsilon))
        if moved is None or status is None or errors is None:
            raise _TrackingFailure("Optical flow failed")
        valid = status.ravel().astype(bool)
        valid &= np.isfinite(moved).all(axis=1) & np.isfinite(errors.ravel())
        valid &= (moved >= 0).all(axis=1) & (moved < dst.shape[::-1]).all(axis=1)
        valid &= errors.ravel() <= cfg.max_flow_error
        return moved, valid

    def _match(self, gray):
        moved, valid = self._flow(self._previous, gray, self._points)
        if self.config.forward_backward and valid.sum() >= self.config.min_points:
            back, good = self._flow(gray, self._previous, moved[valid])
            distance = np.linalg.norm(back - self._points[valid], axis=1)
            valid[valid] = good & (distance <= self.config.max_fb_error)
        return moved[valid], self._grid_points[valid]

    def _check_support(self, points, grid_points, inliers, inverse, metrics):
        cfg = self.config
        # A few repetitive letters can agree on a false pose after a scene cut.
        metrics["retained"] = int(inliers.sum()) / len(self._points)
        if metrics["retained"] < cfg.min_retained:
            raise _TrackingFailure("Too many features lost")

        # A wide central strip can have a large hull while leaving the corners
        # extrapolated. Measure support along the paper's axes, even when rotated.
        position = (grid_points - self._reference.min(axis=0)) / np.ptp(self._reference, axis=0)
        support = position[inliers]
        low, high = support.min(axis=0), support.max(axis=0)
        span = high - low
        gap = float(np.maximum(low, 1 - high).max())
        metrics.update(span_x=float(span[0]), span_y=float(span[1]), edge_gap=gap)
        if gap > cfg.max_edge_gap:
            raise _TrackingFailure("Grid edge too far from inliers")

        for axis in np.flatnonzero(span < cfg.min_axis_span):
            coord = position[:, axis]
            for edge in (coord < cfg.edge_fraction, coord > 1 - cfg.edge_fraction):
                # Missing tracks can mean occlusion. Require a full set of
                # observations contradicting the fit, including RANSAC rejects.
                if edge.sum() < cfg.min_points:
                    continue
                residual = _project(grid_points[edge], inverse) - points[edge]
                error = float(np.median(np.linalg.norm(residual, axis=1)))
                metrics["max_edge_median_px"] = max(metrics.get("max_edge_median_px", 0.0), error)
                if error > cfg.max_edge_error:
                    raise _TrackingFailure("Grid edge disagrees with pose")

    def _save(self, gray, points, grid_points, corners, H, metrics):
        cfg = self.config
        metrics["replenished"] = 0
        # A distant grid can support fewer features. Base the next refill on
        # what we could actually find, so a sparse still frame isn't rescanned.
        refill = len(points) < min(cfg.max_points, self._feature_count) * cfg.refill_ratio
        if refill:
            extra = self._features(gray, corners, points)
            if len(extra):
                grid_points = np.concatenate((grid_points, _project(extra, H)))
                points = np.concatenate((points, extra))
                metrics["replenished"] = len(extra)
        if self._previous is None or refill:
            self._feature_count = len(points)
        self._previous = gray
        self._points = points
        self._grid_points = grid_points


@register
class ORBTracker(_Tracker):
    """Match against the starting sheet so descriptors never drift onto an occluder."""
    name = "orb"
    Config = ORBConfig

    def reset(self):
        super().reset()
        self._descriptors = None

    def _detect(self, gray, mask=None):
        orb = cv2.ORB_create(nfeatures=self.config.n_features)
        keys, descriptors = orb.detectAndCompute(gray, mask)
        if descriptors is None or len(keys) < self.config.min_points:
            raise _TrackingFailure("Too few ORB features")
        return cv2.KeyPoint_convert(keys), descriptors

    def _initialize(self, gray, corners):
        points, self._descriptors = self._detect(gray, _paper_mask(gray.shape, corners))
        return points

    def _save(self, gray, points, grid_points, corners, H, metrics):
        if self._grid_points is None:
            self._grid_points = grid_points

    def _match(self, gray):
        points, descriptors = self._detect(gray)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        def unique_matches(src, dst):
            pairs = matcher.knnMatch(src, dst, k=2)
            return {a.queryIdx: a.trainIdx for a, b in pairs
                    if a.distance < self.config.match_ratio * b.distance}

        # Repeated letters are ambiguous. Require a clear winner in both directions.
        forward = unique_matches(self._descriptors, descriptors)
        reverse = unique_matches(descriptors, self._descriptors)
        indices = [i for i, j in forward.items() if reverse.get(j) == i]
        return points[[forward[i] for i in indices]], self._grid_points[indices]
