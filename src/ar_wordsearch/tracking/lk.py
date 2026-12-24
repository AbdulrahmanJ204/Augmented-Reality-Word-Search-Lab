
from dataclasses import dataclass

import cv2
import numpy as np

from ar_wordsearch.core import param, register
from ar_wordsearch.tracking.trackers import _PoseConfig, _Tracker, _TrackingFailure, _paper_mask, _project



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