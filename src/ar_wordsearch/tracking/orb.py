
from dataclasses import dataclass

import cv2

from ar_wordsearch.core.params import param
from ar_wordsearch.core.registry import register
from ar_wordsearch.tracking.trackers import _PoseConfig, _Tracker, _TrackingFailure, _paper_mask


@dataclass
class ORBConfig(_PoseConfig):
    n_features: int = param(1000, minimum=100, maximum=2000, step=100, group="ORB")
    match_ratio: float = param(0.65, minimum=0.5, maximum=0.95, step=0.05, group="ORB")
    max_reprojection_error: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5, group="Pose",
                                          help="Maximum RMS error in frame pixels")
    min_points: int = param(12, minimum=4, maximum=200, group="RANSAC", help="Minimum inliers")
    ransac_threshold: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5, group="RANSAC",
                                    help="Inlier distance in rectified grid pixels")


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
