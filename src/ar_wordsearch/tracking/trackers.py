from dataclasses import dataclass

from ar_wordsearch.core import Stage, StageContext, StageResult, param, register
from ar_wordsearch.fake import fake_grid
from ar_wordsearch.models import TrackInput, TrackingOutput


@dataclass
class LKConfig:
    max_points: int = param(200, minimum=20, maximum=500, step=10)
    window_size: int = param(21, minimum=7, maximum=51, step=2)
    min_points: int = param(30, minimum=4, maximum=200, help="Fewer tracked points than this = quality drops")
    ransac_threshold: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5,
                                    help="Max distance (px) for a point to count as an inlier")

@dataclass
class ORBConfig:
    n_features: int = param(500, minimum=100, maximum=2000, step=100)
    match_ratio: float = param(0.75, minimum=0.5, maximum=0.95, step=0.05)
    max_reprojection_error: float = param(3.0, minimum=0.5, maximum=20.0, step=0.5)


class _StubTracker(Stage[TrackInput, TrackingOutput]):
    """Follows the paper between frames and updates the homography.

    When inp.start_from is set: (re)initialize from that grid (pick features, remember them).
    Otherwise: estimate the new frame -> grid homography, outliers rejected with RANSAC.
    Set ok=False when tracking fails; quality 0..1 is what the FSM uses to leave TRACK.
    Keeps memory between frames; clear it in reset().
    """
    is_stub = True

    def reset(self) -> None:
        pass   # TODO: forget tracked points

    def process(self, inp: TrackInput, ctx: StageContext) -> StageResult[TrackingOutput]:
        # STUB: always "tracks" perfectly, at the fake grid's position.
        grid = fake_grid(inp.pre.gray.shape)
        out = TrackingOutput(ok=True, tracker_type=self.name, homography=grid.homography,
                             corners=grid.corners, quality=1.0, reprojection_error=0.0)
        return StageResult(out, metrics={"quality": 1.0} if ctx.debug else {})


@register
class LKTracker(_StubTracker):
    """Lucas-Kanade optical flow + findHomography(RANSAC)."""
    role = "tracker"
    name = "lk_flow"
    Config = LKConfig


@register
class ORBTracker(_StubTracker):
    """ORB features + matching + findHomography(RANSAC). Repetitive grids make matching hard."""
    role = "tracker"
    name = "orb"
    Config = ORBConfig