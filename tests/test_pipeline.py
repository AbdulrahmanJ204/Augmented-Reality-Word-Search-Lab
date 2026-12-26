import numpy as np

from ar_wordsearch.controller.config import ControllerConfig
from ar_wordsearch.controller.pipeline import Pipeline
from ar_wordsearch.core import StageResult
from ar_wordsearch.models import (
    CellReading,
    Frame,
    GridOutput,
    PreprocessOutput,
    PuzzleDefinition,
    RecognitionOutput,
    SolverOutput,
    State,
    TrackingOutput,
    WordMatch,
)


class FakeStage:
    def __init__(self, function):
        self.function = function
        self.calls = 0

    def run(self, inp, ctx):
        self.calls += 1
        return StageResult(self.function(inp))

    def reset(self):
        pass


def make_preprocessed(stable=True):
    gray = np.full((32, 32), 255, np.uint8)
    return PreprocessOutput(
        gray=gray,
        binary=np.zeros_like(gray),
        small_gray=gray,
        small_binary=np.zeros_like(gray),
        scale=1.0,
        motion_score=0.0,
        sharpness=100.0,
        is_stable=stable,
    )


def make_grid():
    return GridOutput(
        found=True,
        corners=np.float32([[0, 0], [32, 0], [32, 32], [0, 32]]),
        homography=np.eye(3),
        warped=np.full((16, 16), 255, np.uint8),
        rows=1,
        cols=1,
        cell_size=16,
        confidence=1.0,
    )


def make_pipeline(stable=True, tracker_ok=False):
    grid = make_grid()
    stages = {
        "preprocess": FakeStage(lambda _: make_preprocessed(stable)),
        "grid": FakeStage(lambda _: grid),
        "reader": FakeStage(
            lambda _: RecognitionOutput([[CellReading([("A", 0.9)])]])
        ),
        "solver": FakeStage(
            lambda _: SolverOutput(
                [WordMatch("A", "found", [[(0, 0)]])], "exact"
            )
        ),
        "tracker": FakeStage(
            lambda _: TrackingOutput(
                ok=tracker_ok,
                tracker_type="test",
                homography=np.eye(3) if tracker_ok else None,
                quality=1.0 if tracker_ok else 0.0,
                reprojection_error=0.0 if tracker_ok else float("inf"),
            )
        ),
        "render": FakeStage(lambda _: None),
    }
    config = ControllerConfig(
        lock_frames=1,
        vote_frames=2,
        max_bad_frames=1,
        try_rotations=False,
    )
    pipeline = Pipeline(stages, PuzzleDefinition("fsm-test", ["A"]), config)
    return pipeline, stages, grid


def frame(index):
    return Frame(np.zeros((32, 32, 3), np.uint8), index, index / 30)


def test_pipeline_locks_reads_multiple_frames_then_tracks():
    pipeline, stages, _ = make_pipeline()

    states = [
        pipeline.process_frame(frame(index)).state
        for index in range(4)
    ]

    assert states == [State.LOCK, State.READ, State.READ, State.TRACK]
    assert stages["reader"].calls == 2
    assert stages["solver"].calls == 1
    assert pipeline.solution.matches[0].word == "A"


def test_pipeline_does_not_read_an_unstable_frame():
    pipeline, stages, grid = make_pipeline(stable=False)
    pipeline.state = State.READ
    pipeline._grid = grid

    report = pipeline.process_frame(frame(0))

    assert report.state == State.READ
    assert stages["reader"].calls == 0
    assert stages["solver"].calls == 0


def test_pipeline_returns_to_search_after_tracker_loss():
    pipeline, _, grid = make_pipeline(tracker_ok=False)
    pipeline.state = State.TRACK
    pipeline._grid = grid

    lost = pipeline.process_frame(frame(0))
    searching = pipeline.process_frame(frame(1))

    assert lost.state == State.LOST
    assert searching.state == State.SEARCH
