import time
from collections import deque
from statistics import median

import numpy as np

from ar_wordsearch.core import Stage, StageContext
from ar_wordsearch.models import (
    Frame, GridOutput, PuzzleDefinition, RecognitionOutput, RenderInput, SolverInput, State, TrackInput,
)
from ar_wordsearch.utils.perspective import rotate_grid, warp_to_grid
from .config import ControllerConfig
from .report import FrameReport
from .voting import combine_readings


def corner_shift(a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance (pixels) any corner moved."""
    return float(np.linalg.norm(a - b, axis=1).max())


class Pipeline:
    """Runs the stages for one frame according to the current state. Owns all state transitions.

    Stages never call each other and know nothing about states. They only see their own input.
    """

    def __init__(
        self,
        stages: dict[str, Stage],
        puzzle: PuzzleDefinition,
        config: ControllerConfig | None = None,
    ):
        self.stages = stages
        self.puzzle = puzzle
        self.config = config or ControllerConfig()
        self._durations: deque[float] = deque(maxlen=30)
        self._selected_paths: dict[str, int] = {}
        self.reset()

    # ----- control -----

    def reset(self) -> None:
        """Back to SEARCH with no memory. Called on Reset, source change, new puzzle."""
        for stage in self.stages.values():
            stage.reset()
        self._durations.clear()
        self.state = State.SEARCH
        self._clear_memory()

    def force_state(self, state: State) -> None:
        """For the Lab: jump to a state to test a stage in it. Memory is cleared."""
        self._clear_memory()
        self.state = state

    def _clear_memory(self) -> None:
        self._grid: GridOutput | None = None
        self._solution = None
        self._homography = None
        self._rotation: int | None = None
        self._history = []
        self._letters: RecognitionOutput | None = None
        self._stable_count = 0
        self._bad_count = 0
        self._track_frames = 0
        self._tracker_started = False
        self._selected_paths.clear()

    @property
    def fps(self) -> float:
        return 1000.0 / median(self._durations) if self._durations else 0.0

    @property
    def solution(self):
        """Current solution, retained while the grid is being tracked."""
        return self._solution

    @property
    def selected_paths(self) -> dict[str, int]:
        """A copy of the user's selected path indices, keyed by word."""
        return dict(self._selected_paths)

    def select_path(self, word: str, path_index: int) -> None:
        """Select an occurrence for a word in the current or next solution."""
        if path_index < 0:
            return
        self._selected_paths[word] = path_index
        if self._solution is not None:
            for match in self._solution.matches:
                if match.word == word and match.paths:
                    match.selected_path = min(path_index, len(match.paths) - 1)
                    break

    def _apply_path_selections(self) -> None:
        if self._solution is None:
            return
        for match in self._solution.matches:
            if not match.paths:
                continue
            index = self._selected_paths.get(match.word, 0)
            match.selected_path = max(0, min(index, len(match.paths) - 1))

    # ----- one frame -----

    def process_frame(self, frame: Frame, ctx: StageContext | None = None) -> FrameReport:
        ctx = ctx or StageContext()
        start = time.perf_counter()
        results: dict = {}

        pre = self._run("preprocess", frame, ctx, results)
        handlers = {
            State.SEARCH: self._search,
            State.LOCK: self._lock,
            State.READ: self._read,
            State.TRACK: self._track,
            State.LOST: self._lost,
        }
        handlers[self.state](pre, ctx, results)
        # Reapply user-selected alternatives to the current solution before
        # rendering each frame. The solver itself remains unchanged.
        self._apply_path_selections()

        self._run(
            "render",
            RenderInput(
                frame, self._homography, self._grid, self._solution,
                self.state.value, self.fps,
            ),
            ctx,
            results,
        )
        total = (time.perf_counter() - start) * 1000
        self._durations.append(total)
        return FrameReport(frame, self.state, results, self.fps, total)

    def _run(self, role, inp, ctx, results):
        result = self.stages[role].run(inp, ctx)
        results[role] = result
        return result.output

    # ----- states -----

    def _search(self, pre, ctx, results):
        grid = self._run("grid", pre, ctx, results)
        if grid.found:
            self._grid = grid
            self._stable_count = 1
            self.state = State.LOCK

    def _lock(self, pre, ctx, results):
        grid = self._run("grid", pre, ctx, results)
        if not grid.found:
            self._clear_memory()
            self.state = State.SEARCH
            return
        steady = corner_shift(self._grid.corners, grid.corners) <= self.config.lock_tolerance_px
        self._stable_count = self._stable_count + 1 if steady else 1
        self._grid = grid
        if self._stable_count >= self.config.lock_frames:
            self._history = []
            self.state = State.READ

    def _read(self, pre, ctx, results):
        grid = self._run("grid", pre, ctx, results)
        if not grid.found:
            self._count_bad_frame()
            return
        self._bad_count = 0
        if not pre.is_stable:  # blurry or moving: do not read this frame
            return
        grid = self._orient(grid, ctx)
        self._grid = grid
        self._history.append(self._run("reader", grid, ctx, results))
        if len(self._history) < self.config.vote_frames:
            return
        letters = combine_readings(self._history)
        self._letters = letters
        self._solution = self._run("solver", SolverInput(letters, self.puzzle), ctx, results)
        self._apply_path_selections()
        self._homography = grid.homography
        self._tracker_started = False
        self.state = State.TRACK

    def _track(self, pre, ctx, results):
        start_from = None if self._tracker_started else self._grid
        track = self._run("tracker", TrackInput(pre, start_from), ctx, results)
        self._tracker_started = True
        cfg = self.config
        bad = (
            not track.ok
            or track.homography is None
            or track.quality < cfg.min_track_quality
            or track.reprojection_error > cfg.max_reprojection_error
        )
        if bad:
            self._count_bad_frame()  # keep drawing with the last good homography meanwhile
        else:
            self._bad_count = 0
            if track.homography is not None:
                self._homography = track.homography
            self._track_frames = min(self._track_frames + 1, cfg.recheck_interval_frames)
            if (
                self._track_frames >= cfg.recheck_interval_frames
                and pre.is_stable
                and self._grid is not None
                and self._letters is not None
                and self._homography is not None
            ):
                self._track_frames = 0
                if self._paper_content_changed(pre, ctx):
                    self._clear_memory()
                    self.state = State.SEARCH

    def _paper_content_changed(self, pre, ctx) -> bool:
        """Re-read a sparse set of cells using the tracked pose, without running grid detection."""
        grid = self._grid
        baseline = self._letters
        if grid is None or baseline is None or self._homography is None:
            return False
        if grid.rows <= 0 or grid.cols <= 0 or grid.cell_size <= 0:
            raise ValueError("Cannot re-read cells from a grid with invalid dimensions")

        cell_size = grid.cell_size
        warped = warp_to_grid(
            pre.gray,
            self._homography,
            grid.cols * cell_size,
            grid.rows * cell_size,
        )
        sample_count = min(self.config.recheck_cells, grid.rows * grid.cols)
        flat_indices = np.linspace(
            0, grid.rows * grid.cols - 1, num=sample_count, dtype=int
        )
        cells = [(int(index) // grid.cols, int(index) % grid.cols) for index in flat_indices]
        sample_image = np.concatenate(
            [
                warped[row * cell_size:(row + 1) * cell_size,
                       col * cell_size:(col + 1) * cell_size]
                for row, col in cells
            ],
            axis=1,
        )
        sample_grid = GridOutput(
            found=True,
            warped=sample_image,
            rows=1,
            cols=len(cells),
            cell_size=cell_size,
        )
        current = self.stages["reader"].run(sample_grid, ctx).output
        if len(current.cells) != 1 or len(current.cells[0]) != len(cells):
            raise ValueError("Reader returned an invalid result for sampled grid cells")

        compared = 0
        mismatches = 0
        for (row, col), reading in zip(cells, current.cells[0]):
            original = baseline.cells[row][col]
            if not original.candidates or not reading.candidates:
                continue
            compared += 1
            if original.letter != reading.letter:
                mismatches += 1

        return compared > 0 and mismatches / compared >= self.config.recheck_mismatch_ratio

    def _lost(self, pre, ctx, results):
        for stage in self.stages.values():
            stage.reset()
        self._clear_memory()
        self.state = State.SEARCH

    def _count_bad_frame(self):
        self._bad_count += 1
        if self._bad_count >= self.config.max_bad_frames:
            self.state = State.LOST

    # ----- orientation -----

    def _orient(self, grid: GridOutput, ctx) -> GridOutput:
        """Rotate the grid into reading orientation. Decided once per paper, by words found."""
        if not self.config.try_rotations:
            return grid
        if self._rotation is None:
            self._rotation = max(
                range(4),
                key=lambda k: self._words_found(rotate_grid(grid, k), ctx),
            )
        return rotate_grid(grid, self._rotation)

    def _words_found(self, grid: GridOutput, ctx) -> int:
        letters = self.stages["reader"].run(grid, ctx).output
        solution = self.stages["solver"].run(SolverInput(letters, self.puzzle), ctx).output
        return sum(m.status == "found" for m in solution.matches)
