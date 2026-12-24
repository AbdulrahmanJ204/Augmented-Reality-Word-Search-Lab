"""The engine: one background thread that owns the source and runs every pipeline.

The window never touches the camera or runs an algorithm, so moving or resizing it can never stall
the processing (and processing never freezes the window). The window sends commands with post() and
reads results with `latest` and `events`.
"""
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ar_wordsearch import testbench

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.core import StageContext
from ar_wordsearch.evaluation import ConfusionMatrix
from ar_wordsearch.input_source import open_source
from ar_wordsearch.input_source.camera import list_cameras
from ar_wordsearch.models import Frame, RenderInput, SolverInput, State, TrackInput

ROLES = ["preprocess", "grid", "reader", "solver", "tracker", "render"]   # pipeline order


class Slot:
    """One pipeline in the comparison (A, B, ...), plus what the window remembers about it."""

    def __init__(self, name: str, pipeline: Pipeline):
        self.name = name
        self.pipeline = pipeline
        self.confusion = ConfusionMatrix()
        self.single: ConfusionMatrix | None = None
        self.words = ""                       # "5/8" found, from the latest solver result


@dataclass
class SlotResult:
    results: dict                             # role -> StageResult
    state: State | None = None
    fps: float = 0.0
    total_ms: float = 0.0
    error: str | None = None
    note: str = ""                            # test mode score
    solution: object | None = None            # current solution, including while tracking


@dataclass
class Bundle:
    mode: str                                 # "live" (full pipeline) or "inspect" (one frame up to a stage)
    frame: Frame
    slots: dict[str, SlotResult] = field(default_factory=dict)
    debug: bool = False


def inspect_pipeline(stages: dict, puzzle, frame: Frame, role: str,
                     selected_paths: dict[str, int] | None = None) -> dict:
    """One frame through fresh copies of the stages, up to `role`. Does not disturb the live pipeline."""
    ctx = StageContext(debug=True)
    for stage in stages.values():
        stage.reset()                         # a single frame has no "previous frame"
    results: dict = {}

    def run(name, inp):
        results[name] = stages[name].run(inp, ctx)
        return results[name].output

    if role not in ROLES:
        return results
    pre = run("preprocess", frame)
    if role == "preprocess":
        return results
    grid = run("grid", pre)
    if role == "grid" or not grid.found:
        return results
    letters = run("reader", grid)
    if role == "reader":
        return results
    solution = run("solver", SolverInput(letters, puzzle))
    for match in solution.matches:
        paths = getattr(match, "paths", []) or []
        if paths:
            index = (selected_paths or {}).get(match.word, 0)
            match.selected_path = max(0, min(index, len(paths) - 1))
    if role == "solver":
        return results
    track = run("tracker", TrackInput(pre, start_from=grid))
    if role == "tracker":
        return results
    homography = track.homography if track.ok else grid.homography
    run("render", RenderInput(frame, homography, grid, solution, "INSPECT", 0.0))
    return results


class Engine(threading.Thread):
    def __init__(self, slots: list[Slot]):
        super().__init__(daemon=True)
        self.slots = slots                    # shared with the window, which only appends/removes
        self.events: queue.Queue = queue.Queue()      # ("source", info) ("status", text) ("error", text) ...
        self.latest: Bundle | None = None
        self.latest_id = 0
        self.debug = False                    # set by the window
        self.record = False
        self.test: str | None = None          # test mode: the stage tested alone
        self._test_started: set = set()
        self.role = ROLES[0]                  # the stage being inspected while paused
        self.playing = False
        self.source = None
        self.frame: Frame | None = None
        self._commands: queue.Queue = queue.Queue()
        self._wake = threading.Event()
        self._inspect_pending = False
        self._stop_flag = False
        self._writer = None
        self._period = 0.0                    # seconds per frame when playing a video file
        self._inspect_cache: dict = {}        # slot name -> (key, fresh stages)

    # ----- called from the window (thread-safe) -----

    def post(self, function, *args) -> None:
        self._commands.put((function, args))
        self._wake.set()

    def request_inspect(self) -> None:
        self._inspect_pending = True
        self._wake.set()

    def shutdown(self) -> None:
        self._stop_flag = True
        self._wake.set()

    # ----- the thread -----

    def run(self) -> None:
        while not self._stop_flag:
            self._drain()
            if self.playing and self.source is not None:
                self._live_step()
            else:
                self._wake.wait(0.05)
                self._wake.clear()
                if self._inspect_pending and not self.playing:
                    self._inspect_pending = False
                    self._inspect()
        self._close_writer()
        self._release()

    def _drain(self) -> None:
        while True:
            try:
                function, args = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                function(*args)
            except Exception:
                self.events.put(("error", traceback.format_exc()))

    # ----- commands (run on the engine thread; the window uses post()) -----

    def open(self, spec: str, width: int) -> None:
        self.set_playing(False)
        self._release()
        try:
            self.source = open_source(spec, width)
        except Exception as error:
            self.events.put(("source", None))
            self.events.put(("status", f"Cannot open source: {error}"))
            return
        info = self.source.info()
        self._period = 1.0 / info.fps if info.kind == "video" and info.fps else 0.0
        for slot in list(self.slots):
            slot.pipeline.reset()
            config = slot.pipeline.stages["preprocess"].config
            if hasattr(config, "check_motion"):          # photos of a folder are independent: no motion check
                config.check_motion = info.kind != "folder"
        self.events.put(("source", info))
        self.frame = self.source.read()
        if self.frame is None:
            self.events.put(("status", "Could not read a frame from this source."))
        elif info.kind == "camera":                      # a camera is only useful live
            self.set_playing(True)
        else:
            self._inspect_pending = True

    def scan(self, backend: str) -> None:
        self.set_playing(False)
        self._release()
        self.events.put(("source", None))
        self.events.put(("status", "Scanning cameras..."))
        self.events.put(("cameras", list_cameras(backend=backend)))

    def set_playing(self, flag: bool) -> None:
        if flag and self.source is None:
            self.events.put(("status", "Open a source first."))
            flag = False
        self.playing = flag
        if not flag:
            self._close_writer()
        self.events.put(("playing", flag))

    def step(self) -> None:
        self.set_playing(False)
        if self.source is None:
            return
        frame = self.source.read()
        if frame is None:
            self.events.put(("status", "End of source."))
            return
        self.frame = frame
        self._publish("live", frame)

    def browse(self, delta: int) -> None:
        if self.source is None or self.source.info().kind == "camera":
            return
        self.set_playing(False)
        target = (self.frame.frame_id if self.frame else -1) + delta
        length = self.source.info().length
        if target < 0 or (length and target >= length):
            return
        self.source.seek(target)
        self.frame = self.source.read()
        self._inspect_pending = True

    def reset(self) -> None:
        self.set_playing(False)
        for slot in list(self.slots):
            slot.pipeline.reset()
        if self.source is not None:
            self.source.reset()
            self.frame = self.source.read()
            self._inspect_pending = True
        self.events.put(("reset", None))

    def force(self, state: State) -> None:
        for slot in list(self.slots):
            slot.pipeline.force_state(state)

    def set_test(self, role: str | None) -> None:
        self.set_playing(False)
        self.test = role
        self._test_started.clear()
        for slot in list(self.slots):
            slot.pipeline.reset()
        if role is None:
            if isinstance(self.source, testbench.SampleSource):
                self._release()
                self.frame = self.latest = None
                self.events.put(("source", None))
            else:
                self._inspect_pending = True
            return
        self._release()
        self.source = testbench.SampleSource()
        self._period = 1 / 15
        self.events.put(("source", self.source.info()))
        self.frame = self.source.read()
        self._inspect_pending = True

    def select_path(self, slot_name: str, word: str, path_index: int) -> None:
        """Select one occurrence for a word; called through post() on the engine thread."""
        slot = next((item for item in self.slots if item.name == slot_name), None)
        if slot is None:
            return
        slot.pipeline.select_path(word, path_index)
        if not self.playing and self.frame is not None:
            self._inspect_pending = True
            self._wake.set()

    # ----- work -----

    def _live_step(self) -> None:
        started = time.perf_counter()
        frame = self.source.read()
        if frame is None:
            kind = self.source.info().kind
            self.set_playing(False)
            self.events.put(("status", "Camera stopped giving frames." if kind == "camera" else "End of source."))
            return
        self._write(frame)
        self.frame = frame
        self._publish("live", frame)
        if self._period:                                    # play a video at its own speed
            time.sleep(max(0.0, self._period - (time.perf_counter() - started)))

    def _inspect(self) -> None:
        if self.frame is not None:
            self._publish("inspect", self.frame)

    def _fresh_stages(self, slot: Slot) -> dict:
        """Stages for inspecting: same implementations and the SAME config objects, but their own memory."""
        stages = slot.pipeline.stages
        key = tuple((role, stage.name, id(stage.config)) for role, stage in stages.items())
        cached = self._inspect_cache.get(slot.name)
        if cached is None or cached[0] != key:
            fresh = build_stages({r: s.name for r, s in stages.items()}, {r: s.config for r, s in stages.items()})
            cached = self._inspect_cache[slot.name] = (key, fresh)
        return cached[1]

    def _publish(self, mode: str, frame: Frame) -> None:
        debug = self.debug or mode == "inspect"
        ctx = StageContext(debug=debug)
        out: dict[str, SlotResult] = {}
        failed = False
        if self.test:
            mode = "test"
        for slot in list(self.slots):
            try:
                if self.test:
                    sample = isinstance(self.source, testbench.SampleSource)
                    results, note = testbench.run(
                        self.test,
                        slot.pipeline.stages,
                        frame,
                        sample,
                        self._test_started,
                        slot.pipeline.selected_paths,
                    )
                    total = sum(r.timing_ms for r in results.values())
                    solver_result = results.get("solver")
                    solution = solver_result.output if solver_result is not None else None
                    out[slot.name] = SlotResult(
                        results, None, 0.0, total, note=note, solution=solution
                    )
                elif mode == "live":
                    report = slot.pipeline.process_frame(frame, ctx)
                    out[slot.name] = SlotResult(
                        report.results, report.state, report.fps, report.total_ms,
                        solution=slot.pipeline.solution,
                    )
                else:
                    results = inspect_pipeline(
                        self._fresh_stages(slot), slot.pipeline.puzzle, frame, self.role,
                        slot.pipeline.selected_paths,
                    )
                    total = sum(r.timing_ms for r in results.values())
                    solver_result = results.get("solver")
                    solution = solver_result.output if solver_result is not None else None
                    out[slot.name] = SlotResult(
                        results, None, 0.0, total, solution=solution
                    )
            except Exception:
                out[slot.name] = SlotResult({}, error=traceback.format_exc())
                failed = True
        self.latest = Bundle(mode, frame, out, debug)
        self.latest_id += 1
        if failed:
            self.set_playing(False)

    # ----- source and recording -----

    def _release(self) -> None:
        if self.source is not None:
            self.source.release()
            self.source = None

    def _write(self, frame: Frame) -> None:
        if not self.record:
            self._close_writer()
            return
        if self._writer is None:
            folder = Path("recordings")
            folder.mkdir(exist_ok=True)
            height, width = frame.image.shape[:2]
            path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
            self.events.put(("status", f"Recording the raw input to {path}"))
        self._writer.write(frame.image)

    def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
