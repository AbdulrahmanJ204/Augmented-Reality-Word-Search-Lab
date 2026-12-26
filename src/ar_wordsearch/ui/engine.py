"""The engine: one background thread that owns the source and runs every pipeline.

The window never touches the camera or runs an algorithm, so moving or resizing it can never stall
the processing (and processing never freezes the window). The window sends commands with post() and
reads results with `latest` and `events`.
"""
import queue
import json
import re
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch import testbench

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.core import StageContext, StageResult, get
from ar_wordsearch.evaluation import ConfusionMatrix
from ar_wordsearch.input_source import open_source
from ar_wordsearch.input_source.camera import list_cameras
from ar_wordsearch.input_source.video import VideoSource
from ar_wordsearch.models import (
    CellReading, Frame, PuzzleDefinition, RecognitionOutput, RenderInput,
    SolverInput, SolverOutput, State, TrackInput, WordMatch,
)
from ar_wordsearch.controller.config import ControllerConfig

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
    preview_images: dict[str, np.ndarray] = field(default_factory=dict)
    experiment: dict | None = None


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
        self._period = 0.0                    # seconds per frame when playing a video file
        self._inspect_cache: dict = {}        # slot name -> (key, fresh stages)
        self._experiment_dir: Path | None = None
        self._experiment_manifest: dict | None = None
        self._experiment_raw_writer = None
        self._experiment_render_writers: dict[str, cv2.VideoWriter] = {}
        self._experiment_metrics_file = None
        self._experiment_frame_count = 0
        self._experiment_preview = False
        self._preview_captures: dict[str, cv2.VideoCapture] = {}
        self._preview_root: Path | None = None
        self._preview_metrics_file = None
        self._preview_offsets: list[int] = []
        self._preview_manifest: dict | None = None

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
        self._finish_experiment()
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
        self.set_record(False)
        self._close_experiment_preview()
        self._release()
        self._experiment_preview = False
        self._inspect_pending = False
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

    def open_experiment(self, folder: str | Path) -> None:
        self.set_playing(False)
        self.set_record(False)
        self._release()
        self._inspect_pending = False
        try:
            root = Path(folder)
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("format_version") != 1:
                raise ValueError("Unsupported experiment format")
            if not manifest.get("complete", False):
                raise ValueError("Experiment recording was not finalized")
            files = manifest.get("files", {})
            raw_name = files.get("raw_video")
            metrics_name = files.get("frames")
            pipelines = manifest.get("pipelines")
            if not isinstance(raw_name, str) or not isinstance(metrics_name, str):
                raise ValueError("Experiment is missing raw video or frame metrics")
            if not isinstance(pipelines, list) or not pipelines:
                raise ValueError("Experiment does not contain any pipeline outputs")

            source = VideoSource(root / raw_name, max_width=0)
            self.source = source
            metrics_path = root / metrics_name
            offsets = []
            with metrics_path.open("rb") as metrics_file:
                while True:
                    offset = metrics_file.tell()
                    line = metrics_file.readline()
                    if not line:
                        break
                    if line.strip():
                        offsets.append(offset)
            if not offsets:
                source.release()
                raise ValueError("Experiment has no recorded frame metrics")

            self._preview_captures = {}
            self._preview_root = root
            for pipeline in pipelines:
                name = pipeline.get("name")
                video_name = pipeline.get("rendered_video")
                if not isinstance(name, str) or not isinstance(video_name, str):
                    raise ValueError("Experiment pipeline entry is incomplete")
                if name in self._preview_captures:
                    raise ValueError(f"Duplicate pipeline output name: {name}")
                capture = cv2.VideoCapture(str(root / video_name))
                if not capture.isOpened():
                    capture.release()
                    raise RuntimeError(f"Cannot open recorded output {video_name}")
                self._preview_captures[name] = capture

            self._preview_metrics_file = metrics_path.open("rb")
            self._preview_offsets = offsets
            self._preview_manifest = manifest
            self._experiment_preview = True
            self._period = 1.0 / (source.info().fps or 30.0)
            self.test = None
            self.frame = source.read()
            if self.frame is None:
                raise RuntimeError("Cannot read the experiment's raw video")
            self.events.put(("source", source.info()))
            self.events.put(
                (
                    "experiment",
                    {
                        "frame_count": len(offsets),
                        "fps": source.info().fps or 30.0,
                        "pipelines": [p["name"] for p in pipelines],
                    },
                )
            )
            self._publish_experiment(self.frame)
            self.events.put(("status", f"Previewing experiment: {root}"))
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            self._close_experiment_preview()
            self._release()
            self._experiment_preview = False
            self.events.put(("experiment", None))
            self.events.put(("status", f"Cannot open experiment: {error}"))

    def set_record(self, enabled: bool) -> None:
        self.record = enabled
        if not enabled:
            self._finish_experiment()
        elif self._experiment_preview:
            self.record = False
            self.events.put(("status", "Cannot record while previewing an experiment."))
        self.events.put(("record", self.record))

    def scan(self, backend: str) -> None:
        self.set_playing(False)
        self.set_record(False)
        self._release()
        self.events.put(("source", None))
        self.events.put(("status", "Scanning cameras..."))
        self.events.put(("cameras", list_cameras(backend=backend)))

    def set_playing(self, flag: bool) -> None:
        if flag and self.source is None:
            self.events.put(("status", "Open a source first."))
            flag = False
        self.playing = flag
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
        if self._experiment_preview:
            self._publish_experiment(frame)
        else:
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
        if self._experiment_preview and self.frame is not None:
            self._publish_experiment(self.frame)
        else:
            self._inspect_pending = True

    def seek_experiment(self, index: int) -> None:
        if not self._experiment_preview or self.source is None:
            return
        if index < 0 or index >= len(self._preview_offsets):
            return
        self.set_playing(False)
        self.source.seek(index)
        self.frame = self.source.read()
        if self.frame is not None:
            self._publish_experiment(self.frame)

    def reset(self) -> None:
        self.set_playing(False)
        for slot in list(self.slots):
            slot.pipeline.reset()
        if self.source is not None:
            self.source.reset()
            self.frame = self.source.read()
            if self._experiment_preview and self.frame is not None:
                self._publish_experiment(self.frame)
            else:
                self._inspect_pending = True
        self.events.put(("reset", None))

    def force(self, state: State) -> None:
        for slot in list(self.slots):
            slot.pipeline.force_state(state)

    def set_test(self, role: str | None) -> None:
        self.set_playing(False)
        self.set_record(False)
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
        self.frame = frame
        if self._experiment_preview:
            self._publish_experiment(frame)
        else:
            self._publish("live", frame)
        if self._period:                                    # play a video at its own speed
            time.sleep(max(0.0, self._period - (time.perf_counter() - started)))

    def _inspect(self) -> None:
        if self.frame is not None:
            if self._experiment_preview:
                self._publish_experiment(self.frame)
            else:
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
        debug = self.debug or mode == "inspect" or (self.record and mode == "live")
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
        if self.record and mode == "live":
            self._record_experiment(frame, out)
        self.latest_id += 1
        if failed:
            self.set_playing(False)

    # ----- source and recording -----

    def _release(self) -> None:
        self._close_experiment_preview()
        if self.source is not None:
            self.source.release()
            self.source = None

    @staticmethod
    def _json_safe(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(key): Engine._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [Engine._json_safe(item) for item in value]
        return value

    def _pipeline_snapshot(self, slot: Slot) -> dict:
        return {
            "name": slot.name,
            "stages": {
                role: {
                    "implementation": stage.name,
                    "config": self._json_safe(asdict(stage.config))
                    if is_dataclass(stage.config)
                    else self._json_safe(vars(stage.config)),
                }
                for role, stage in slot.pipeline.stages.items()
            },
            "controller": self._json_safe(asdict(slot.pipeline.config)),
        }

    def _start_experiment(self, frame: Frame) -> None:
        folder = Path("experiments") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True, exist_ok=False)
        info = self.source.info()
        fps = info.fps or 30.0
        height, width = frame.image.shape[:2]
        self._experiment_dir = folder
        self._experiment_frame_count = 0
        self._experiment_manifest = {
            "format_version": 1,
            "created_at": datetime.now().astimezone().isoformat(),
            "source": asdict(info),
            "frame_size": {"width": width, "height": height},
            "fps": fps,
            "puzzle": {
                "puzzle_id": self.slots[0].pipeline.puzzle.puzzle_id,
                "words": list(self.slots[0].pipeline.puzzle.words),
            },
            "pipelines": [],
            "files": {
                "raw_video": "raw.mp4",
                "frames": "frames.jsonl",
                "debug_images_directory": "debug_images",
            },
            "complete": False,
        }
        self._experiment_raw_writer = cv2.VideoWriter(
            str(folder / "raw.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not self._experiment_raw_writer.isOpened():
            self._experiment_raw_writer.release()
            self._experiment_raw_writer = None
            raise RuntimeError("Could not create the experiment's raw video")

        for slot in self.slots:
            name = f"pipeline_{slot.name}.mp4"
            writer = cv2.VideoWriter(
                str(folder / name),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Could not create rendered video for pipeline {slot.name}")
            self._experiment_render_writers[slot.name] = writer
            self._experiment_manifest["pipelines"].append(
                {**self._pipeline_snapshot(slot), "rendered_video": name}
            )
        self._experiment_metrics_file = (folder / "frames.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        )
        self._write_experiment_manifest(complete=False)
        self.events.put(("status", f"Recording experiment to {folder}"))

    def _record_experiment(self, frame: Frame, slots: dict[str, SlotResult]) -> None:
        try:
            if self._experiment_dir is None:
                self._start_experiment(frame)
            self._experiment_raw_writer.write(frame.image)
            frame_data = {
                "frame_id": frame.frame_id,
                "timestamp": frame.timestamp,
                "pipelines": {},
            }
            for pipeline_index, slot in enumerate(self.slots):
                result = slots.get(slot.name)
                if result is None:
                    raise RuntimeError(f"Missing results for pipeline {slot.name}")
                render = result.results.get("render")
                if render is None or render.output is None:
                    rendered_image = frame.image
                else:
                    rendered_image = render.output.image
                writer = self._experiment_render_writers.get(slot.name)
                if writer is None:
                    raise RuntimeError(f"No rendered video writer for pipeline {slot.name}")
                writer.write(rendered_image)
                stage_data = {}
                debug_image_data = {}
                frame_index = self._experiment_frame_count
                for role, stage_result in result.results.items():
                    stage_data[role] = {
                        "timing_ms": stage_result.timing_ms,
                        "metrics": self._json_safe(stage_result.metrics),
                    }
                    saved_images = {}
                    for image_index, (name, image) in enumerate(
                        stage_result.debug_images.items()
                    ):
                        if (
                            not isinstance(image, np.ndarray)
                            or image.ndim not in (2, 3)
                            or not image.size
                        ):
                            raise ValueError(
                                f"Invalid debug image {name!r} from stage {role}"
                            )
                        if image.ndim == 3 and image.shape[2] == 1:
                            image = image[:, :, 0]
                        elif image.ndim == 3 and image.shape[2] != 3:
                            raise ValueError(
                                f"Debug image {name!r} from stage {role} must have 1 or 3 channels"
                            )
                        if image.dtype != np.uint8:
                            if not np.issubdtype(image.dtype, np.number):
                                raise ValueError(
                                    f"Debug image {name!r} from stage {role} must be numeric"
                                )
                            image = cv2.normalize(
                                image.astype(np.float32),
                                None,
                                0,
                                255,
                                cv2.NORM_MINMAX,
                            ).astype(np.uint8)
                        label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
                        label = label[:80] or "image"
                        relative_path = Path(
                            "debug_images",
                            f"frame_{frame_index:08d}",
                            f"pipeline_{pipeline_index}",
                            re.sub(r"[^A-Za-z0-9._-]+", "_", role),
                            f"{image_index:02d}_{label}.png",
                        )
                        image_path = self._experiment_dir / relative_path
                        image_path.parent.mkdir(parents=True, exist_ok=True)
                        ok, encoded = cv2.imencode(".png", image)
                        if not ok:
                            raise RuntimeError(
                                f"Could not encode debug image {name!r} from stage {role}"
                            )
                        image_path.write_bytes(encoded.tobytes())
                        saved_images[str(name)] = relative_path.as_posix()
                    if saved_images:
                        debug_image_data[role] = saved_images
                solution = result.solution
                words = [
                    {
                        "word": match.word,
                        "status": match.status,
                        "paths": len(getattr(match, "paths", []) or []),
                        "selected_path": getattr(match, "selected_path", 0),
                        "path_cells": self._json_safe(
                            getattr(match, "paths", []) or []
                        ),
                    }
                    for match in getattr(solution, "matches", []) or []
                ]
                pipeline_data = {
                    "state": result.state.value if result.state is not None else None,
                    "fps": result.fps,
                    "total_ms": result.total_ms,
                    "stage_results": stage_data,
                    "debug_images": debug_image_data,
                    "words": words,
                    "error": result.error,
                }
                grid_result = result.results.get("grid")
                if grid_result is not None and grid_result.output is not None:
                    grid = grid_result.output
                    pipeline_data["grid"] = {
                        "found": bool(grid.found),
                        "confidence": float(grid.confidence),
                        "rows": int(grid.rows),
                        "cols": int(grid.cols),
                    }
                reader_result = result.results.get("reader")
                if reader_result is not None and reader_result.output is not None:
                    pipeline_data["letter_matrix"] = reader_result.output.letter_matrix()
                    pipeline_data["recognition_candidates"] = [
                        [
                            [[letter, float(score)] for letter, score in cell.candidates]
                            for cell in row
                        ]
                        for row in reader_result.output.cells
                    ]
                frame_data["pipelines"][slot.name] = pipeline_data
            self._experiment_metrics_file.write(
                json.dumps(frame_data, ensure_ascii=False, allow_nan=True) + "\n"
            )
            self._experiment_metrics_file.flush()
            self._experiment_frame_count += 1
            if self._experiment_manifest is not None:
                self._experiment_manifest["frame_count"] = self._experiment_frame_count
        except (OSError, RuntimeError, cv2.error, TypeError, ValueError) as error:
            self.record = False
            self._finish_experiment(complete=False)
            self.events.put(("record", False))
            self.events.put(("status", f"Experiment recording failed: {error}"))

    def _write_experiment_manifest(self, complete: bool) -> None:
        if self._experiment_dir is None or self._experiment_manifest is None:
            return
        self._experiment_manifest["complete"] = complete
        self._experiment_manifest["frame_count"] = self._experiment_frame_count
        path = self._experiment_dir / "manifest.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._experiment_manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _finish_experiment(self, complete: bool = True) -> None:
        if self._experiment_raw_writer is not None:
            self._experiment_raw_writer.release()
            self._experiment_raw_writer = None
        for writer in self._experiment_render_writers.values():
            writer.release()
        self._experiment_render_writers.clear()
        if self._experiment_metrics_file is not None:
            self._experiment_metrics_file.close()
            self._experiment_metrics_file = None
        if self._experiment_dir is not None:
            try:
                self._write_experiment_manifest(complete=complete)
                if self._experiment_frame_count:
                    self.events.put(
                        (
                            "status",
                            f"Experiment saved: {self._experiment_dir} "
                            f"({self._experiment_frame_count} frames)",
                        )
                    )
            except OSError as error:
                self.events.put(("status", f"Could not finalize experiment: {error}"))
        self._experiment_dir = None
        self._experiment_manifest = None
        self._experiment_frame_count = 0

    def _close_experiment_preview(self) -> None:
        for capture in self._preview_captures.values():
            capture.release()
        self._preview_captures.clear()
        if self._preview_metrics_file is not None:
            self._preview_metrics_file.close()
            self._preview_metrics_file = None
        self._preview_offsets.clear()
        self._preview_manifest = None
        self._preview_root = None
        if self._experiment_preview:
            self._experiment_preview = False
            self.events.put(("experiment", None))

    def _publish_experiment(self, frame: Frame) -> None:
        if (
            self._preview_manifest is None
            or self._preview_metrics_file is None
            or frame.frame_id >= len(self._preview_offsets)
        ):
            return
        try:
            self._preview_metrics_file.seek(self._preview_offsets[frame.frame_id])
            frame_data = json.loads(self._preview_metrics_file.readline())
            preview_images = {}
            for slot_name, capture in self._preview_captures.items():
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame.frame_id)
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Could not read rendered frame {frame.frame_id} for pipeline {slot_name}"
                    )
                preview_images[slot_name] = image

            slot_results = {}
            for slot_name, pipeline_data in frame_data["pipelines"].items():
                stage_results = {}
                for role, stage_data in pipeline_data.get("stage_results", {}).items():
                    metrics = {
                        key: float(value) if value is not None else float("nan")
                        for key, value in stage_data.get("metrics", {}).items()
                    }
                    stage_results[role] = StageResult(
                        None,
                        metrics=metrics,
                        timing_ms=float(stage_data.get("timing_ms", 0.0)),
                    )
                debug_image_refs = pipeline_data.get("debug_images", {})
                if not isinstance(debug_image_refs, dict):
                    raise ValueError("Invalid experiment debug image references")
                for role, images in debug_image_refs.items():
                    if role not in stage_results or not isinstance(images, dict):
                        raise ValueError(f"Invalid debug images for stage {role}")
                    for name, relative_path in images.items():
                        if not isinstance(name, str) or not isinstance(relative_path, str):
                            raise ValueError(f"Invalid debug image reference for stage {role}")
                        path = Path(relative_path)
                        if path.is_absolute() or ".." in path.parts:
                            raise ValueError("Experiment debug image path must be relative")
                        if self._preview_root is None:
                            raise RuntimeError("Experiment preview directory is unavailable")
                        image = cv2.imread(
                            str(self._preview_root / path), cv2.IMREAD_UNCHANGED
                        )
                        if image is None:
                            raise RuntimeError(
                                f"Cannot read recorded debug image for {role}: {name}"
                            )
                        stage_results[role].debug_images[name] = image
                matches = []
                for word_data in pipeline_data.get("words", []):
                    paths = [
                        [tuple(cell) for cell in path]
                        for path in word_data.get("path_cells", [])
                    ]
                    matches.append(
                        WordMatch(
                            word_data["word"],
                            word_data["status"],
                            paths,
                            int(word_data.get("selected_path", 0)),
                        )
                    )
                solution = SolverOutput(matches, "recorded")
                if "solver" in stage_results:
                    stage_results["solver"].output = solution
                candidate_matrix = pipeline_data.get("recognition_candidates")
                if candidate_matrix is not None and "reader" in stage_results:
                    cells = [
                        [
                            CellReading(
                                [(str(letter), float(score)) for letter, score in candidates]
                            )
                            for candidates in row
                        ]
                        for row in candidate_matrix
                    ]
                    stage_results["reader"].output = RecognitionOutput(cells)
                state_value = pipeline_data.get("state")
                state = State(state_value) if state_value else None
                slot_results[slot_name] = SlotResult(
                    stage_results,
                    state=state,
                    fps=float(pipeline_data.get("fps", 0.0)),
                    total_ms=float(pipeline_data.get("total_ms", 0.0)),
                    solution=solution,
                )
            self.latest = Bundle(
                "experiment",
                frame,
                slot_results,
                False,
                preview_images=preview_images,
                experiment={**frame_data, "playback_index": frame.frame_id},
            )
            self.latest_id += 1
        except (OSError, KeyError, ValueError, RuntimeError, cv2.error) as error:
            self.set_playing(False)
            self.events.put(("status", f"Experiment preview failed: {error}"))
