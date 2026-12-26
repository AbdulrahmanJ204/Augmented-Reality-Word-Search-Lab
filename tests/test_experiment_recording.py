import json

import cv2
import numpy as np

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.core import StageResult
from ar_wordsearch.models import (
    CellReading,
    GridOutput,
    PuzzleDefinition,
    RecognitionOutput,
    RenderOutput,
    SolverOutput,
    State,
    WordMatch,
)
from ar_wordsearch.ui.engine import Engine, Slot, SlotResult
from ar_wordsearch import testbench


def test_experiment_saves_and_replays_metrics_outputs_and_word_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    puzzle = PuzzleDefinition("experiment-test", ["AB"])
    slot = Slot("A", Pipeline(build_stages(), puzzle))
    engine = Engine([slot])
    engine.source = testbench.SampleSource()
    engine.record = True
    solution = SolverOutput(
        [WordMatch("AB", "uncertain", [[(0, 0), (0, 1)]])],
        "exact+tolerant",
    )
    try:
        for _ in range(2):
            frame = engine.source.read()
            results = {
                "preprocess": StageResult(
                    None,
                    debug_images={"gray": np.arange(16, dtype=np.uint8).reshape(4, 4)},
                    metrics={"sharpness": 2.5},
                    timing_ms=1.1,
                ),
                "grid": StageResult(
                    GridOutput(found=False), metrics={"confidence": 0.0}, timing_ms=2.2
                ),
                "reader": StageResult(
                    RecognitionOutput(
                        [[CellReading([("A", 0.8), ("B", 0.2)])]]
                    ),
                    timing_ms=3.3,
                ),
                "solver": StageResult(solution, metrics={"uncertain": 1.0}, timing_ms=0.4),
                "render": StageResult(
                    RenderOutput(frame.image.copy()), timing_ms=0.5
                ),
            }
            engine._record_experiment(
                frame,
                {
                    "A": SlotResult(
                        results, State.TRACK, 15.0, 60.0, solution=solution
                    )
                },
            )

        folder = engine._experiment_dir
        engine.set_record(False)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        records = [
            json.loads(line)
            for line in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        ]

        assert manifest["complete"] is True
        assert manifest["frame_count"] == 2
        assert (folder / "raw.mp4").is_file()
        assert (folder / "pipeline_A.mp4").is_file()
        assert records[0]["pipelines"]["A"]["stage_results"]["preprocess"]["metrics"][
            "sharpness"
        ] == 2.5
        assert records[0]["pipelines"]["A"]["words"][0]["status"] == "uncertain"
        debug_path = folder / records[0]["pipelines"]["A"]["debug_images"]["preprocess"][
            "gray"
        ]
        assert debug_path.is_file()
        assert np.array_equal(
            cv2.imread(str(debug_path), cv2.IMREAD_UNCHANGED),
            np.arange(16, dtype=np.uint8).reshape(4, 4),
        )

        engine.open_experiment(folder)
        first = engine.latest
        assert first is not None and first.mode == "experiment"
        assert first.slots["A"].results["render"].timing_ms == 0.5
        assert first.slots["A"].results["reader"].output.cells[0][0].candidates == [
            ("A", 0.8),
            ("B", 0.2),
        ]
        assert first.slots["A"].solution.matches[0].paths == [[(0, 0), (0, 1)]]
        assert np.array_equal(
            first.slots["A"].results["preprocess"].debug_images["gray"],
            np.arange(16, dtype=np.uint8).reshape(4, 4),
        )
        assert first.preview_images["A"].shape == first.frame.image.shape

        engine.seek_experiment(1)
        assert engine.latest.experiment["playback_index"] == 1
    finally:
        engine._finish_experiment()
        engine._release()
