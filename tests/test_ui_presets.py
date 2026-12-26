import json

import pytest

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.models import PuzzleDefinition
from ar_wordsearch.ui.engine import Slot
from ar_wordsearch.ui.lab import Lab


class Value:
    def set(self, value):
        self.value = value


class EngineQueue:
    def reset(self):
        pass

    def post(self, *args):
        pass


def make_lab():
    lab = Lab.__new__(Lab)
    puzzle = PuzzleDefinition("preset-test", ["CAMERA", "INVESTIGATION"])
    lab.puzzle = puzzle
    lab.slots = [
        Slot("A", Pipeline(build_stages(), puzzle)),
        Slot("B", Pipeline(build_stages(), puzzle)),
    ]
    lab.words_text = Value()
    lab.engine = EngineQueue()
    return lab


def test_pipeline_preset_roundtrips_multiple_configs_as_json():
    lab = make_lab()
    lab.slots[0].pipeline.stages["preprocess"].config.denoise = "median"

    preset = json.loads(json.dumps(lab._preset_data()))
    lab._apply_preset_data(preset)

    assert [slot.name for slot in lab.slots] == ["A", "B"]
    assert lab.puzzle.words == ["CAMERA", "INVESTIGATION"]
    assert lab.slots[0].pipeline.stages["preprocess"].config.denoise == "median"
    assert lab.slots[1].pipeline.stages["preprocess"].config.denoise == "gaussian"


def test_invalid_preset_does_not_replace_current_pipelines():
    lab = make_lab()
    original = lab.slots
    data = lab._preset_data()
    data["format_version"] = 999

    with pytest.raises(ValueError, match="Unsupported preset version"):
        lab._apply_preset_data(data)

    assert lab.slots is original
