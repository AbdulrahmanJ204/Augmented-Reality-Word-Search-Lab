import numpy as np
from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.models import Frame, PuzzleDefinition

pipe = Pipeline(
    build_stages(), PuzzleDefinition("demo", ["CAMERA", "PIXEL", "MISSING"])
)
for i in range(14):
    report = pipe.process_frame(Frame(np.zeros((720, 1280, 3), np.uint8), i, i / 30))
    print(i, report.state.value, f"{report.total_ms:.1f} ms")
