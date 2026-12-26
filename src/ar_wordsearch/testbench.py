"""Test mode: one person's stage(s) alone on a built-in sample with a known answer.

No controller, no state machine, and no other person's code: every input is made here.
"""
import cv2
import numpy as np

from ar_wordsearch.core import StageContext
from ar_wordsearch.input_source.base import Source
from ar_wordsearch.models import (CellReading, Frame, GridOutput, PreprocessOutput, PuzzleDefinition,
                                  RecognitionOutput, RenderInput, SolverInput, SolverOutput, SourceInfo,
                                  TrackInput, WordMatch)
from ar_wordsearch.models.grid import Cell
from ar_wordsearch.utils.glyph import (
    extract_letter,
    normalize_glyph,
    count_holes,
)

TESTS = {"Test: off": None, "Test: Preprocess + Grid": "grid", "Test: Reader": "reader",
         "Test: Solver": "solver", "Test: Tracker": "tracker", "Test: Render": "render"}

N, CELL = 10, 48
SIZE = N * CELL
_PLACED = {"CAMERA": ((0, 1), (0, 1)), "PIXEL": ((2, 9), (1, 0)), "VISION": ((9, 7), (0, -1)),
           "FILTER": ((2, 0), (1, 1)), "EDGE": ((8, 5), (-1, 1))}
# A word that turns: right -> down-right -> down
_TURNING = {
    "TURN": [(1, 3), (1, 4), (2, 5), (3, 5)]
}


_rng = np.random.default_rng(7)
LETTERS = [[chr(65 + int(_rng.integers(26))) for _ in range(N)] for _ in range(N)]
EXPECTED = {}
for _word, ((_r, _c), (_dr, _dc)) in _PLACED.items():
    EXPECTED[_word] = [(_r + _dr * i, _c + _dc * i) for i in range(len(_word))]
    for _letter, (_y, _x) in zip(_word, EXPECTED[_word]):
        LETTERS[_y][_x] = _letter

for _word, _path in _TURNING.items():
    EXPECTED[_word] = _path
    for _letter, (_y, _x) in zip(_word,EXPECTED[_word]):
        LETTERS[_y][_x] = _letter
        

_FLAT = np.full((SIZE, SIZE), 255, np.uint8)
for _r in range(N):
    for _c in range(N):
        (_w, _h), _ = cv2.getTextSize(LETTERS[_r][_c], cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(_FLAT, LETTERS[_r][_c], (_c * CELL + (CELL - _w) // 2, _r * CELL + (CELL + _h) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
_SQUARE = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])


def corners_at(i: int) -> np.ndarray:
    """True grid corners in sample frame i: a tilted sheet that drifts and sways."""
    base = np.float32([[400, 110], [870, 135], [900, 610], [375, 585]])
    t = i / 15
    sway = np.float32([[1, 0], [-1, 1], [-1, 0], [1, -1]]) * 12 * np.sin(t)
    return (base + sway + np.float32([60 * np.sin(t / 2), 30 * np.sin(t / 3)])).astype(np.float32)


def true_grid(i: int, gray: np.ndarray | None = None) -> GridOutput:
    corners = corners_at(i)
    H = cv2.getPerspectiveTransform(corners, _SQUARE)
    warped = _FLAT.copy() if gray is None else cv2.warpPerspective(gray, H, (SIZE, SIZE))
    return GridOutput(True, corners, H, warped, N, N, CELL, 1.0)


def true_solution() -> SolverOutput:
    return SolverOutput(
        [WordMatch(w, "found", [cells]) for w, cells in EXPECTED.items()],
        "truth",
    )

class SampleSource(Source):
    LENGTH = 150

    def __init__(self):
        self._next = 0

    def info(self) -> SourceInfo:
        return SourceInfo("video", "test sample", 1280, 720, 15.0, self.LENGTH)

    def read(self) -> Frame:
        i = self._next % self.LENGTH                     # loops for ever
        self._next = i + 1
        pad = 30
        sheet = cv2.copyMakeBorder(_FLAT, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        cv2.rectangle(sheet, (pad - 3, pad - 3), (pad + SIZE + 2, pad + SIZE + 2), 0, 5)
        H = cv2.getPerspectiveTransform(_SQUARE + pad, corners_at(i))
        image = cv2.warpPerspective(sheet, H, (1280, 720), borderValue=90)
        return Frame(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), i, i / 15)

    def release(self) -> None:
        pass

    def reset(self) -> None:
        self._next = 0

    def seek(self, index: int) -> None:
        self._next = index


def _outline(image, corners, color):
    cv2.polylines(image, [corners.astype(np.int32).reshape(-1, 1, 2)], True, color, 3)

def _match_paths(match: WordMatch) -> list[list[Cell]]:
    """Normalize WordMatch paths, including the older flat representation."""
    paths = match.paths

    if not paths:
        return []

    # Older representation: list[Cell] instead of list[list[Cell]]
    if (
        isinstance(paths[0], tuple)
        and len(paths[0]) == 2
        and all(isinstance(v, (int, np.integer)) for v in paths[0])
    ):
        return [paths]

    return paths

def run(
    role: str,
    stages: dict,
    frame: Frame,
    is_sample: bool,
    started: set,
    selected_paths: dict[str, int] | None = None,
) -> tuple[dict, str]:
    """Run only the tested stage(s). Returns (role -> StageResult, score text)."""
    ctx = StageContext(debug=True)
    results: dict = {}
    i = frame.frame_id
    gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)

    def go(name, inp):
        results[name] = stages[name].run(inp, ctx)
        return results[name].output

    def show(name, label, image):                       # first in the list, so it is shown by default
        results[name].debug_images = {label: image, **results[name].debug_images}

    if role == "grid":
        grid = go("grid", go("preprocess", frame))
        if not grid.found:
            return results, "grid NOT found"
        view = frame.image.copy()
        _outline(view, grid.corners, (0, 200, 0))
        show("grid", "found corners", view)
        if not is_sample:
            return results, f"grid {grid.rows}x{grid.cols}"
        error = np.linalg.norm(grid.corners - corners_at(i), axis=1).mean()
        return results, f"grid {grid.rows}x{grid.cols} (true {N}x{N}), corner error {error:.1f} px"

    
    if role == "reader":
        

        grid = true_grid(i, gray if is_sample else None)
        out = go("reader", grid)
        show("reader", "input grid", grid.warped)

        got = out.letter_matrix()
                # Reader Baseline: visualize the recognized letter matrix.
        rows = len(got)
        cols = max((len(row) for row in got), default=0)

        cell_size = 48
        array_view = np.full(
            (rows * cell_size, cols * cell_size, 3),
            255,
            np.uint8,
        )

        for r, row in enumerate(got):
            for c, letter in enumerate(row):
                x = c * cell_size
                y = r * cell_size

                cv2.rectangle(
                    array_view,
                    (x, y),
                    (x + cell_size, y + cell_size),
                    (180, 180, 180),
                    1,
                )

                cv2.putText(
                    array_view,
                    letter,
                    (x + 13, y + 33),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )

        show("reader", "Reader Output Array", array_view)
        # Reader-only diagnostics: hole count for every cell.
        cell_margin = stages["reader"].config.cell_margin
        margin = int(CELL * cell_margin)

        hole_view = np.full(
            (N * 48, N * 48, 3),
                255,
            np.uint8,
            )

        for r in range(N):
            for c in range(N):
                y1 = r * CELL + margin
                y2 = (r + 1) * CELL - margin
                x1 = c * CELL + margin
                x2 = (c + 1) * CELL - margin

                cell_gray = grid.warped[y1:y2, x1:x2]
                glyph = extract_letter(cell_gray)

                holes = -1

                if glyph is not None:
                    normalized = normalize_glyph(glyph)
                    holes = count_holes(normalized)

                x = c * 48
                y = r * 48

                cv2.rectangle(
                    hole_view,
                    (x, y),
                    (x + 48, y + 48),
                    (180, 180, 180),
                    1,
                )

                cv2.putText(
                    hole_view,
                    str(holes),
                    (x + 15, y + 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )

        show("reader", "Hole Count for All Cells", hole_view)

        right = sum(
            got[r][c] == LETTERS[r][c]
            for r in range(min(N, len(got)))
            for c in range(min(N, len(got[r]))))
        

        # Reader-only diagnostics: inspect misclassified cells.
        cell_margin = stages["reader"].config.cell_margin
        margin = int(CELL * cell_margin)

        error_records = []

        for r in range(N):
            for c in range(N):
                expected = LETTERS[r][c]

                actual = (
                    got[r][c]
                    if r < len(got) and c < len(got[r])
                    else "?"
                )

                if actual == expected:
                    continue

                y1 = r * CELL + margin
                y2 = (r + 1) * CELL - margin
                x1 = c * CELL + margin
                x2 = (c + 1) * CELL - margin

                cell_gray = grid.warped[y1:y2, x1:x2]

                glyph = extract_letter(cell_gray)

                if glyph is not None:
                    normalized = normalize_glyph(glyph)
                    holes = count_holes(normalized)
                    glyph_view = cv2.resize(
                        normalized,
                        (48, 48),
                        interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    holes = -1
                    glyph_view = np.zeros((48, 48), np.uint8)

                reading = out.cells[r][c]
                candidates = reading.candidates

                error_records.append(
                        (r, c, expected, actual, candidates, glyph_view, holes)
)

        # Build an image containing only misclassified cells.
        row_height = 70
        panel_width = 360

        error_view = np.full(
            (max(1, len(error_records)) * row_height, panel_width, 3),
            255,
            np.uint8,
        )

        for idx, record in enumerate(error_records):
            r, c, expected, actual, candidates, glyph_view, holes = record

            y = idx * row_height

            error_view[y:y + 48, 5:53] = cv2.cvtColor(
                glyph_view,
                cv2.COLOR_GRAY2BGR,
            )

            candidate_text = " ".join(
                f"{letter}:{score:.3f}"
                for letter, score in candidates
            )

            cv2.putText(
    error_view,
    f"Holes:{holes}",
    (60, y + 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.42,
    (0, 0, 0),
    1,
    cv2.LINE_AA,
)

            cv2.putText(
                error_view,
                candidate_text[:42],
                (60, y + 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        show("reader", "Reader errors and candidates", error_view)

        return results, f"letters correct {right}/{N * N}, errors {len(error_records)}"


    if role == "solver":
        letters = RecognitionOutput(
            [[CellReading([(x, 1.0)]) for x in row] for row in LETTERS]
        )
        out = go(
            "solver",
            SolverInput(letters, PuzzleDefinition("test", list(EXPECTED))),
        )

        view = cv2.cvtColor(_FLAT, cv2.COLOR_GRAY2BGR)

        right = 0

        for match in out.matches:
            paths = _match_paths(match)

            if not paths:
                continue
            match.selected_path = max(
                0,
                min((selected_paths or {}).get(match.word, 0), len(paths) - 1),
            )

            # Check whether the expected path exists among the returned paths.
            expected_path = EXPECTED.get(match.word)
            if expected_path is not None:
                right += any(
                    [tuple(cell) for cell in path] == expected_path
                    for path in paths
                )

            # Draw the currently selected path.
            selected = min(match.selected_path, len(paths) - 1)
            path = paths[selected]

            if path:
                points = np.array(
                    [
                        (
                            c * CELL + CELL // 2,
                            r * CELL + CELL // 2,
                        )
                        for r, c in path
                    ],
                    dtype=np.int32,
                ).reshape(-1, 1, 2)

                cv2.polylines(
                    view,
                    [points],
                    False,
                    (80, 160, 80),
                    4,
                    cv2.LINE_AA,
                )

        show("solver", "found words", view)

        return results, f"words correct {right}/{len(EXPECTED)}"
    if role == "tracker":
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        pre = PreprocessOutput(gray, binary, gray, binary, 1.0, 0.0, 100.0, True)
        stage = stages["tracker"]
        start = None
        if i == 0 or id(stage) not in started:
            stage.reset()
            started.add(id(stage))
            start = true_grid(i, gray if is_sample else None)
        out = go("tracker", TrackInput(pre, start))
        view = frame.image.copy()
        _outline(view, corners_at(i), (0, 200, 0))
        text = "tracking FAILED"
        if out.ok:
            _outline(view, out.corners, (0, 0, 220))
            text = f"corner error {np.linalg.norm(out.corners - corners_at(i), axis=1).mean():.1f} px"
        show("tracker", "outline (green true, red yours)", view)
        return results, text

    grid = true_grid(i)
    extra = {"gray": gray} if "gray" in RenderInput.__dataclass_fields__ else {}
    go("render", RenderInput(frame, grid.homography, grid, true_solution(), "TEST", 0.0, **extra))
    return results, "check the lines by eye"
