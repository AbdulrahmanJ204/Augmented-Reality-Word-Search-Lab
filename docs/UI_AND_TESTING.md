# The Lab and how to test your work

Start it with `uv run lab`.

## Screen
| Area | Use |
|---|---|
| Top bar | open a source, load words, Play / Step / Prev / Next / Reset, Test menu, Options (debug images, record, force state, theme) |
| Cameras (left) | one view per pipeline; choose the View and the Layout |
| Right side | pipelines, stages, and the settings of the selected stage |
| Results (bottom) | timing, metrics, settings comparison |

**Duplicate** copies a pipeline, so you can change a setting and compare the two.

## Test mode (your stage alone)
Pick it in the **Test** menu. No controller and nobody else's stage is involved. Press Play for moving frames.
**Test: off** returns to the full app.

| Person | Test | Input you get | Score |
|---|---|---|---|
| 1 | Preprocess + Grid | sample sheet, or your own source | grid size, corner error (sample only) |
| 2 | Reader | flat grid from the sample | letters correct |
| 3 | Solver | correct letters and words | words correct |
| 4 | Tracker | moving sheet and starting grid | corner error |
| 5 | Render | true position and solution | check by eye |

The sample is clean and easy, so also test on real footage. Without Test mode you can pause and click a stage:
the frame is run through every stage up to that one.

To see your own debug images, return them in `StageResult(debug_images={...})` when `ctx.debug` is on.

The controller has no Test mode. Check it in the full app: show the sheet, cover it, swap it, and watch the state.

## Adding or grouping parameters
A tunable number is one line in the stage's config, and its control appears in the Lab by itself:

```python
n_features: int = param(500, minimum=100, maximum=2000, step=100, group="ORB", help="Keypoints per frame")
```

A number with `minimum` and `maximum` is a slider, `choices=[...]` is a dropdown, and a `bool` is a checkbox.
`group="..."` puts the control under a titled section; controls with no group stay at the top.

## Watching the tracker in the full pipeline
1. Open a source and press Play.
2. In the **controller** stage page, tick `skip_read`: SEARCH then goes straight to TRACK (no LOCK or READ), and a lost paper goes back to SEARCH.
3. The camera shows **tracker: pose on frame** by itself while the state is TRACK: an orange outline with `quality` and `error`. It is drawn by the Lab, so Debug images need not be on. Pick another view in the View menu and the Lab keeps your choice.

Untick `skip_read` before handing the project in: the real flow needs READ to read the letters.

## Tools (run from the project folder)
| Who | Command | What it does |
|---|---|---|
| everyone | `uv run python tools/generate_puzzle.py --seed 1 --out puzzles/demo` | printable sheet with `words.txt`, `grid.txt`, `answer.txt`. Options: `--size 8..16`, `--words A B C` |
| Person 2 | `uv run python tools/generate_templates.py` | builds the letter templates (needs Pillow, installed by `uv sync`; run it before the reader if `assets/templates/` is missing) |
| Person 2 | `uv run python tools/evaluate_reader.py --images <folder> --truth puzzles/demo/grid.txt` | reader accuracy on photos; results in `results/reader_eval`. Needs a working preprocess and grid |

`puzzles/` is ignored by git, so each person generates it; use the same `--seed` to get the same sheet.
