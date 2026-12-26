# The Lab and how to test your work

Start it with `uv run lab`.

## Screen
| Area | Use |
|---|---|
| Top bar | open a source, load words, Play / Step / Prev / Next / Reset, Test menu, Options (debug images, record, force state, theme); choose **Stacked** or **Side-by-side** under Panels to position Results below or beside the preview |
| Cameras (left) | one view per pipeline; choose the View and the Layout |
| Right side | pipelines, stages, and the settings of the selected stage |
| Results | Timing and Metrics compare pipeline columns; Metrics can be filtered per metric or stage from Show metrics; Words can be searched and filtered by status |

Use **Options > Record experiment** while playing to save the raw input, each pipeline's
rendered video, and `frames.jsonl` with per-frame timings, stage metrics, state, grid/letter
results, word matches, and references to each stage's debug images. Debug images are stored
as lossless PNGs under `debug_images/` and are available in the experiment preview. Stop
recording by unchecking it; the experiment folder contains
`manifest.json` and all files needed by **Options > Open experiment preview...**. The preview
loads the saved pipeline settings and lets you play, step, or scrub frames with the slider above
the image; the Results tabs show the recorded metrics for the selected frame.

Use **Pipelines > Presets** to save or load a JSON preset containing the current one-to-six
pipelines, stage implementations, settings, controller settings, and word list. **Set current
as startup default** stores it under the user's `.ar_wordsearch` folder and loads it next time
the Lab starts.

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
While tracking a stable sheet, the controller periodically re-reads a configurable sample of cells. If enough
top-ranked letters change, it clears the old solution and returns to READ. Use the Track recheck controls to
adjust the interval, sample size, and mismatch ratio while testing sheet swaps.

## Adding or grouping parameters
A tunable number is one line in the stage's config, and its control appears in the Lab by itself:

```python
n_features: int = param(500, minimum=100, maximum=2000, step=100, group="ORB", help="Keypoints per frame")
```

A number with `minimum` and `maximum` is a slider, `choices=[...]` is a dropdown, and a `bool` is a checkbox.
`group="..."` puts the control under a titled section; controls with no group stay at the top.

## Watching a stage in the full pipeline
Press Play, tick Options > Debug images, and click your stage in the Stages panel. The camera then shows that stage's debug images,
and keeps following the state until you pick a View yourself. While the renderer is still a stub, "AR output" is not chosen automatically.
Your stage must return its images in `debug_images` (for example the tracker's outline, drawn on the frame).

## T1 filter experiment
In the Lab, duplicate a pipeline for each denoiser and compare `gaussian`, `median`, and `bilateral`
on the same source. In the preprocess settings, enable **Artificial motion blur** and adjust its
length and angle to create a repeatable degraded input. With debug images enabled, the Preprocess
metrics include `filter_psnr_db` (against the original, unblurred grayscale frame) and
`filter_time_ms` (denoising time). The `motion_blurred` view shows the synthetic input.

To measure the effect on reading, load the source's ground-truth letter grid and compare each
pipeline's reader confusion-matrix accuracy while keeping all other settings fixed. Save the
confusion matrix CSV for each setting; record the displayed PSNR and filter time alongside those
accuracy results.

## Tools (run from the project folder)
| Who | Command | What it does |
|---|---|---|
| everyone | `uv run python tools/generate_puzzle.py --seed 1 --out puzzles/demo` | printable sheet with `words.txt`, `grid.txt`, `answer.txt`. Options: `--size 8..16`, `--words A B C` |
| Person 2 | `uv run python tools/generate_templates.py` | builds the letter templates (needs Pillow, installed by `uv sync`; run it before the reader if `assets/templates/` is missing) |
| Person 2 | `uv run python tools/evaluate_reader.py --images <folder> --truth puzzles/demo/grid.txt` | reader accuracy on photos; results in `results/reader_eval`. Needs a working preprocess and grid |

`puzzles/` is ignored by git, so each person generates it; use the same `--seed` to get the same sheet.
