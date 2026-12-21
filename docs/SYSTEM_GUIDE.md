# System Guide: stages, UI, how it runs now, and what is logged

> Written for the implemented version (v4). In the stub version the stages return fake data, so the "Stages" section
> describes what each stage is supposed to do (and what v4 does); the UI, state machine and logging sections are identical.
> v4 was written without being run, so "does" below means "is written to do". Verify each claim on a real sheet.

---

## 1. The big picture

```
camera / video / image folder
        |  Source.read() -> Frame
        v
  preprocess -> grid -> reader -> solver -> tracker -> render -> window
      T1         T2      T3        T3         T4         T5

  controller/pipeline.py decides WHICH stages run on each frame (state machine)
```

- A **Frame** is the image plus an id and a timestamp (`models/frame.py`).
- Each **stage** is one class: input model in, output model out (`models/`). Stages never call each other and know nothing about states.
- Every stage has a **Config** dataclass; every field made with `param(...)` becomes a slider/checkbox/dropdown in the Lab automatically.
- `Stage.run()` times each call (`timing_ms`) and returns a `StageResult`: output + `debug_images` + `metrics`. The last two are filled only when `ctx.debug` is on.
- Coordinates: **frame** = pixels of the full camera image; **grid** = pixels of the rectified (warped) grid image; a cell is `(row, col)`.

---

## 2. The stages

### 2.1 preprocess (T1) `preprocessing/preprocessor.py`
- **In:** `Frame`. **Out:** `PreprocessOutput`: `gray` (full size, cleaned), `binary` (ink = 255), `small_gray`, `small_binary`, `scale`, `motion_score`, `sharpness`, `is_stable`.
- **Steps:** BGR to gray -> denoise (`none/gaussian/median/bilateral`) -> sharpness (variance of Laplacian, measured after denoising) -> illumination correction (`none/clahe/background`) -> downscale by `2^pyramid_levels` (default 1 level: 1280x720 -> 640x360) -> threshold the small image (`otsu` or `adaptive`; block size shrinks with the image) -> motion = mean absolute difference of the small gray image against the previous frame.
- **`is_stable`** = sharp enough (`min_sharpness`, default 15) and, if `check_motion`, motion <= `max_motion` (default 8). The controller refuses to READ unstable frames.
- **Memory:** the previous small gray image (cleared in `reset()`).
- **Parameters:** denoise method/kernel, illumination method, CLAHE clip, background kernel, threshold method, block size, C, pyramid levels, motion check, thresholds.
- **Note:** the full-size `binary` is only really computed when debug is on; otherwise it is the small binary image (nothing downstream uses it).
- **Helpers:** `utils/filters.py`, `illumination.py`, `threshold.py`, `pyramid.py`, `quality.py`.

### 2.2 grid (T2) `grid_processing/grid_processor.py`, `detection.py`
- **In:** `PreprocessOutput`. **Out:** `GridOutput`: `found`, `corners` (4x2, TL TR BR BL as seen on screen, full-frame coordinates), `homography` (frame -> grid), `warped` (gray, `rows*cell_size` x `cols*cell_size`), `rows`, `cols`, `cell_size`, `confidence`.
- **Steps:**
  1. `find_candidates`: contours of `small_binary`, keep convex quadrilaterals (not tiny, not the whole image, not extremely thin). The black frame line gives two quadrilaterals (outer and inner edge); the paper edge may give a third.
  2. For each candidate: order corners, warp the small gray image to a working rectangle, `analyze`: for every n in `min_cells..max_cells` score "ink in cell centers, gaps at cell borders" on the column and row ink profiles; best n = columns/rows; `regularity` = how good the best score is.
  3. The best 3 candidates by regularity get a full-resolution check: warp the full gray image, then `grid_confidence` = fraction of cells with ink in the center and a clear border ring. Highest wins.
  4. If confidence < `min_confidence` (0.7) -> `found = False` (this is how a text page or an empty surface is rejected).
  5. Corners scaled to full-frame coordinates, refined to sub-pixel (`cornerSubPix`, kept only if it moved < 4 px and did not lower the confidence), homography and warp recomputed.
- **Parameters:** `min_cells`, `max_cells`, `min_confidence`, `cell_size` (px per cell in the warped image), `subpixel`.
- **Debug images:** `grid: candidates` (green = best, orange = others), `grid: warped`; the Lab also draws `grid: corners on frame`.
- **Limit:** the warped image may be rotated by 90/180/270 degrees relative to the text; the controller fixes that (see 3.3).

### 2.3 reader (T3) `letter_reader/letter_reader.py`, `utils/glyph.py`, `assets/`
- **In:** `GridOutput`. **Out:** `RecognitionOutput`: for every cell a `CellReading` with the top 3 `(letter, confidence)` candidates.
- **Steps per cell:** Otsu on the whole warped grid -> crop the cell without `cell_margin` -> connected components: drop blobs touching the crop border and tiny blobs (fallback: the biggest blob) -> `normalize_glyph` (crop to bounding box, resize to 32x32 keeping aspect ratio, center, light blur) -> correlation against all templates (4 fonts x 26 letters), best font per letter -> hole count penalty (`B`=2 holes; `A D O P Q R`=1; others 0; a mismatch subtracts 0.15) -> top 3 letters, confidence clipped to 0..1.
- **Templates:** `assets/templates/<font>/<letter>.png`, generated once by `tools/generate_templates.py` from 4 Liberation fonts. If missing, the reader falls back to letters drawn with OpenCV's own fonts.
- **Empty cell** (no letter found): `E, T, A` with confidence 0.
- **Does not** try rotations; the controller does.
- **Parameters:** `cell_margin`, `use_hole_feature`, `min_confidence` (currently unused).
- **Debug image:** `reader: letters` (the warped grid with the read letters; red = confidence below 0.75). Metric: `mean_confidence`.

### 2.4 solver (T3) `word_solver/word_solver.py`
- **In:** `SolverInput` (letters + `PuzzleDefinition`). **Out:** `SolverOutput`: one `WordMatch` per word: `status` found / uncertain / missing, `cells` (first letter to last).
- **Exact search:** every start cell whose letter equals the first letter, every one of the 8 directions; first occurrence is reported (so palindromes and crossing words work).
- **Tolerant search** (only for words still missing, only words of 4+ letters, if `allow_tolerant`): allows up to `max_substitutions` cells to differ if the right letter is among that cell's 3 candidates and the cell's confidence is below `low_confidence` (0.8). Result is `"uncertain"`. It never marks a missing word as `"found"`.
- **Metrics (debug):** `found`, `uncertain` counts.

### 2.5 tracker (T4) `tracking/trackers.py`
- **In:** `TrackInput(pre, start_from)`; `start_from` is set only on the frame where tracking starts. **Out:** `TrackingOutput`: `ok`, `homography` (frame -> grid, current frame), `corners`, `quality` (0..1), `reprojection_error` (px).
- **`lk_flow` (implemented):** on start it stores the grid homography and corners and picks up to `max_points` Shi-Tomasi features inside the grid on the small gray image. Each frame: Lucas-Kanade optical flow of those points from the previous frame -> `findHomography(RANSAC)` for the frame-to-frame motion -> update `homography` and `corners` with it. Lost points are topped up with new features when fewer than half remain. `quality` = (inliers / `min_points`, capped at 1) x inlier ratio. `reprojection_error` = median distance of inliers after the fitted motion, in full-frame pixels. It composes small steps, so it **drifts slowly**; nothing corrects drift except LOST -> SEARCH.
- **`orb`:** still a stub (returns a perfect fake pose). Do not select it in the Lab for real tests.
- **Memory:** previous image, points, homography, corners (cleared in `reset()`).

### 2.6 render (T5) `ar_rendering/renderer.py`, `utils/occlusion.py`
- **In:** `RenderInput`: frame, homography (may be None), grid, solution, state name, fps, `gray` (cleaned full-size gray). **Out:** `RenderOutput.image`.
- **Overlay:** a BGRA canvas the size of the warped grid; for each found/uncertain word a thick line through the cell centers, round ends, its own color (uncertain words: half thickness). Cached; redrawn only when the solution (or size/thickness) changes.
- **Projection:** pose is smoothed over time (`pose_smoothing`), the overlay is warped with the inverse homography onto the frame and alpha-blended only where something is drawn.
- **Hand/pen:** `occlusion_mask` compares the grid image saved at READ time with the current frame warped into grid space (heavy blur, threshold `occlusion_threshold`); covered cells lose their overlay. If more than half the grid looks "covered" the mask is ignored (assumed misalignment, not a hand).
- **No pose yet** (SEARCH/LOCK/READ): only the yellow grid outline is drawn.
- **Status bar:** top: state and FPS. Bottom: the words, colored like their lines; missing words gray and struck through.
- `mirror` flips the final image for mirroring webcams.

### 2.7 Controller `controller/pipeline.py`, `voting.py`, `config.py`
See section 4. `voting.combine_readings` sums each letter's confidence over the frames and keeps the top 3.

---

## 3. The UI (the Lab: `uv run lab`)

The Lab is a **development tool**: it knows nothing about any algorithm; it builds widgets from configs and shows images.
Code: `ui/lab.py` (window), `ui/engine.py` (background thread), `ui/widgets.py`, `ui/source_dialog.py`, `ui/theme.py` (all colors).

### 3.1 Threads (why moving or resizing the window no longer freezes it)
- **`Engine` (background thread)** is the only thing that touches the camera and runs the pipelines. It processes a frame, publishes the result as `engine.latest`, and goes on.
- **The window** (Tk thread) only draws: every 30 ms it picks up the newest result. It sends commands with `engine.post(...)` (open source, play, step, reset, force state) and never waits for an algorithm.
- Dragging a splitter shows a thin line and re-lays out once on release; image panes redraw 70 ms after resizing stops.
- Paused "inspect" runs use **separate copies of the stage objects** (same configs, own memory), so inspecting never disturbs a running pipeline: you can pause, tune, and press Play again without losing the track.

### 3.2 Layout
| Area | Contents |
|------|----------|
| **Top bar** | Source chip and Words chip (both open the *Source and puzzle* window), **Play/Pause** (Space), Step, Prev, Next, Reset. Right side: state badge, fps and ms, **Debug images**, **Record**, **Force state**. |
| **Left: Pipelines** | Chips **A, B, C...** (one per pipeline), **Duplicate** (copies the selected pipeline with all its settings) and **Remove**. A summary line says what the selected pipeline changed from the defaults. |
| **Left: stages + parameters** (the biggest area) | A stage list (preprocess ... controller; a number = settings changed from default, `stub` = still fake) and the parameters of the selected stage of the selected pipeline. Changed parameters are **blue** with a **reset** link; the implementation dropdown switches the stage's implementation. |
| **Center: images** | A **View** dropdown (applies to all panes) and one pane per pipeline, side by side. Each pane header shows pipeline, state, fps and words found. Click a pane to select that pipeline. |
| **Right: Timing / Metrics / Settings** | **Timing**: ms per stage, total, fps, state, words found, one column per pipeline. **Metrics**: numbers from the stages (debug on, or inspect). **Settings**: implementation and every changed setting of every pipeline in a table; differences between pipelines are blue; *Show every setting* lists all. |
| **Source and puzzle window** | Camera (scan, backend, format), video/photo/folder, max width, words, evaluation (ground truth, confusion matrix). It closes itself after you open a source. |

### 3.3 Comparing pipelines
1. Select pipeline A, set it up, press **Duplicate** (B starts as an exact copy).
2. Select B (chip or click its pane), change an implementation or a parameter.
3. Play or Step: every pipeline processes the **same frame**; panes, timings and the Settings table show side by side.
Each pipeline has its own state machine, memory and confusion matrix. Cost grows with the number of pipelines (all run on the same background thread).

### 3.4 Two modes
1. **Inspect (paused).** Changing a stage, a parameter, an implementation or the words runs **one frame** through the stages up to the selected one, for **every pipeline** (debug always on). Changes apply 150 ms after you stop dragging.
2. **Live (Play or Step).** The full state machine, like the final app. Stage images appear in the View list only with **Debug images** ticked (slower). If a ground truth is loaded, every READ frame feeds each pipeline's confusion matrix.

Other behaviour:
- **Force state** sets every pipeline to that state. **Reset** returns all to SEARCH and rewinds files.
- Folder sources are independent photos, so the motion check is switched off for them.
- An error in a stage stops playback, names the pipeline in the status bar and prints the full traceback in the Metrics tab.
- **Record** writes the raw input frames to `recordings/*.mp4`. **Save view** writes the selected pipeline's current image to `snapshots/`.

### 3.5 The command-line app (`python -m ar_wordsearch --source 0 --words words.txt`)
`app.py`: one OpenCV window with the AR output on the camera image. Options `--mirror`, `--debug`, `--width`. Keys: `q`/Esc quit, space pause, `r` reset, `d` debug, `m` mirror, `s` snapshot. Prints the median FPS at exit.

---

## 4. How the system currently works, frame by frame

For every frame `Pipeline.process_frame` does: **preprocess always** -> the handler of the current state -> **render always** -> record the frame time.

| State | What runs | Moves to |
|-------|-----------|----------|
| **SEARCH** | `grid` | LOCK as soon as a grid is found |
| **LOCK** | `grid` | READ after `lock_frames` (5) consecutive frames whose corners moved <= `lock_tolerance_px` (3 px); back to SEARCH if the grid disappears |
| **READ** | `grid`; if the frame is stable: rotate the grid, `reader` | After `vote_frames` (5) readings: vote -> `solver` -> TRACK. Missing grid counts as a bad frame; `max_bad_frames` (5) bad frames in a row -> LOST. Unstable (blurry or moving) frames are skipped without being counted as bad. |
| **TRACK** | `tracker` only (no grid, reader or solver) | Good frame: homography updated. Bad frame (not ok, quality < 0.5 or reprojection error > 5 px): the last good homography is kept; 5 bad frames in a row -> LOST. |
| **LOST** | nothing | resets every stage and all memory, then SEARCH |

### 3.1 Orientation (done once per paper)
On the first stable READ frame the controller tries the grid in 4 rotations (`rotate_grid`), runs reader + solver on each, and keeps the rotation that finds the **most words** (`try_rotations`, on by default in v4). The same rotation is used for all following frames. `rotate_grid` also rotates the homography, so projection stays correct.

### 3.2 What is NOT done yet by the system
- No re-reading while in TRACK: if the paper is swapped or a letter changes, the system does not notice until tracking fails.
- No drift correction in TRACK.
- Reading happens only in READ; the solver runs once per paper.
- The ORB tracker is a stub.

---

## 5. What is logged and what is not

### 5.1 Shown on screen (not saved anywhere)
| Item | Where | When |
|------|-------|------|
| FSM state | Lab top bar; pane headers; status bar of the AR image | every frame |
| FPS (median of last 30 total frame times) | Lab top bar and pane headers; AR status bar | every frame |
| Per-stage time (ms) and the 66.7 ms budget | Lab Timing tab (4 updates a second) | live |
| Stage metrics (`sharpness`, `motion`, `rows`, `cols`, `confidence`, `mean_confidence`, tracker `points/quality/error_px`, solver counts, `words_drawn`) | Lab Metrics tab | **only when debug is on** (always in Inspect) |
| Stage debug images | Lab View list | only when debug is on (always in Inspect) |
| Stage errors / tracebacks | Lab status bar + Metrics tab | when a stage raises; Play is stopped |
| Source info (kind, name, size, frame count) | Lab status line; CLI prints it at start | at open |

### 5.2 Saved to disk
| File | Written by | Content |
|------|-----------|---------|
| `snapshots/<time>_<view>.png` | Lab **Save view** | the image currently in the View box |
| `snapshots/<time>.png` | CLI key `s` | the AR frame as displayed |
| `recordings/<time>.mp4` | Lab **Record input** | raw input frames (30 fps container, not the real camera rate) |
| `results/confusion_<time>.png / .csv / _errors.txt` | Lab **Save confusion** | confusion matrix, counts, most confused pairs with example cells |
| `results/reader_eval/` (`confusion.*`, `per_image.csv`, `summary.json`) | `tools/evaluate_reader.py` | per-image accuracy, grid found, grid/reader ms, summary |
| `puzzles/<name>/` (`sheet.png`, `words.txt`, `grid.txt`, `answer.txt`) | `tools/generate_puzzle.py` | test sheets with known answers |
| `assets/templates/` | `tools/generate_templates.py` | letter templates |

### 5.3 Printed to the terminal
- CLI: source line at start, `Saved <path>` on snapshots, **median FPS over the run** at exit.
- Camera drivers (e.g. `VCAMDS ...` lines, OpenCV `DSHOW ... can't be used to capture by index`) print their own noise; it is not from the project.

### 5.4 NOT logged (you need to add it if the report requires it)
- **No log file at all**: no `logging` module, nothing persisted between runs.
- No per-frame record of FPS or stage times (only the live median; the CLI prints one number at exit). The PDF's "median FPS >= 15" needs a measured number: use the CLI's exit line or add a CSV.
- No **state transition history** (when SEARCH -> LOCK -> READ -> TRACK -> LOST happened, how long each took).
- No **reprojection error** or tracking quality log (shown live only in debug; the PDF asks to measure projection accuracy at the grid corners).
- No log of how many frames ran **full detection** (the PDF asks for <= 20% in a static scene).
- No log of solver results per run (found / uncertain / missing words) and no word-by-word timing.
- No reader confidence statistics except the live `mean_confidence` metric.
- Tracebacks are shown in the UI only, not saved.
- No automatic **experiment results** (PSNR comparisons, Otsu vs adaptive, motion-blur tests, minimum cell size, maximum tilt): those scripts do not exist yet.
- `AI_LOG.md` is a manual template; nothing fills it automatically.

### 5.5 Suggested next step for logging
Add one small `RunLogger` used by `Pipeline.process_frame` that appends a row per frame to `results/run_<time>.csv`: `frame_id, state, total_ms, per-stage ms, grid_confidence, track_quality, reprojection_error, words_found`, and one line per state change. That alone gives the FPS median, detection ratio, state history and projection error for the report.
