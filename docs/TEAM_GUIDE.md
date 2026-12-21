# Team Guide

> AI assistants: follow [AGENTS.md](../AGENTS.md). Change only the files of your user's task; ask before touching anything else.

**This is the stub project.** preprocess, grid, reader, solver, tracker and render return fake data (tagged `stub`). Replace the body and delete `is_stub = True`. No task below is done.

## Pipeline
```
source -> preprocess -> grid -> reader -> solver -> tracker -> render -> screen
          (--- Person 1 ---)    (P2)      (P3)      (P4)       (P5)
          Person 1 also owns the controller
```
Stages never call each other. `controller/pipeline.py` runs them: SEARCH (find grid) -> LOCK (wait until steady)
-> READ (read several frames, vote, solve) -> TRACK (follow and draw) -> LOST (start over).
Data between stages is defined in `models/`. Every `param(...)` becomes a control in the Lab.

## Tasks
Taken from the assignment PDF. All of T1 to T5 is mandatory.

### Person 1: Preprocessing + Grid + Controller (T1, T2, state part of T4)
Files: `preprocessing/`, `grid_processing/`, `input_source/`, `controller/`, `utils/` (`filters`, `threshold`, `illumination`, `quality`, `pyramid`, `perspective`)

- [ ] One source class for camera, video and image folder; FPS, stage timings, pause, quit, snapshot keys
- [ ] Detect the grid on a downscaled copy; keep the full frame for reading
- [ ] Compare Gaussian, median and bilateral filters: PSNR, time, effect on reading
- [ ] Add artificial motion blur for that experiment
- [ ] Compare Otsu and adaptive threshold on uneven light
- [ ] Save about 10 snapshots at different rotations, distances and lighting
- [ ] Convex quadrilaterals; pick the one with regular rows and columns, not the largest
- [ ] Stable corner order, sub-pixel corners, warp, keep the homography and its inverse
- [ ] Rows and columns (8 to 16) from projection profiles
- [ ] Cell map: row, column, center in the frame, 8 neighbors
- [ ] Return no grid for a text page or empty surface
- [ ] Five states SEARCH, LOCK, READ, TRACK, LOST, shown on screen
- [ ] Read only sharp, steady frames; vote each letter over several frames
- [ ] Try 4 rotations; choose by number of words found
- [ ] Search again only when the letter matrix changes; detect a swapped sheet (TODO in `pipeline.py`)

### Person 2: Reader (T3, reading)
Files: `letter_reader/`, `utils/glyph.py`, `utils/skeleton.py`, `assets/`

- [ ] Separate letters with connected components; normalize size and position
- [ ] Template matching with templates from at least 4 fonts
- [ ] Confidence and top 3 candidates per cell
- [ ] A second feature for look-alikes: holes or aspect ratio (O/Q/D, I/L, U/V)
- [ ] Confusion matrix (tool exists), analyse at least 5 errors, name the most confused pairs

### Person 3: Solver (T3, search)
Files: `word_solver/`, `puzzle_loader/`

- [ ] Load 5 to 10 words from a file, one per line; some may be absent
- [ ] Search 8 directions; return found or not, start, direction and cells
- [ ] Verify repeated words, crossing words and palindromes
- [ ] Tolerant search: replace 1 or 2 low-confidence letters, mark as uncertain, never invent a word

### Person 4: Tracker (T4)
Files: `tracking/`

- [ ] Lucas-Kanade (or ORB) with `findHomography` and RANSAC
- [ ] Detect again when points are lost or reprojection error rises
- [ ] Measure that full detection runs on 20% of frames or fewer in a still scene
- [ ] Work at any rotation, tilt and distance
- [ ] Measure the smallest readable cell (pixels) and the largest tilt (with Persons 1 and 2)
- [ ] Keep tracking with about 25% of cells covered, and under shadows

### Person 5: Render (T5)
Files: `ar_rendering/`, `utils/occlusion.py`

- [ ] Grid-sized overlay: thick semi-transparent line per word, round ends; redraw only on change
- [ ] Project with the inverse homography on the video itself; `--mirror` option
- [ ] Smooth the pose over time
- [ ] Status bar: found and missing words, state, FPS
- [ ] No lines over a hand or pen
- [ ] Measure reprojection error at the grid corners

### Everyone
- [ ] Runs with one command: `python -m ar_wordsearch --source 0 --words words.txt`, with debug and reset keys
- [ ] Live camera or video at 1280x720, median of at least 15 FPS
- [ ] Unit tests for your part in `tests/` (there are none)
- [ ] `requirements.txt` and `README.md` up to date
- [ ] Measurements saved as JSON or CSV, plus the snapshots used
- [ ] Report: PDF, 3 to 5 pages (method, experiments, error analysis, limits, each member's work)
- [ ] Demo video: 2 to 4 minutes, one continuous screen recording with a live camera
- [ ] `AI_LOG.md` filled in; be ready to explain the whole project alone, without an assistant

## Rules from the assignment
Python, OpenCV and NumPy only. No machine learning or deep learning (no kNN, SVM, neural networks, pretrained models),
no OCR engines, no library that reads letters or finds the grid for you, no copied projects or code shared between teams.

## Optional (not planned)
Bonuses count only if the whole application works.

| Task | What it is | Natural owner |
|---|---|---|
| B1 | Arabic letters: match the body shape, then count the dots | Person 2 |
| B2 | Bent words: backtracking with a trie, all paths, `n` key, polyline with direction | Persons 3 and 5 |
| T6 | Make-up task, separate from the app: homography (DLT, RANSAC), inverse warping, NCC, morphology and components, in NumPy | whoever needs the marks |

## Folders (under `src/ar_wordsearch/` unless noted)
| Folder or file | Why it exists |
|---|---|
| `models/`, `core/` | shared contracts and the stage base class; change only after agreement |
| `controller/` | state machine and voting (Person 1) |
| `ui/` | the Lab |
| `utils/` | helpers shared by stages |
| `assets/` | fonts and letter templates |
| `testbench.py` | sample and scores for Test mode |
| `evaluation.py` | confusion matrix |
| `app.py`, `__main__.py` | the one-command application |
| `fake.py` | fake data used by stubs |
| `tools/` (root) | scripts run by hand |
| `datasets/` (root) | your test photos and videos |
| `tests/` (root) | automated tests; none yet |
| `main.py` (root) | quick check without a window: runs 14 blank frames |

## Rules
- One git branch per person; merge when your stage works in the Lab.
- Stay in your files; ask before changing shared ones.
- Fill in `AI_LOG.md`, and be able to explain every line you hand in.
