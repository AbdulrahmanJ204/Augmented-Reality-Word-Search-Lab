# Team Guide: understand the project in 10 minutes and split the work

## 1. Run it
```shell
uv sync
uv run lab                 # or: uv run python -m ar_wordsearch.ui
uv run python tools/generate_puzzle.py --seed 1 --out puzzles/demo   # makes a test sheet + words.txt + answer.txt
```
In the Lab: choose a camera from the **Camera** list (press **Refresh** if it is empty) and it starts live.
For a video or photos use **Video / image...** or **Folder...**. Load `words.txt` with **Load file...**.

## 2. The one idea you need
The whole program is a **pipeline of 6 stages**. Each stage is one class with one job. Stages never call each other;
only `controller/pipeline.py` calls them, in this order, and decides what happens next (the state machine).

```
Source -> preprocess -> grid -> reader -> solver -> tracker -> render -> screen
 (T1)       (T1)        (T2)    (T3)      (T3)       (T4)      (T5)
```

| State  | What the controller does                                      |
|--------|----------------------------------------------------------------|
| SEARCH | run `grid` until a grid is found                               |
| LOCK   | wait until the grid corners are steady for a few frames        |
| READ   | run `reader` on several stable frames, vote, run `solver`      |
| TRACK  | run `tracker` to keep the homography; `render` draws the words |
| LOST   | tracking failed: forget everything, go back to SEARCH          |

Every stage has: an **input model** and **output model** (`models/`), a **Config** of tunable parameters
(they appear automatically as sliders in the Lab), and a `process()` method. **Right now the stages are stubs**
(marked `[STUB]` in the Lab): they return fake data from `fake.py`, so the whole app already runs end to end.
Your job is to replace the stub body with the real algorithm and delete `is_stub = True`.

## 3. Folder map
```
src/ar_wordsearch/
  models/            the data passed between stages (dataclasses). Change them only after telling everybody.
  core/              Stage base class, param(), registry. Do not touch.
  input_source/      camera / video / image folder, same interface        (Person 1)
  preprocessing/     preprocessor.py                                      (Person 1)
  grid_processing/   grid_processor.py, detection.py                      (Person 2)
  letter_reader/     letter_reader.py                                     (Person 3)
  word_solver/       word_solver.py                                       (Person 4)
  tracking/          trackers.py                                          (Person 5)
  ar_rendering/      renderer.py                                          (Person 5)
  controller/        pipeline.py (state machine), voting.py, config.py    (Person 4, others ask first)
  utils/             small shared helpers: filters, threshold, perspective, glyph, skeleton, occlusion...
  ui/                the Lab window (lab.py, widgets.py)                  (Person 1, small changes only)
  puzzle_loader/     reads the words file                                 (Person 4)
  assets/            fonts and generated letter templates                 (Person 3)
tools/               generate_puzzle.py (test sheets), generate_templates.py (letter templates)
```

## 4. Who does what (5 people; with 4, give Person 4's work to Persons 3 and 5)

| # | Task | Files | Done when |
|---|------|-------|-----------|
| 1 | **T1 Video + Preprocessing**: gray, denoise (compare Gaussian/Median/Bilateral with PSNR), Otsu vs Adaptive threshold, blur/motion check (`is_stable`), FPS and timing, 10 snapshots | `preprocessing/`, `utils/filters.py`, `threshold.py`, `illumination.py`, `quality.py`, `input_source/` | letters are clear in `preprocess:` views, report in the Lab |
| 2 | **T2 Grid**: contours, quadrilateral candidates, pick the one with regular letter rows (not the biggest), corner ordering, sub-pixel, warp, rows/cols from projection profile, reject "no grid" | `grid_processing/`, `utils/perspective.py`, `pyramid.py` | `grid.found`, `warped`, `rows`, `cols`, `homography` correct on tilted photos |
| 3 | **T3a Letter reader**: connected components, normalize, templates from 4 fonts, top-3 candidates + confidence, holes / aspect ratio for O Q D, I L, confusion matrix | `letter_reader/`, `utils/glyph.py`, `skeleton.py`, `assets/`, `tools/generate_templates.py` | confusion matrix + 5 analysed errors |
| 4 | **T3b Solver + Controller**: 8-direction search, tolerant search with next candidates, orientation by words found, voting over frames, FSM thresholds, words file | `word_solver/`, `controller/`, `puzzle_loader/` | `answer.txt` of a generated sheet is reproduced |
| 5 | **T4/T5 Tracking + AR drawing**: LK optical flow / feature tracking for the homography, drift check, colored lines through cell centers with inverse homography, smoothing, status bar, do not draw over hand/pen | `tracking/`, `ar_rendering/`, `utils/occlusion.py` | lines stay glued to the paper while it moves |

Everyone also writes their part of `AI_LOG.md` (required by the course) and must be able to explain every line in the oral discussion.

## 5. Working rules (so merges stay painless)
1. **One person per folder.** Stay inside your files. Need a change in someone else's folder or in `models/`? Ask first.
2. **Work against the contract, not against the others.** You do not need the previous stage to be finished: it returns fake data until it is.
   Test your stage alone: select it in the Lab, tune the sliders, look at its `role: name` debug images (add them with `ctx.debug` and `StageResult(debug_images={...})`).
3. **New implementation, not a rewrite**: you may add a second class with another `name` (e.g. `name = "adaptive"`), register it, and switch between them in the Lab combobox to compare. Add a line in `stages.py` only for a new file.
4. **Every tunable number is a `param(...)` in the stage's Config**, never a magic number in the code.
5. **Performance**: the full pipeline must stay under 66 ms per frame (15 FPS). The Lab shows each stage's ms. Turn "Debug images" off to measure the real FPS.
6. Use git: one branch per person, merge to `main` when your stage works in the Lab.
7. Integration order: T1 -> T2 -> T3a -> T3b -> T4/T5. Meet when each one lands and run the whole Lab on a printed sheet.

## 6. Where does the "quiz / puzzle generator" go?
`tools/generate_puzzle.py` (already included). It is a development tool, not part of the pipeline: it builds a word search sheet with a known
answer (`answer.txt`) so everybody can test with a sheet whose solution they know. Anyone can use it; Person 4 owns it.

## 8. Evaluation tools (for the report)
- Lab: **Ground truth...** (load `grid.txt`), Play or inspect the `reader` stage, open the view **reader: confusion matrix**; **Save confusion** writes `results/confusion_*.png/.csv/_errors.txt`.
- `tools/evaluate_reader.py`: the same on a folder of snapshots, plus `per_image.csv` and `summary.json`.
- `uv run python -m ar_wordsearch --source 0 --words words.txt`: the one-command application (`--debug`, `--mirror`, keys q/space/r/d/m/s).
