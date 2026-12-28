# AR Word Search

A real-time, classical computer-vision application that detects a printed word-search grid with a webcam or video, recognizes its letters, finds the requested words, and overlays the matches on the paper.

The project is implemented in Python with OpenCV and NumPy. It follows a classical-CV pipeline: no OCR engines, machine-learning classifiers, neural networks, or pretrained models are used.

> **Known limitations:**
>
> - The system still needs parameter tuning.
> - It currently fails on 16 × 16 grids.

## How it works

```text
video source
  -> preprocessing
  -> grid detection and perspective warp
  -> letter recognition
  -> eight-direction word search
  -> grid tracking
  -> AR rendering
```

The controller moves through `SEARCH`, `LOCK`, `READ`, `TRACK`, and `LOST` states. Letter readings can be accumulated and voted over multiple frames before the solution is accepted.

## Requirements

- Windows, Linux, or macOS
- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for environment and command management
- A webcam, video file, or folder of input images
- OpenCV and NumPy, managed by `pyproject.toml`

The project's current dependencies are:

- `numpy`
- `opencv-contrib-python`
- `matplotlib`
- `pytest` and `pillow` for development

## Setup

From the project root:

```powershell
uv sync
```

This creates the virtual environment and installs the project and development dependencies.

To verify the package starts without opening a window, run:

```powershell
uv run python main.py
```

## Open the Lab

The interactive Lab lets you inspect stages, run test modes, tune parameters, compare pipeline variants, and record experiments:

```powershell
uv run lab
```

The Lab also supports presets, experiment recording and replay, test sources, debug images, timing metrics, and per-stage parameter controls.

See [docs/UI_AND_TESTING.md](docs/UI_AND_TESTING.md) for the Lab workflow and test-mode instructions.

## Run the application

The application needs a puzzle word file containing one capital word per line:

```text
CAMERA
PIXEL
MISSING
GRID
```

Run from the project root:

```powershell
uv run python -m ar_wordsearch --source 0 --words puzzles/demo/words.txt
```

You can also use the installed command:

```powershell
uv run ar-wordsearch --source 0 --words puzzles/demo/words.txt
```

### Input sources

```powershell
# Webcam
uv run python -m ar_wordsearch --source 0 --words words.txt

# Video file
uv run python -m ar_wordsearch --source video.mp4 --words words.txt

# Folder of images
uv run python -m ar_wordsearch --source .\datasets\images --words words.txt
```

For mirrored webcam output:

```powershell
uv run python -m ar_wordsearch --source 0 --words words.txt --mirror
```

Show stage timings and the rectified grid with:

```powershell
uv run python -m ar_wordsearch --source 0 --words words.txt --debug
```

### Application keys

| Key | Action |
|---|---|
| `q` or `Esc` | Quit |
| `Space` | Pause or resume |
| `r` | Reset the controller |
| `d` | Toggle debug information |
| `m` | Toggle mirrored rendering |
| `s` | Save a PNG snapshot to `snapshots/` |

## Generate a puzzle

Create a printable word-search sheet and matching text files:

```powershell
uv run python tools/generate_puzzle.py --seed 1 --out puzzles/demo
```

Useful options include `--size 8..16` and `--words WORD1 WORD2 WORD3`. The generated folder contains:

- `grid.txt` — the expected letter grid
- `words.txt` — words to search for
- `answer.txt` — generated answer information

## Tests

> **Verification status:** the unit tests still need to be verified against the current implementation and environment.

Run the automated test suite:

```powershell
uv run pytest -q
```

Run one test module while developing a stage:

```powershell
uv run pytest -q tests/test_grid_tracking.py
```

The tests cover source handling, preprocessing, grid geometry, tracking, reading, solver behavior, controller transitions, rendering, occlusion, and Lab recording/preset features. Synthetic tests do not replace live-camera measurements.

More test coverage and the required real-world experiments are documented in [tests/README.md](tests/README.md).

## Project layout

```text
src/ar_wordsearch/
├── app.py                  # command-line application
├── __main__.py             # python -m entry point
├── controller/             # state machine and pipeline execution
├── preprocessing/          # image cleanup and denoising
├── input_source/           # camera, video, and image-folder input
├── grid_processing/        # grid detection and perspective mapping
├── letter_reader/          # template-based letter recognition
├── word_solver/            # eight-direction and tolerant search
├── tracking/               # frame-to-frame grid tracking
├── ar_rendering/           # projected overlay and status rendering
├── puzzle_loader/          # word-list loading
├── models/                 # shared stage and pipeline contracts
├── core/                   # stage interfaces
├── ui/                     # interactive Lab
├── utils/                  # shared geometry and image helpers
└── assets/                 # generated and static resources

tests/                      # automated tests
tools/                      # puzzle, template, and reader utilities
docs/                       # team and testing documentation
puzzles/                    # generated puzzles (not tracked by git)
datasets/                   # local test images and videos
experiments/                # Lab experiment recordings
snapshots/                  # saved application snapshots
```

## Team tasks

The assignment is divided into five mandatory tasks:

1. **Person 1 — Input, preprocessing, grid detection, controller**
2. **Person 2 — Letter reader and templates**
3. **Person 3 — Puzzle loading and word search**
4. **Person 4 — Grid tracking**
5. **Person 5 — AR rendering and occlusion**

Stage ownership and implementation rules are listed in [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md). Shared contracts under `core/` and `models/` should be changed only after team agreement.

## Required measurements and reports

For a complete course submission, record:

- 1280×720 live-camera and video FPS; include the median and pipeline settings
- grid-detection frequency in a still scene
- reading accuracy across rotation, distance, and lighting
- Gaussian, median, and bilateral filter PSNR and timing comparisons
- Otsu versus adaptive-threshold results
- reader confusion matrices and the five most useful recognition errors
- smallest readable cell size and largest reliable tilt
- tracking with partial occlusion and shadows
- renderer corner reprojection error
- a 2–4 minute live-camera demo
- a 3–5 page project report

Keep experiment data, source settings, snapshots, and generated outputs together so all measurements can be reproduced.

## Assignment and development documentation

- [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md) — team roles and implementation checklist
- [docs/UI_AND_TESTING.md](docs/UI_AND_TESTING.md) — Lab and test workflow
- [docs/CV_Lecture_Guide.md](docs/CV_Lecture_Guide.md) — course-facing implementation notes
- [AI_LOG.md](AI_LOG.md) — required AI-assistant usage log
- [assignment_text.txt](assignment_text.txt) — original project brief
