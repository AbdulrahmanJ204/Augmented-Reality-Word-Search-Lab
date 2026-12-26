# Unit tests and assignment coverage

Run the suite from the repository root:

```powershell
uv run pytest -q
```

These tests check deterministic behavior with synthetic images, sample frames, and fake pipeline
stages. They do not substitute for the live-camera and measurement experiments listed below.

## What the tests explain and verify

| Area | Test file | What is checked |
|---|---|---|
| T1: source input | `test_input_sources.py` | An image-folder source is opened through the shared source factory; metadata, resizing, sequential reads, seek, reset, and exhaustion behave consistently. A physical camera still needs a manual check. |
| T1: preprocessing | `test_preprocessor.py` | Artificial motion blur changes edges but preserves constant images; PSNR handles identical images and rejects shape mismatch; Gaussian, median, and bilateral filters expose timing/PSNR metrics; Otsu and adaptive thresholds produce valid binary images on a brightness gradient. |
| T2: grid | `test_grid_tracking.py` | Corner order, exact square and rectangular row/column counts, empty-scene rejection, center-vs-margin grid confidence, the eight-neighbor map, inverse-homography cell centers, and tracker geometry/RANSAC outlier rejection. |
| T3: reader | `test_letter_reader.py` | The template matcher returns three distinct candidates ordered by score, and the reader returns no cells when there is no detected grid. |
| T3: search | `test_word_solver.py` | Straight-line search covers eight directions, absent and repeated/crossing/palindrome words, and safe low-confidence tolerant substitutions. Optional free-path search checks bends, unique cells, multiple paths, and missing words. |
| T4: controller | `test_pipeline.py` | SEARCH -> LOCK -> READ -> TRACK transitions, multi-frame voting, skipping unstable frames, and LOST -> SEARCH recovery. |
| T5: rendering | `test_renderer.py` | Word lines, direction/uncertainty cues, projection, alpha blending, caching, pose smoothing, status bar, mirror behavior, occlusion gaps, and corner reprojection error. |
| Occlusion | `test_occlusion.py` | Synthetic clean/shadow/hand scenes exercise cell- and pixel-based masks, mask cleanup, and all selectable methods. These synthetic tests do not establish performance on real hands or lighting. |
| Saved experiments/presets | `test_experiment_recording.py`, `test_ui_presets.py` | Experiment frame records, metrics, output/debug images, preview seeking, and JSON preset round-trips/validation. These are Lab features rather than assignment core tasks. |

## What still needs real experiments

Automated tests cannot prove the assignment's empirical targets. Record and report:

1. Median processing FPS on a 1280x720 live camera and video source; include machine, source, and pipeline settings.
2. The fraction of frames doing full grid detection in a still scene (target: 20% or less), and the tracking quality when the paper moves.
3. Ten or so snapshots across rotation, distance, and lighting; measure letter accuracy and keep the images.
4. The smallest readable cell size and largest successful tilt, repeating each condition rather than selecting a single best frame.
5. Reading and tracking with about 25% of cells covered, shadows, and uneven illumination.
6. Reader confusion matrix with at least five inspected errors and the most confused letter pairs.
7. Filter comparison (Gaussian/median/bilateral): PSNR, filter time, and resulting letter-reading accuracy; compare Otsu/adaptive on uneven light.
8. Renderer corner reprojection error and the integrated live demo. A test video does not prove that the current camera path is reliable.

Keep the raw source, settings, per-frame measurements, and the snapshots together so each reported
number can be reproduced. Do not describe the optional free-path solver as a T3 straight-line
requirement; it is the separate B2 bonus.
