"""Measures the reprojection error: the distance (pixels) between the grid corners we draw with and the true ones.

Run:  uv run python -m ar_wordsearch.ar_rendering.measure
Prints a table and saves it in results/render_reprojection.csv. The true corners are known because the
paper is simulated (testbench). Three experiments, each with several values of pose_smoothing:
    still paper      the estimated position shakes (2 px per corner): smoothing should help
    moving paper     the estimate is exact: smoothing only adds lag
    full pipeline    moving paper, position from the real Grid and Tracker stages
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from ar_wordsearch import testbench
from ar_wordsearch.ar_rendering.demo import Scene
from ar_wordsearch.ar_rendering.renderer import Renderer
from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.models import PuzzleDefinition, State

SKIP = 10  # frames ignored at the start, while the average settles


def reprojection_error(drawn: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Distance in pixels between each drawn corner and the true one. Both are (4, 2)."""
    return np.linalg.norm(drawn - true, axis=1)


def renderer_alone(scene_name: str, smoothing: float, frames: int) -> list[np.ndarray]:
    scene, stage = Scene(scene_name), Renderer()
    stage.config.pose_smoothing = smoothing
    errors = []
    for i in range(frames):
        stage.run(scene.input(i))
        true = testbench.corners_at(0 if scene_name == "shake" else i)
        errors.append(reprojection_error(stage._smoother.corners, true))
    return errors[SKIP:]


def full_pipeline(smoothing: float, frames: int) -> list[np.ndarray]:
    pipeline = Pipeline(build_stages(), PuzzleDefinition("measure", list(testbench.EXPECTED)))
    stage = pipeline.stages["render"]
    stage.config.pose_smoothing = smoothing
    source, errors = testbench.SampleSource(), []
    for i in range(frames):
        report = pipeline.process_frame(source.read())
        if report.state == State.TRACK and "tracker" in report.results:
            errors.append(reprojection_error(stage._smoother.corners, testbench.corners_at(i)))
    return errors[SKIP:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=100, help="frames per experiment, at most 150")
    parser.add_argument("--smoothing", type=float, nargs="*", default=[0.0, 0.5, 0.8])
    parser.add_argument("--out", type=Path, default=Path("results/render_reprojection.csv"))
    args = parser.parse_args()
    frames = min(args.frames, testbench.SampleSource.LENGTH)

    rows = []
    print(f"{'experiment':<16}{'smoothing':>10}{'mean px':>10}{'median px':>11}{'max px':>9}{'frames':>8}")
    for name, run in (("still paper", lambda s: renderer_alone("shake", s, frames)),
                      ("moving paper", lambda s: renderer_alone("clean", s, frames)),
                      ("full pipeline", lambda s: full_pipeline(s, frames))):
        for smoothing in args.smoothing:
            errors = np.array(run(smoothing))
            if not errors.size:
                print(f"{name:<16}{smoothing:>10}   the paper was never tracked")
                continue
            row = [name, smoothing, *(round(float(f(errors)), 2) for f in (np.mean, np.median, np.max)), len(errors)]
            rows.append(row)
            print(f"{row[0]:<16}{row[1]:>10}{row[2]:>10}{row[3]:>11}{row[4]:>9}{row[5]:>8}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "pose_smoothing", "mean_px", "median_px", "max_px", "frames"])
        writer.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
