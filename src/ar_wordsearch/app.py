"""The single-command application:  python -m ar_wordsearch --source 0 --words words.txt

Keys: q / Esc quit, space pause, r reset, d debug on/off, m mirror on/off, s save a snapshot.
"""
import argparse
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.core import StageContext
from ar_wordsearch.input_source import open_source
from ar_wordsearch.puzzle_loader.loader import load_words

WINDOW = "AR Word Search"


def draw_debug(image: np.ndarray, report, warped: np.ndarray | None) -> None:
    """Stage timings (top left) and the rectified grid (bottom right), drawn on the same window."""
    y = 60
    for role, result in report.results.items():
        cv2.putText(image, f"{role}: {result.timing_ms:.1f} ms", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 1, cv2.LINE_AA)
        y += 20
    if warped is not None:
        h, w = image.shape[:2]
        side = min(220, h // 3)
        small = cv2.cvtColor(cv2.resize(warped, (side, side)), cv2.COLOR_GRAY2BGR)
        image[h - side - 110:h - 110, w - side - 10:w - 10] = small


def run(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ar_wordsearch", description="Real-time AR word search solver")
    parser.add_argument("--source", default="0", help="camera index (0), video file, or image folder")
    parser.add_argument("--words", required=True, help="text file, one word per line")
    parser.add_argument("--mirror", action="store_true", help="for webcams that mirror the image")
    parser.add_argument("--debug", action="store_true", help="show stage timings and the rectified grid")
    parser.add_argument("--width", type=int, default=1280, help="shrink inputs wider than this (0 = no limit)")
    args = parser.parse_args(argv)

    puzzle = load_words(args.words)
    pipeline = Pipeline(build_stages(), puzzle)
    pipeline.stages["render"].config.mirror = args.mirror
    debug = args.debug
    paused, warped, last_report = False, None, None
    fps_log: list[float] = []

    with open_source(args.source, args.width) as source:
        info = source.info()
        pipeline.stages["preprocess"].config.check_motion = info.kind != "folder"
        print(f"{info.kind} {info.name} {info.width}x{info.height}; words: {', '.join(puzzle.words)}")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        while True:
            if not paused:
                frame = source.read()
                if frame is None:
                    break
                report = pipeline.process_frame(frame, StageContext(debug=debug))
                last_report = report
                fps_log.append(report.total_ms)
                grid = report.results.get("grid")
                if grid is not None and grid.output.found:
                    warped = grid.output.warped
            if last_report is None:
                continue
            image = last_report.image.copy()
            if debug:
                draw_debug(image, last_report, warped)
            cv2.imshow(WINDOW, image)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("r"):
                pipeline.reset()
                warped = None
            elif key == ord("d"):
                debug = not debug
            elif key == ord("m"):
                config = pipeline.stages["render"].config
                config.mirror = not config.mirror
            elif key == ord("s"):
                Path("snapshots").mkdir(exist_ok=True)
                path = Path("snapshots") / f"{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imencode(".png", image)[1].tofile(str(path))
                print(f"Saved {path}")
    cv2.destroyAllWindows()
    if fps_log:
        print(f"Median {1000.0 / median(fps_log):.1f} FPS over {len(fps_log)} frames "
              f"(pipeline time only; the course asks for at least 15)")
