"""Test-sheet generator: makes a printable word search (image + word list + answer key).

Run:  uv run python tools/generate_puzzle.py --size 12 --words CAMERA PIXEL HOMOGRAPHY --out puzzles/demo
Output (in the --out folder):
    sheet.png     print it (or show it on a screen) in front of the camera
    words.txt     load it in the Lab with "Load file..."
    grid.txt      the true letters, one row per line (ground truth for the confusion matrix)
    answer.txt    where every word is: WORD row col direction  (use it to check the Solver)
Uses only OpenCV and NumPy. Without --words a default list is used.
"""
import argparse
import random
import string
from pathlib import Path

import cv2
import numpy as np

DIRECTIONS = {"E": (0, 1), "W": (0, -1), "S": (1, 0), "N": (-1, 0),
              "SE": (1, 1), "NW": (-1, -1), "NE": (-1, 1), "SW": (1, -1)}
DEFAULT_WORDS = ["CAMERA", "PIXEL", "VISION", "GRID", "CORNER", "FILTER", "TRACK", "LETTER"]


def build(size: int, words: list[str], rng: random.Random):
    grid = [[""] * size for _ in range(size)]
    answers = []
    for word in sorted(words, key=len, reverse=True):
        for _ in range(500):
            name = rng.choice(list(DIRECTIONS))
            dr, dc = DIRECTIONS[name]
            r, c = rng.randrange(size), rng.randrange(size)
            cells = [(r + dr * i, c + dc * i) for i in range(len(word))]
            if all(0 <= y < size and 0 <= x < size and grid[y][x] in ("", ch)
                   for (y, x), ch in zip(cells, word)):
                for (y, x), ch in zip(cells, word):
                    grid[y][x] = ch
                answers.append((word, r, c, name))
                break
        else:
            raise SystemExit(f"Could not place {word}: use a bigger --size")
    for row in grid:
        for x, ch in enumerate(row):
            if not ch:
                row[x] = rng.choice(string.ascii_uppercase)
    return grid, answers


def draw(grid, words, cell: int = 70, margin: int = 90) -> np.ndarray:
    size = len(grid)
    side = size * cell
    page_w = side + 2 * margin
    page_h = side + 2 * margin + 60 + 40 * ((len(words) + 3) // 4)
    page = np.full((page_h, page_w, 3), 255, np.uint8)
    cv2.putText(page, "WORD SEARCH", (margin, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    top = margin
    cv2.rectangle(page, (margin, top), (margin + side, top + side), (0, 0, 0), 6)    # the black Grid Frame
    for r in range(size):
        for c in range(size):
            (w, h), _ = cv2.getTextSize(grid[r][c], cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)
            x = margin + c * cell + (cell - w) // 2
            y = top + r * cell + (cell + h) // 2
            cv2.putText(page, grid[r][c], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    y = top + side + 60
    for i, word in enumerate(words):
        cv2.putText(page, word, (margin + (i % 4) * (side // 4), y + (i // 4) * 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=12, help="8 to 16")
    parser.add_argument("--words", nargs="*", default=DEFAULT_WORDS)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default="puzzles/demo")
    args = parser.parse_args()
    words = [w.upper() for w in args.words]
    grid, answers = build(args.size, words, random.Random(args.seed))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", draw(grid, words))[1].tofile(str(out / "sheet.png"))
    (out / "words.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    (out / "grid.txt").write_text("\n".join("".join(row) for row in grid) + "\n", encoding="utf-8")
    (out / "answer.txt").write_text(
        "\n".join(f"{w} row={r} col={c} dir={d}" for w, r, c, d in answers) + "\n", encoding="utf-8")
    print(f"Saved sheet.png, words.txt, grid.txt, answer.txt in {out}")


if __name__ == "__main__":
    main()
