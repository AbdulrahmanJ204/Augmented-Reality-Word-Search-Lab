"""Measure letter-reading accuracy on photos of a sheet whose letters you know (the ~10 snapshots of T1/T3).

Run:  uv run python tools/evaluate_reader.py --images snapshots_folder --truth puzzles/demo/grid.txt --out results/reader_eval
Each image goes through preprocess -> grid -> reader (no tracking, no voting). Output:
    confusion.png / confusion.csv / confusion_errors.txt   the confusion matrix and the errors to analyse
    per_image.csv / summary.json                           accuracy and timing per image, for the report
"""
import argparse
import csv
import json
from pathlib import Path

from ar_wordsearch.controller import build_stages
from ar_wordsearch.core import StageContext
from ar_wordsearch.evaluation import ConfusionMatrix, load_truth
from ar_wordsearch.input_source.folder import IMAGE_EXTENSIONS, read_image
from ar_wordsearch.models import Frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", required=True, help="folder of photos")
    parser.add_argument("--truth", required=True, help="grid.txt")
    parser.add_argument("--out", default="results/reader_eval")
    args = parser.parse_args()

    truth = load_truth(args.truth)
    stages = build_stages()
    matrix, rows = ConfusionMatrix(), []
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    for index, path in enumerate(paths):
        image = read_image(path)
        if image is None:
            continue
        for stage in stages.values():
            stage.reset()
        ctx = StageContext()
        pre = stages["preprocess"].run(Frame(image, index, float(index), path.name), ctx)
        grid = stages["grid"].run(pre.output, ctx)
        row = {"image": path.name, "grid_found": grid.output.found, "accuracy": "", "grid_ms": round(grid.timing_ms, 1),
               "reader_ms": "", "size": ""}
        if grid.output.found:
            reading = stages["reader"].run(grid.output, ctx)
            accuracy = matrix.add(reading.output, truth, path.name)
            row.update(accuracy="" if accuracy is None else round(accuracy, 4),
                       reader_ms=round(reading.timing_ms, 1), size=f"{grid.output.rows}x{grid.output.cols}")
        rows.append(row)
        print(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if matrix.readings:
        matrix.save(out, "confusion")
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["image"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"images": len(rows), "grid_found": sum(r["grid_found"] for r in rows),
               "readings": matrix.readings, "cell_accuracy": round(matrix.accuracy, 4),
               "top_confusions": matrix.top_confusions(10)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
