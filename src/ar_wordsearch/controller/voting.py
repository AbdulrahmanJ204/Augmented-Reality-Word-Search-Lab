from ar_wordsearch.models import RecognitionOutput


from ar_wordsearch.models import CellReading, RecognitionOutput


def combine_readings(history: list[RecognitionOutput]) -> RecognitionOutput:
    """Combine several readings of the same grid into one.

    All readings have the same rows x cols. For each cell, decide the final letter and its
    top-3 candidates from the candidates seen across frames.
    """
    shape = (len(history[-1].cells), len(history[-1].cells[0]))
    readings = [h for h in history if (len(h.cells), len(h.cells[0])) == shape]
    cells = []
    for r in range(shape[0]):
        row = []
        for c in range(shape[1]):
            total: dict[str, float] = {}
            for reading in readings:                       # a letter's score = its confidence summed over frames
                for letter, confidence in reading.cells[r][c].candidates:
                    total[letter] = total.get(letter, 0.0) + confidence
            top = sorted(total.items(), key=lambda item: -item[1])[:3]
            row.append(CellReading([(letter, score / len(readings)) for letter, score in top]))
        cells.append(row)
    return RecognitionOutput(cells)
