from ar_wordsearch.models import RecognitionOutput


def combine_readings(history: list[RecognitionOutput]) -> RecognitionOutput:
    """Combine several readings of the same grid into one.

    All readings have the same rows x cols. For each cell, decide the final letter and its
    top-3 candidates from the candidates seen across frames.
    """
    # TODO: implement
    return history[-1]   # STUB: trusts the latest frame only