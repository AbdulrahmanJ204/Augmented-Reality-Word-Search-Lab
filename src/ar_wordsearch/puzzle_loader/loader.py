from pathlib import Path

from ar_wordsearch.models import PuzzleDefinition

# Characters removed from a word before checking it, so "ice cream" becomes "ICECREAM".
IGNORED = " \t-'_."


def clean_word(line: str) -> str:
    return "".join(ch for ch in line.strip().upper() if ch not in IGNORED)


def parse_words(text: str, puzzle_id: str, source_name: str = "text box") -> PuzzleDefinition:
    """One word per line. Blank lines and repeated words are dropped."""
    words: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        word = clean_word(line)
        if not (word.isascii() and word.isalpha()):
            raise ValueError(f"{source_name}, line {number}: '{line.strip()}' must contain only letters A-Z")
        if word not in words:
            words.append(word)
    if not words:
        raise ValueError(f"{source_name} has no words")
    return PuzzleDefinition(puzzle_id, words)


def load_words(path: str | Path, puzzle_id: str | None = None) -> PuzzleDefinition:
    path = Path(path)
    # utf-8-sig removes the invisible marker Windows Notepad sometimes adds at the start.
    return parse_words(path.read_text(encoding="utf-8-sig"), puzzle_id or path.parent.name, path.name)