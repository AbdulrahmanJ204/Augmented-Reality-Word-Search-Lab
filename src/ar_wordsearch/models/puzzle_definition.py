from dataclasses import dataclass


@dataclass
class PuzzleDefinition:
    puzzle_id: str
    words: list[str]  # uppercase, no empty lines
