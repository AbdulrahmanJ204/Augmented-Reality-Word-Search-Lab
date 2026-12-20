from dataclasses import dataclass


@dataclass
class StageContext:
    """Per-call settings that are not algorithm parameters."""

    debug: bool = False  # Lab sets True, Demo leaves False
