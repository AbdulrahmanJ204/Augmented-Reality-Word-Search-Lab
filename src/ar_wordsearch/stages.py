"""Importing this module registers every stage. Add one line when you add a stage file."""
from .preprocessing import preprocessor      # noqa: F401
from .grid_processing import grid_processor  # noqa: F401
from .letter_reader import letter_reader     # noqa: F401
from .word_solver import word_solver , free_path_solver        # noqa: F401
from .tracking import trackers, lk , orb               # noqa: F401
from .ar_rendering import renderer           # noqa: F401