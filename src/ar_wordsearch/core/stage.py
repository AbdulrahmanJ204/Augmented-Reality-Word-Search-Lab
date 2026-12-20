import time
from abc import ABC, abstractmethod
from typing import ClassVar, Generic, TypeVar

from .context import StageContext
from .result import StageResult

I = TypeVar("I")  # input type
O = TypeVar("O")  # output type


class Stage(ABC, Generic[I, O]):
    role: ClassVar[
        str
    ]  # which slot in the pipeline: "preprocess", "grid", "tracker"...
    name: ClassVar[str]  # this implementation's name: "default", "lk_flow", "orb"...
    Config: ClassVar[type]  # a dataclass of parameters, built with param()
    is_stub: ClassVar[bool] = False   # True while process() only returns fake data
    def __init__(self, config=None):
        self.config = config if config is not None else self.Config()

    @abstractmethod
    def process(self, inp: I, ctx: StageContext) -> StageResult[O]:
        """Implement this. Read parameters from self.config."""

    def run(self, inp: I, ctx: StageContext | None = None) -> StageResult[O]:
        """The pipeline and the Lab call this, never process() directly."""
        ctx = ctx or StageContext()
        start = time.perf_counter()
        result = self.process(inp, ctx)
        result.timing_ms = (time.perf_counter() - start) * 1000
        return result

    def reset(self) -> None:
        """Forget any memory (previous frame, tracked points). Called on Reset or source change."""

    @classmethod
    def demo_input(cls) -> I:
        """Fake but valid input, so the stage can run alone in the Lab."""
        raise NotImplementedError(f"{cls.__name__} has no demo_input")
