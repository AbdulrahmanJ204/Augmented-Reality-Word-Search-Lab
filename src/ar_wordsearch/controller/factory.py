from ar_wordsearch import stages  # noqa: F401  (importing registers every stage)
from ar_wordsearch.core import Stage, get

DEFAULT_CHOICES = {
    "preprocess": "default",
    "grid": "default",
    "reader": "template",
    "solver": "straight lines",
    "tracker": "lk_flow",
    "render": "default",
}


def build_stages(
    choices: dict[str, str] | None = None, configs: dict[str, object] | None = None
) -> dict[str, Stage]:
    """role -> Stage instance. `choices` picks an implementation, `configs` overrides its config."""
    choices = {**DEFAULT_CHOICES, **(choices or {})}
    configs = configs or {}
    return {role: get(role, name)(configs.get(role)) for role, name in choices.items()}
