"""How a stage declares its tunable parameters, and how the Lab discovers them."""
from dataclasses import dataclass, field, fields
from typing import Any, get_type_hints


def param(default, *, minimum=None, maximum=None, step=None, choices=None, help="", group=""):
    """A config field with UI hints. Use it instead of dataclasses.field in configs."""
    return field(default=default, metadata={
        "minimum": minimum, "maximum": maximum, "step": step,
        "choices": choices, "help": help, "group": group,
    })


@dataclass
class ParamSpec:
    name: str
    type: type
    default: Any
    minimum: float | None
    maximum: float | None
    step: float | None
    choices: list | None
    help: str
    group: str = ""


def describe(config_cls) -> list[ParamSpec]:
    """List the parameters of a config dataclass. The Lab builds widgets from this."""
    hints = get_type_hints(config_cls)
    return [
        ParamSpec(
            name=f.name, type=hints[f.name], default=f.default,
            minimum=f.metadata.get("minimum"), maximum=f.metadata.get("maximum"),
            step=f.metadata.get("step"), choices=f.metadata.get("choices"),
            help=f.metadata.get("help", ""), group=f.metadata.get("group", ""),
        )
        for f in fields(config_cls)
    ]