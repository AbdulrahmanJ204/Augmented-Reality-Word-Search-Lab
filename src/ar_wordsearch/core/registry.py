from .stage import Stage

_stages: dict[str, dict[str, type[Stage]]] = {}   # role -> name -> class


def register(cls: type[Stage]) -> type[Stage]:
    """Class decorator: @register above a Stage subclass makes the Lab and pipeline see it."""
    _stages.setdefault(cls.role, {})[cls.name] = cls
    return cls


def names(role: str) -> list[str]:
    return list(_stages.get(role, {}))


def get(role: str, name: str) -> type[Stage]:
    return _stages[role][name]