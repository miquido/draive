from collections.abc import Callable
from math import isfinite

from haiway import Verifying


def nonempty(value: str) -> str:
    if not value.strip():
        raise ValueError("Value must not be empty")
    return value


def positive_number(value: float) -> float:
    if not isfinite(value) or value <= 0:
        raise ValueError("Value has to be finite and positive")
    return value


def positive_integer(value: int) -> int:
    if value <= 0:
        raise ValueError("Value has to be positive")
    return value


def unless_none[Value](
    check: Callable[[Value], Value],
    /,
) -> Verifying[Value | None]:
    """Apply a check to a value which is set and pass None through."""

    def verified(value: Value | None) -> Value | None:
        if value is None:
            return None
        return check(value)

    return verified
