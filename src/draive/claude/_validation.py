import math
from collections.abc import Callable

from haiway import Missing, Verifying

__all__ = (
    "not_negative_number",
    "positive_integer",
    "positive_number",
    "unless_missing",
)


def not_negative_number(
    value: float,
) -> float:
    if not math.isfinite(value) or value < 0:
        raise ValueError("Value has to be a finite number which is not negative")

    return value


def positive_number(
    value: float,
) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Value has to be a finite positive number")

    return value


def positive_integer(
    value: int,
) -> int:
    if value < 1:
        raise ValueError("Value has to be at least 1")

    return value


def unless_missing[Value](
    check: Callable[[Value], Value],
    /,
) -> Verifying[Value | Missing]:
    """Apply a check to a value which is set and pass a missing one through."""

    def verified(
        value: Value | Missing,
    ) -> Value | Missing:
        if value is Missing:
            return Missing

        return check(value)

    return verified
