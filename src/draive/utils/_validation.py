import math
from collections.abc import Callable, Mapping, Sequence
from os.path import isabs

from haiway import BasicValue, Missing, Verifying

__all__ = (
    "absolute_path",
    "absolute_paths",
    "nonempty",
    "not_negative_number",
    "object_schema",
    "positive_integer",
    "positive_number",
    "unless_missing",
    "unless_none",
)


def nonempty(
    value: str,
) -> str:
    if not value.strip():
        raise ValueError("Value must not be empty")

    return value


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


def object_schema(
    value: Mapping[str, BasicValue],
) -> Mapping[str, BasicValue]:
    if value.get("type") != "object":
        raise ValueError("Value has to be a JSON Schema of an object")

    return value


def absolute_path(
    value: str,
) -> str:
    if not isabs(value):
        raise ValueError(f"Path '{value}' has to be absolute")

    return value


def absolute_paths(
    value: Sequence[str],
) -> Sequence[str]:
    for path in value:
        absolute_path(path)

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


def unless_none[Value](
    check: Callable[[Value], Value],
    /,
) -> Verifying[Value | None]:
    """Apply a check to a value which is set and pass None through."""

    def verified(
        value: Value | None,
    ) -> Value | None:
        if value is None:
            return None

        return check(value)

    return verified
