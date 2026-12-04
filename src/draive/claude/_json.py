from collections.abc import Mapping, Sequence
from typing import Any, TypeIs, cast

__all__ = (
    "integer_of",
    "is_integer",
    "is_number",
    "json_value",
    "mapping_of",
    "number_of",
    "sequence_of",
    "string_of",
)


def mapping_of(
    value: Any,
    /,
) -> Mapping[str, Any] | None:
    return cast(Mapping[str, Any], value) if isinstance(value, Mapping) else None


def sequence_of(
    value: Any,
    /,
) -> Sequence[Any]:
    return cast(Sequence[Any], value) if isinstance(value, list) else ()


def string_of(
    value: Any,
    /,
) -> str | None:
    return value if isinstance(value, str) else None


def is_integer(
    value: Any,
    /,
) -> TypeIs[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(
    value: Any,
    /,
) -> TypeIs[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def integer_of(
    value: Any,
    /,
) -> int:
    return value if is_integer(value) else 0


def number_of(
    value: Any,
    /,
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None

    return float(value)


def json_value(
    value: object,
    /,
) -> object:
    if isinstance(value, Mapping):
        return dict(cast(Mapping[str, Any], value))

    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return list(cast(Sequence[Any], value))

    raise TypeError(f"Unsupported setting value: {type(value).__name__}")
