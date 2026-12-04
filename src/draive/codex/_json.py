import json
import math
from collections.abc import Mapping
from typing import Any, TypeIs

__all__ = (
    "strict_loads",
    "strict_loads_object",
)


def _reject_constant(constant: str) -> Any:
    raise ValueError(f"Invalid JSON constant {constant}")


def _finite_float(literal: str) -> float:
    value: float = float(literal)
    if not math.isfinite(value):
        raise ValueError("Invalid JSON number")

    return value


def _is_object(value: object) -> TypeIs[Mapping[str, Any]]:
    # the keys of a JSON object are always strings
    return isinstance(value, dict)


def strict_loads(
    text: str | bytes,
    /,
) -> Any:
    """Parse JSON rejecting ``NaN``, ``Infinity`` and numbers overflowing to infinity.

    Parameters
    ----------
    text
        JSON document to parse.

    Returns
    -------
    Any
        Parsed value.

    Raises
    ------
    ValueError
        When the document is not valid JSON or has a non-finite number.
    """
    return json.loads(
        text,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def strict_loads_object(
    text: str | bytes,
    /,
) -> Mapping[str, Any] | None:
    """Parse a JSON object rejecting ``NaN``, ``Infinity`` and numbers overflowing to infinity.

    Parameters
    ----------
    text
        JSON document to parse.

    Returns
    -------
    Mapping[str, Any] | None
        Parsed object, ``None`` when the document is valid JSON, but not an object.

    Raises
    ------
    ValueError
        When the document is not valid JSON or has a non-finite number.
    """
    value = strict_loads(text)
    return value if _is_object(value) else None
