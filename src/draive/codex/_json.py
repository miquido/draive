import json
import math
from typing import Any

__all__ = ("strict_loads",)


def _reject_constant(constant: str) -> Any:
    raise ValueError(f"Invalid JSON constant {constant}")


def _finite_float(literal: str) -> float:
    value: float = float(literal)
    if not math.isfinite(value):
        raise ValueError("Invalid JSON number")

    return value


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
