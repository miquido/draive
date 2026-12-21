import json
import math
from collections.abc import Callable
from typing import Any

__all__ = ("strict_loads",)


def strict_loads(
    data: str | bytes | bytearray,
    /,
    *,
    object_hook: Callable[[dict[str, Any]], Any] | None = None,
    array_hook: Callable[[list[Any]], Any] | None = None,
) -> Any:
    """Parse JSON rejecting ``NaN``, ``Infinity`` and numbers overflowing to infinity.

    The hooks have the meaning `json.loads` gives them.

    Raises
    ------
    ValueError
        When the document is not valid JSON, has a non-finite number or nests deeper than the
        parser can follow.
    """
    try:
        return json.loads(
            data,
            parse_constant=_no_constant,
            parse_float=_finite_float,
            object_hook=object_hook,
            array_hook=array_hook,
        )

    # the bound of the parser is the C stack left, no limit known upfront
    except RecursionError:
        raise ValueError("JSON nested too deeply") from None


def _no_constant(
    constant: str,
    /,
) -> Any:
    raise ValueError(f"Invalid JSON constant {constant}")


def _finite_float(
    literal: str,
    /,
) -> float:
    # a number literal too large for a float parses to infinity, which no JSON encodes
    value: float = float(literal)
    if not math.isfinite(value):
        raise ValueError("Invalid JSON number")

    return value
