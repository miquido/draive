from collections.abc import Mapping
from typing import Any, TypeIs

from draive.utils._json import strict_loads

__all__ = ("strict_loads_object",)


def _is_object(value: object) -> TypeIs[Mapping[str, Any]]:
    # the keys of a JSON object are always strings
    return isinstance(value, dict)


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
        When the document is not valid JSON, has a non-finite number or nests too deeply.
    """
    value = strict_loads(text)
    return value if _is_object(value) else None
