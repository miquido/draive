from collections.abc import Mapping
from typing import Any

import pytest

from draive import ModelOutputInvalid, ModelToolRequest


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (None, {}),
        ("", {}),
        ("  ", {}),
        ("null", {}),
        ('{"x": 1}', {"x": 1}),
        ({"x": 1}, {"x": 1}),
    ],
)
def test_decoded_accepts_objects_and_empty_arguments(
    arguments: str | Mapping[str, Any] | None,
    expected: Mapping[str, Any],
) -> None:
    request = ModelToolRequest.decoded(
        "call",
        tool="echo",
        arguments=arguments,
        provider="test",
        model="model",
        meta={"key": "value"},
    )

    assert request.identifier == "call"
    assert request.tool == "echo"
    assert request.arguments == expected
    assert request.meta["key"] == "value"


# deeply nested input overflows the C stack only when the thread stack is small enough,
# otherwise the scanner reaches the end of input and reports a JSONDecodeError
@pytest.mark.parametrize(
    "arguments, reason",
    [
        ('{"x":', "Tool arguments decoding error - JSONDecodeError"),
        ("[1]", "Tool arguments are not an object - list"),
        ("1", "Tool arguments are not an object - int"),
        ("[" * 100_000, "Tool arguments decoding error - (RecursionError|JSONDecodeError)"),
    ],
)
def test_decoded_rejects_invalid_arguments(arguments: str, reason: str) -> None:
    with pytest.raises(ModelOutputInvalid, match=reason):
        ModelToolRequest.decoded(
            "call",
            tool="echo",
            arguments=arguments,
            provider="test",
            model="model",
        )
