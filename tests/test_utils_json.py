import pytest

from draive.utils._json import strict_loads


@pytest.mark.parametrize("document", ["NaN", "Infinity", "-Infinity", '{"a": 1e999}', "[-1e999]"])
def test_strict_loads_rejects_non_finite_numbers(document: str) -> None:
    with pytest.raises(ValueError):
        strict_loads(document)


@pytest.mark.parametrize(
    "document",
    ["[" * 2_000_000 + "]" * 2_000_000, '{"a":' * 2_000_000 + "1" + "}" * 2_000_000],
    ids=["deep-array", "deep-object"],
)
def test_strict_loads_reports_a_nesting_too_deep_as_invalid(document: str) -> None:
    with pytest.raises(ValueError, match="nested too deeply"):
        strict_loads(document)


def test_strict_loads_applies_the_hooks() -> None:
    assert strict_loads(
        b'{"a": [1, 2.5, {"b": []}]}',
        object_hook=lambda value: tuple(sorted(value.items())),
        array_hook=tuple,
    ) == (("a", (1, 2.5, (("b", ()),))),)
