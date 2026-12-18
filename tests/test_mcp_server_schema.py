from typing import Any

import pytest
from jsonschema import Draft202012Validator

from draive.mcp.server import _input_schema  # pyright: ignore[reportPrivateUsage]
from draive.tools import tool


@tool
async def add(a: int, b: int) -> str:
    """Add two numbers."""

    return str(a + b)


def test_input_schema_converts_haiway_collections_to_json_types() -> None:
    schema: Any = _input_schema(add.parameters)

    assert isinstance(schema, dict)
    assert schema["required"] == ["a", "b"]
    assert isinstance(schema["required"], list)
    assert isinstance(schema["properties"], dict)
    assert schema["properties"]["a"] == {"type": "integer"}


def test_input_schema_is_accepted_by_metaschema_validator() -> None:
    schema: Any = _input_schema(add.parameters)

    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate({"a": 1, "b": 2})


@pytest.mark.parametrize("parameters", [None, {}], ids=["none", "empty"])
def test_input_schema_of_a_tool_without_parameters(parameters: Any) -> None:
    assert _input_schema(parameters) == {"type": "object", "additionalProperties": False}


@tool
async def argumentless() -> str:
    return "done"


def test_input_schema_of_a_tool_declaring_no_arguments_is_the_recommended_form() -> None:
    assert _input_schema(argumentless.parameters) == {
        "type": "object",
        "additionalProperties": False,
    }


def test_input_schema_of_an_open_object_without_properties_is_kept() -> None:
    parameters: Any = {"type": "object", "properties": {}, "additionalProperties": True}

    assert _input_schema(parameters) == parameters


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"a": ("x", "y")}, {"a": ["x", "y"]}),
        ({"a": {"b": ("x",)}}, {"a": {"b": ["x"]}}),
        ({"a": "text"}, {"a": "text"}),
        ({"a": 1}, {"a": 1}),
    ],
)
def test_input_schema_conversion_cases(value: Any, expected: Any) -> None:
    assert _input_schema(value) == expected
