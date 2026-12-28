import time
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

import pytest
from haiway import Missing

from draive.mcp._schema import SchemaRejected, ToolSchemas, _children, tool_parameters
from draive.mcp.types import (
    MCP_SCHEMA_DEPTH_LIMIT,
    MCP_SCHEMA_SUBSCHEMA_LIMIT,
    MCP_SCHEMA_VALUE_LIMIT,
    MCPTool,
)


def _schemas(
    input_schema: Mapping[str, Any],
    output_schema: Mapping[str, Any] | None = None,
) -> ToolSchemas:
    return ToolSchemas.of(
        MCPTool(
            name="tool",
            input_schema=input_schema,
            output_schema=Missing if output_schema is None else output_schema,
        )
    )


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(element) for key, element in value.items()}  # pyright: ignore[reportUnknownVariableType]

    if isinstance(value, tuple):
        return [_plain(element) for element in value]  # pyright: ignore[reportUnknownVariableType]

    return value


def _parameters(schema: Mapping[str, Any]) -> Any:
    return _plain(_schemas(schema).parameters)


def _nested_items(levels: int) -> dict[str, Any]:
    # every level is one subschema below the one before, one JSON level each
    schema: dict[str, Any] = {"type": "string"}
    for _ in range(levels):
        schema = {"type": "array", "items": schema}

    return schema


def _with_subschemas(count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {f"p{index}": {"type": "string"} for index in range(count)},
    }


# --- translation, kept from tests/test_mcp_tools.py ---


def test_mcp_tool_parameters_skip_undeclared_schema_keys() -> None:
    assert _parameters(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Arguments",
            "type": "object",
            "properties": {
                "query": {"type": "string", "title": "Query", "minLength": 1},
                "limit": {
                    "anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}],
                    "default": None,
                    "title": "Limit",
                },
            },
            "required": ["query"],
            "additionalProperties": True,
        }
    ) == {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        },
        "required": ["query"],
        "additionalProperties": False,
    }


def test_mcp_tool_parameters_inline_definitions() -> None:
    assert _parameters(
        {
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}, "title": "Items"},
                "main": {"$ref": "#/definitions/Item", "description": "Main item"},
            },
            "required": ["items"],
            "$defs": {
                "Item": {
                    "type": "object",
                    "title": "Item",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"],
                }
            },
            "definitions": {"Item": {"type": "string"}},
        }
    ) == {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"],
                    "additionalProperties": False,
                },
            },
            "main": {"type": "string", "description": "Main item"},
        },
        "required": ["items"],
        "additionalProperties": False,
    }


def test_mcp_tool_parameters_anchor_recursive_definitions() -> None:
    assert _parameters(
        {
            "type": "object",
            "properties": {
                "root": {"$ref": "#/$defs/Node"},
                "other": {"$ref": "#/$defs/Node"},
            },
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
                    },
                }
            },
        }
    ) == {
        "type": "object",
        "properties": {
            "root": {
                "type": "object",
                "properties": {"children": {"type": "array", "items": {"$ref": "#Node"}}},
                "additionalProperties": False,
                "$anchor": "Node",
            },
            "other": {"$ref": "#Node"},
        },
        "additionalProperties": False,
    }


def test_mcp_tool_parameters_translate_composition_keywords() -> None:
    assert _parameters(
        {
            "type": "object",
            "properties": {
                "choice": {"oneOf": [{"const": "a"}, {"type": "integer"}]},
                "wrapped": {"allOf": [{"type": "string"}], "description": "Wrapped"},
            },
        }
    ) == {
        "type": "object",
        "properties": {
            "choice": {"anyOf": [{"enum": ["a"]}, {"type": "integer"}]},
            "wrapped": {"type": "string", "description": "Wrapped"},
        },
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        pytest.param({}, (2, 2), id="counts_left_out"),
        pytest.param({"minItems": 1}, (1, 2), id="minimum_kept"),
        pytest.param({"minItems": 2, "maxItems": 2}, (2, 2), id="counts_stated"),
        pytest.param({"maxItems": 5}, (2, 2), id="maximum_above_the_positions"),
        pytest.param({"minItems": 1, "maxItems": 5}, (1, 2), id="range_above_the_positions"),
        pytest.param({"maxItems": 1}, (1, 1), id="maximum_below_the_positions"),
    ],
)
def test_mcp_tool_parameters_state_the_length_of_closed_tuples(
    declared: Mapping[str, int],
    expected: tuple[int, int],
) -> None:
    parameters: Any = tool_parameters(
        "tool",
        {
            "type": "object",
            "properties": {
                "pair": {
                    "type": "array",
                    "prefixItems": [{"type": "integer"}, {"type": "string"}],
                    "items": False,
                    **declared,
                }
            },
            "required": ["pair"],
        },
    )

    pair: Any = parameters["properties"]["pair"]
    assert (pair["minItems"], pair["maxItems"]) == expected


def test_mcp_tool_parameters_count_referenced_tuples_after_composition() -> None:
    parameters: Any = tool_parameters(
        "tool",
        {
            "type": "object",
            "$defs": {
                "Pair": {
                    "type": "array",
                    "prefixItems": [{"type": "integer"}, {"type": "string"}],
                    "items": False,
                    "minItems": 0,
                }
            },
            "properties": {"pair": {"$ref": "#/$defs/Pair", "maxItems": 1}},
            "required": ["pair"],
        },
    )

    pair: Any = parameters["properties"]["pair"]
    assert (pair["minItems"], pair["maxItems"]) == (0, 1)


def test_mcp_tool_parameters_merge_root_composition_arguments() -> None:
    assert _parameters(
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
            "allOf": [
                {"properties": {"b": {"type": "integer"}}, "required": ["b"]},
            ],
            "oneOf": [
                {
                    "properties": {"q": {"type": "string"}, "n": {"type": "integer"}},
                    "required": ["q", "n"],
                },
                {
                    "properties": {"id": {"type": "integer"}, "n": {"type": "integer"}},
                    "required": ["id", "n"],
                },
            ],
        }
    ) == {
        "type": "object",
        "properties": {
            "b": {"type": "integer"},
            "a": {"type": "string"},
            "q": {"type": "string"},
            "n": {"type": "integer"},
            "id": {"type": "integer"},
        },
        "required": ["b", "a", "n"],
        "additionalProperties": False,
    }


def test_mcp_tool_parameters_translate_multi_branch_all_of_and_reference_siblings() -> None:
    assert _parameters(
        {
            "type": "object",
            "allOf": [
                {"properties": {"a": {"$ref": "#/$defs/A"}}, "required": ["a"]},
                {"properties": {"b": {"type": "string", "title": "B"}}},
            ],
            "properties": {"c": {"$ref": "#/$defs/A", "description": "C"}},
            "$defs": {"A": {"type": "object", "properties": {"x": {"type": "string"}}}},
        }
    ) == {
        "type": "object",
        "properties": {
            "a": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
            },
            "b": {"type": "string"},
            "c": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
                "description": "C",
            },
        },
        "required": ["a"],
        "additionalProperties": False,
    }


def test_mcp_tool_parameters_keep_every_alternative_of_root_branches() -> None:
    assert _parameters(
        {
            "type": "object",
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"mode": {"const": "search"}, "q": {"type": "string"}},
                    "required": ["mode", "q"],
                },
                {
                    "type": "object",
                    "properties": {"mode": {"const": "get"}, "id": {"type": "integer"}},
                    "required": ["mode", "id"],
                },
            ],
        }
    ) == {
        "type": "object",
        "properties": {
            "mode": {"anyOf": [{"enum": ["search"]}, {"enum": ["get"]}]},
            "q": {"type": "string"},
            "id": {"type": "integer"},
        },
        "required": ["mode"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "schema",
    [
        # a closed tuple requiring more items than its positions accepts no array
        {
            "type": "object",
            "properties": {
                "pair": {
                    "type": "array",
                    "prefixItems": [{"type": "integer"}, {"type": "string"}],
                    "items": False,
                    "minItems": 3,
                }
            },
        },
        # references which do not resolve to a definition
        {"type": "object", "properties": {"a": {"$ref": "#/$defs/Missing"}}, "$defs": {}},
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A/properties/b"}},
            "$defs": {"A": {"type": "object", "properties": {"b": {"type": "string"}}}},
        },
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/properties/b"}, "b": {"type": "string"}},
        },
        # schemas which can not be combined without changing their meaning
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/S", "type": "integer"}},
            "$defs": {"S": {"type": "string"}},
        },
        {
            "type": "object",
            "properties": {},
            "anyOf": [{"properties": {"a": {"type": "string"}}}],
            "oneOf": [{"properties": {"b": {"type": "string"}}}],
        },
        {"type": "object", "properties": {"a": {"const": "a", "enum": ["b"]}}},
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A", "oneOf": [{"type": "object"}]}},
            "$defs": {"A": {"type": "object", "properties": {"x": {"type": "string"}}}},
        },
        {"type": "object", "additionalProperties": {"type": "string"}},
        {"type": "string"},
        # keywords which accept what the translation does not
        {"type": "object", "patternProperties": {"^a": {"type": "string"}}},
        {
            "type": "object",
            "properties": {
                "a": {"type": "object", "patternProperties": {"^a": {"type": "string"}}}
            },
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "unevaluatedProperties": {"type": "string"},
        },
        # names a dropped subschema evaluates, which the closed translation refuses
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "if": {"required": ["a"]},
            "then": {"properties": {"b": {"type": "string"}}},
            "unevaluatedProperties": False,
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "if": {"properties": {"b": {"const": 1}}, "required": ["b"]},
            "unevaluatedProperties": False,
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "dependentSchemas": {"a": {"properties": {"b": {"type": "string"}}}},
            "unevaluatedProperties": False,
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "allOf": [{"if": {"required": ["a"]}, "then": {"properties": {"b": {}}}}],
            "unevaluatedProperties": False,
        },
        {
            "type": "object",
            "anyOf": [
                {
                    "properties": {"k": {"const": "x"}},
                    "if": {"required": ["k"]},
                    "then": {"properties": {"b": {"type": "string"}}},
                }
            ],
            "unevaluatedProperties": False,
        },
        # malformed schemas
        {"type": "object", "properties": True},
        {"type": "object", "properties": {"q": {"type": "string"}}, "required": "q"},
        {"type": "object", "properties": {"x": {"allOf": [{"required": 3}], "required": ["a"]}}},
        {"type": "object", "properties": {"x": {}}},
        # a definition referencing only itself
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"$ref": "#/$defs/A"}},
        },
    ],
)
def test_mcp_tool_parameters_refuse_schemas_which_can_not_be_translated(
    schema: Mapping[str, Any],
) -> None:
    with pytest.raises(SchemaRejected):
        tool_parameters("tool", schema)


# --- schema limits ---


@pytest.mark.parametrize(
    ("levels", "accepted"),
    [(MCP_SCHEMA_DEPTH_LIMIT, True), (MCP_SCHEMA_DEPTH_LIMIT + 1, False)],
    ids=["at_the_limit", "over_the_limit"],
)
def test_schemas_nested_deeper_than_the_limit_are_rejected(
    levels: int,
    accepted: bool,
) -> None:
    nested: dict[str, Any] = {"type": "object", "properties": {"a": _nested_items(levels - 1)}}

    if accepted:
        _schemas(nested)

    else:
        with pytest.raises(SchemaRejected, match="inputSchema nests deeper than 32 levels"):
            _schemas(nested)


@pytest.mark.parametrize(
    ("count", "accepted"),
    [(MCP_SCHEMA_SUBSCHEMA_LIMIT, True), (MCP_SCHEMA_SUBSCHEMA_LIMIT + 1, False)],
    ids=["at_the_limit", "over_the_limit"],
)
def test_schemas_with_more_subschemas_than_the_limit_are_rejected(
    count: int,
    accepted: bool,
) -> None:
    schema: dict[str, Any] = _with_subschemas(count)

    if accepted:
        _schemas(schema)

    else:
        with pytest.raises(SchemaRejected, match="inputSchema holds more than 1024 subschemas"):
            _schemas(schema)


def test_subschemas_of_every_applicator_count_against_the_limit() -> None:
    # 1025 subschemas spread over keywords the translation ignores
    schema: dict[str, Any] = {
        "type": "object",
        "not": {"type": "null"},
        "$defs": {f"d{index}": {"type": "string"} for index in range(512)},
        "patternProperties": {f"^p{index}$": {"type": "string"} for index in range(512)},
    }

    with pytest.raises(SchemaRejected, match="more than 1024 subschemas"):
        _schemas(schema)


def test_a_huge_schema_is_rejected_without_walking_all_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    walked: list[str] = []

    def children(key: str, value: Any, /) -> Any:
        walked.append(key)
        return _children(key, value)

    monkeypatch.setattr("draive.mcp._schema._children", children)

    with pytest.raises(SchemaRejected, match="more than 1024 subschemas"):
        _schemas(_with_subschemas(200_000))

    # the keywords of the root alone, none of the properties it holds
    assert walked == ["type", "properties"]


def test_definitions_expanding_past_the_limits_are_rejected() -> None:
    # every definition references the next one twice: 2^24 schemas once inlined
    definitions: dict[str, Any] = {
        f"D{index}": {
            "type": "object",
            "properties": {
                "a": {"$ref": f"#/$defs/D{index + 1}"},
                "b": {"$ref": f"#/$defs/D{index + 1}"},
            },
        }
        for index in range(24)
    }
    definitions["D24"] = {"type": "string"}

    started: float = time.monotonic()
    with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
        tool_parameters(
            "tool",
            {
                "type": "object",
                "properties": {"root": {"$ref": "#/$defs/D0"}},
                "$defs": definitions,
            },
        )

    assert time.monotonic() - started < 1.0


def _enum_properties(properties: int, members: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {f"p{index}": {"$ref": "#/$defs/E"} for index in range(properties)},
        "$defs": {"E": {"enum": list(range(members))}},
    }


@pytest.mark.parametrize(
    ("properties", "members"),
    [(100, 1_000), (500, 60_000)],
    ids=["small", "large"],
)
def test_values_repeated_by_inlining_past_the_limit_are_rejected_fast(
    properties: int,
    members: int,
) -> None:
    # every property inlines the enum again, the translated values exceed the limit
    schema: dict[str, Any] = _enum_properties(properties, members)

    started: float = time.monotonic()
    with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
        tool_parameters("tool", schema)

    # a bound loose enough for a loaded machine; the refusal itself is the proof
    assert time.monotonic() - started < 2.0


def test_a_large_default_inlined_by_a_chain_of_definitions_is_rejected() -> None:
    # every definition references the next one twice: 64 copies of the default once inlined
    definitions: dict[str, Any] = {
        f"D{index}": {
            "type": "object",
            "properties": {
                "a": {"$ref": f"#/$defs/D{index + 1}"},
                "b": {"$ref": f"#/$defs/D{index + 1}"},
            },
        }
        for index in range(6)
    }
    definitions["D6"] = {"type": "array", "default": list(range(2_000))}

    with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
        tool_parameters(
            "tool",
            {
                "type": "object",
                "properties": {"root": {"$ref": "#/$defs/D0"}},
                "$defs": definitions,
            },
        )


@pytest.mark.parametrize(
    ("members", "accepted"),
    # the schema around the enum holds 4 values: type, properties, a and enum
    [(MCP_SCHEMA_VALUE_LIMIT - 4, True), (MCP_SCHEMA_VALUE_LIMIT - 3, False)],
    ids=["at_the_limit", "over_the_limit"],
)
def test_schemas_with_more_values_than_the_limit_are_rejected(
    members: int,
    accepted: bool,
) -> None:
    schema: dict[str, Any] = _enum_properties(1, members)

    if accepted:
        assert len(_parameters(schema)["properties"]["p0"]["enum"]) == members

    else:
        with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
            _schemas(schema)


@pytest.mark.parametrize("keyword", ["description", "x-note"])
def test_long_texts_repeated_by_inlining_past_the_limit_are_rejected(keyword: str) -> None:
    # few values, but 500 copies of a 1 MB text would reach the model
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {f"p{index}": {"$ref": "#/$defs/T"} for index in range(500)},
        "$defs": {"T": {"type": "string", keyword: "x" * 1_000_000}},
    }

    with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
        tool_parameters("tool", schema)


def test_long_keys_repeated_by_inlining_past_the_limit_are_rejected() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {f"p{index}": {"$ref": "#/$defs/T"} for index in range(200)},
        "$defs": {"T": {"type": "object", "properties": {"k" * 1_000_000: {"type": "string"}}}},
    }

    with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
        tool_parameters("tool", schema)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", **{f"k{index}": 0 for index in range(20_000)}, "allOf": [{}] * 1_000},
        {
            "type": "object",
            "properties": {f"p{index}": {"type": "string"} for index in range(100)},
            "allOf": [{}] * 900,
        },
        {
            "type": "object",
            "required": [f"r{index}" for index in range(20_000)],
            "allOf": [{"required": ["z"]}] * 1_000,
        },
    ],
    ids=["keys", "properties", "required"],
)
def test_branches_combined_with_many_members_past_the_limit_are_rejected_fast(
    schema: dict[str, Any],
) -> None:
    # every branch is combined with all the members gathered before it
    started: float = time.monotonic()
    with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
        tool_parameters("tool", schema)

    # a bound loose enough for a loaded machine; the refusal itself is the proof
    assert time.monotonic() - started < 2.0


def test_definitions_repeating_values_within_the_limit_are_kept() -> None:
    countries: list[str] = [f"C{index:03}" for index in range(250)]
    parameters: Any = _parameters(
        {
            "type": "object",
            "properties": {
                "billing": {"$ref": "#/$defs/Address"},
                "shipping": {"$ref": "#/$defs/Address"},
                "origin": {"$ref": "#/$defs/Country"},
            },
            "required": ["billing"],
            "$defs": {
                "Country": {"type": "string", "enum": countries, "default": "C000"},
                "Address": {
                    "type": "object",
                    "properties": {
                        "street": {"type": "string", "examples": ["Main 1", "High 2"]},
                        "country": {"$ref": "#/$defs/Country"},
                    },
                    "required": ["street", "country"],
                },
            },
        }
    )

    assert parameters["properties"]["origin"] == {"type": "string", "enum": countries}
    assert parameters["properties"]["shipping"]["properties"]["country"]["enum"] == countries
    assert parameters["required"] == ["billing"]


@pytest.mark.parametrize(
    ("references", "accepted"),
    [(31, True), (32, True), (33, False), (500, False)],
)
def test_reference_chains_count_toward_the_depth_limit(references: int, accepted: bool) -> None:
    # the root references d0, every definition the next one, the last is the arguments object
    definitions: dict[str, Any] = {
        f"d{index}": {"$ref": f"#/$defs/d{index + 1}"} for index in range(references - 1)
    }
    definitions[f"d{references - 1}"] = {"type": "object"}
    schema: dict[str, Any] = {"$ref": "#/$defs/d0", "$defs": definitions}

    if accepted:
        _schemas(schema)

    else:
        with pytest.raises(SchemaRejected, match="exceeds the schema limits once translated"):
            _schemas(schema)


def test_subschemas_of_other_dialects_count_against_the_limits() -> None:
    # draft 3 `extends`, a keyword of no dialect the walk knows keywords of
    nested: dict[str, Any] = {"type": "object"}
    for _ in range(100):
        nested = {"type": "object", "extends": nested}

    with pytest.raises(SchemaRejected, match="inputSchema nests deeper than 32 levels"):
        _schemas({"$schema": "http://json-schema.org/draft-03/schema#", **nested})


def test_the_tool_parameters_keep_every_pattern() -> None:
    long: str = "^" + "a?" * 1000 + "$"
    parameters: Any = _parameters(
        {
            "type": "object",
            "properties": {
                f"p{index}": {"type": "string", "pattern": long} for index in range(200)
            },
        }
    )

    assert len(parameters["properties"]) == 200
    assert all(entry["pattern"] == long for entry in parameters["properties"].values())


# --- references ---


@pytest.mark.parametrize(
    "reference",
    ["https://evil.example/s.json", "s.json", "", "#/$defs/A#https://evil.example"],
    ids=["absolute", "relative", "empty", "local"],
)
def test_references_to_no_definition_are_rejected(reference: str) -> None:
    # never fetched: the translation inlines definitions of the schema only
    with pytest.raises(SchemaRejected, match="not a definition"):
        _schemas(
            {
                "type": "object",
                "properties": {"a": {"$ref": reference}},
                "$defs": {"A": {"type": "string"}},
            }
        )


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"a": {"type": "object", "default": {"$ref": "#/b"}}}},
        {"type": "object", "properties": {"a": {"type": "object", "const": {"$ref": "x"}}}},
        {"type": "object", "properties": {"a": {"enum": [{"$ref": "x"}, "y"]}}},
        {"type": "object", "properties": {"a": {"type": "object", "examples": [{"$ref": "#A"}]}}},
        {
            "type": "object",
            "properties": {"$ref": {"type": "string"}, "$anchor": {"type": "string"}},
        },
    ],
    ids=["default", "const", "enum", "examples", "property_name"],
)
def test_values_and_property_names_looking_like_references_are_kept(
    schema: dict[str, Any],
) -> None:
    assert _parameters(schema)["type"] == "object"


def _nested_value(levels: int) -> Any:
    value: Any = "v"
    for _ in range(levels):
        value = [value]

    return value


@pytest.mark.parametrize("keyword", ["default", "const", "enum", "examples", "x-extension"])
def test_values_nesting_deeper_than_python_recurses_are_kept(keyword: str) -> None:
    # values are no subschemas, the schema limits do not bound them
    value: Any = _nested_value(2000)
    parameters: Any = _parameters(
        {
            "type": "object",
            "properties": {
                "a": {"type": "array", keyword: [value] if keyword == "enum" else value}
            },
        }
    )

    assert "a" in parameters["properties"]


def test_values_shaped_as_closed_tuples_are_kept() -> None:
    # only subschemas get the item counts of a closed tuple
    value: dict[str, Any] = {"prefixItems": [1, 2], "items": False, "minItems": 5}
    assert _parameters(
        {"type": "object", "properties": {"a": {"enum": [value], "default": value}}}
    )["properties"]["a"] == {"enum": [value]}


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"a": {"x": {"$anchor": []}}}},
        {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"a": {"$anchor": []}},
        },
    ],
    ids=["unknown_keyword", "dialect_without_anchors"],
)
def test_anchors_which_are_no_strings_skip_at_most_their_tool(schema: dict[str, Any]) -> None:
    # never an exception which would fail the whole listing
    with suppress(SchemaRejected):
        _schemas(schema)


# --- schemas of the server are not checked beyond their translation ---


@pytest.mark.parametrize(
    "input_schema",
    [
        {"type": "object", "properties": {"a": {"type": "array", "uniqueItems": True}}},
        {"type": "object", "properties": {"a": {"enum": list(range(10_000))}}},
        {"type": "object", "properties": {"a": {"type": ["string"] * 100}}},
        {"$schema": "https://example.com/custom", "type": "object"},
        {"type": "object", "not": {"$ref": "https://evil.example/s.json"}},
        {
            "type": "object",
            "unevaluatedProperties": False,
            "properties": {"a": {"type": "object", "unevaluatedProperties": False}},
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "dependencies": {"a": ["b"]},
        },
        {"type": "object", "properties": {"a": {"type": "string"}}, "unevaluatedProperties": True},
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "if": {"required": ["a"]},
            "then": {"properties": {"b": {"type": "string"}}},
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "dependencies": {"a": {"properties": {"b": {"type": "string"}}}},
        },
        {"type": "object", "properties": {"a": {"type": "object", "$dynamicRef": "#node"}}},
        {
            "type": "object",
            "properties": {
                "a": {
                    "type": "array",
                    "prefixItems": [{"type": "string"}],
                    "unevaluatedItems": {"type": "string"},
                }
            },
        },
        {
            "type": "object",
            "properties": {"country": {"type": "string"}, "code": {"type": "string"}},
            "allOf": [
                {
                    "if": {"properties": {"country": {"const": "US"}}},
                    "then": {"properties": {"code": {"pattern": "^[0-9]{5}$"}}},
                },
            ],
        },
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "if": {"properties": {"a": {"const": "x"}}},
            "then": {"required": ["b"]},
            "else": {"properties": {"b": {"const": "y"}}},
        },
        {"type": "object", "properties": {"a": {"type": "string"}}, "if": {"required": ["a"]}},
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "dependentSchemas": {"a": {"required": ["b"]}},
        },
    ],
    ids=[
        "unique_items",
        "wide_enum",
        "wide_type",
        "unknown_dialect",
        "remote_reference_outside_the_translation",
        "nested_unevaluated",
        "required_dependencies",
        "open_unevaluated",
        "conditional_declaring_more",
        "dependent_schema",
        "dynamic_reference",
        "unevaluated_items",
        "conditionals_of_all_of",
        "constraining_conditional",
        "lone_if",
        "constraining_dependent_schema",
    ],
)
def test_input_schemas_are_not_checked_beyond_their_translation(
    input_schema: dict[str, Any],
) -> None:
    assert _schemas(input_schema).parameters is not None


@pytest.mark.parametrize(
    "output_schema",
    [
        _nested_items(MCP_SCHEMA_DEPTH_LIMIT + 10),
        _with_subschemas(MCP_SCHEMA_SUBSCHEMA_LIMIT + 1),
        {"$schema": "https://example.com/custom"},
        {"$ref": "https://evil.example/s.json"},
        {"type": "array", "uniqueItems": True},
        {
            "$defs": {"n": {"properties": {"a": {"$ref": "#/$defs/n"}}, "anyOf": [{"$ref": "#"}]}},
            "$ref": "#/$defs/n",
        },
        {"type": 7},
    ],
    ids=[
        "deep",
        "wide",
        "unknown_dialect",
        "remote_reference",
        "unique_items",
        "branching_recursion",
        "invalid",
    ],
)
def test_output_schemas_are_not_used(output_schema: dict[str, Any]) -> None:
    _schemas({"type": "object"}, output_schema)


# --- x-mcp-header ---


def test_annotated_arguments_become_headers() -> None:
    schemas: ToolSchemas = _schemas(
        {
            "type": "object",
            "properties": {
                "region": {"type": "string", "x-mcp-header": "Region"},
                "count": {"type": "integer", "x-mcp-header": "Count"},
                "dry": {"type": "boolean", "x-mcp-header": "Dry"},
                "absent": {"type": "string", "x-mcp-header": "Absent"},
                "nothing": {"type": "string", "x-mcp-header": "Nothing"},
                "nested": {
                    "type": "object",
                    "properties": {"zone": {"type": "string", "x-mcp-header": "Zone"}},
                },
                "plain": {"type": "string"},
            },
        }
    )

    assert schemas.headers(
        {
            "region": "us-west1",
            "count": 3,
            "dry": False,
            "nothing": None,
            "nested": {"zone": "a"},
            "plain": "p",
        }
    ) == {
        "Mcp-Param-Region": "us-west1",
        "Mcp-Param-Count": "3",
        "Mcp-Param-Dry": "false",
        "Mcp-Param-Zone": "a",
    }


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"n": {"type": "number", "x-mcp-header": "N"}}},
        {"type": "object", "properties": {"n": {"type": "object", "x-mcp-header": "N"}}},
        {"type": "object", "properties": {"n": {"x-mcp-header": "N"}}},
        {"type": "object", "properties": {"n": {"type": "string", "x-mcp-header": "N a"}}},
        {"type": "object", "properties": {"n": {"type": "string", "x-mcp-header": ""}}},
        {"type": "object", "properties": {"n": {"type": "string", "x-mcp-header": 1}}},
        {
            "type": "object",
            "properties": {
                "a": {"type": "string", "x-mcp-header": "Name"},
                "b": {"type": "string", "x-mcp-header": "name"},
            },
        },
        {"type": "object", "x-mcp-header": "Root"},
        {
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "string", "x-mcp-header": "A"}},
        },
        {
            "type": "object",
            "properties": {
                "a": {"type": "array", "items": {"type": "string", "x-mcp-header": "A"}}
            },
        },
    ],
    ids=[
        "number",
        "object",
        "untyped",
        "no_token",
        "empty",
        "no_string",
        "repeated",
        "root",
        "definition",
        "items",
    ],
)
def test_invalid_header_annotations_are_rejected(schema: Mapping[str, Any]) -> None:
    with pytest.raises(SchemaRejected, match="x-mcp-header"):
        _schemas(schema)


# --- translation of recursive definitions ---


@pytest.mark.parametrize(
    "first",
    [
        {"$ref": "#/$defs/Node", "required": ["name"]},
        {"allOf": [{"$ref": "#/$defs/Node"}], "required": ["name"]},
        {"$ref": "#/$defs/Node", "allOf": [{"required": ["name"]}]},
    ],
    ids=["reference_sibling", "all_of_sibling", "all_of_branch"],
)
def test_constraints_next_to_a_recursive_definition_are_refused(first: Mapping[str, Any]) -> None:
    # anchored where it is inlined first, what is combined into it would apply wherever the
    # definition recurs
    with pytest.raises(SchemaRejected, match="constrains a recursive definition"):
        tool_parameters(
            "tool",
            {
                "type": "object",
                "properties": {"first": first, "second": {"$ref": "#/$defs/Node"}},
                "$defs": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "next": {"$ref": "#/$defs/Node"},
                        },
                    }
                },
            },
        )


def test_a_description_next_to_a_recursive_definition_is_kept() -> None:
    parameters: Any = tool_parameters(
        "tool",
        {
            "type": "object",
            "properties": {"first": {"$ref": "#/$defs/Node", "description": "First"}},
            "$defs": {"Node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/Node"}}}},
        },
    )

    assert parameters["properties"]["first"]["description"] == "First"
    assert "required" not in parameters["properties"]["first"]


# --- server text in messages ---

_FORGED: str = "x\nWARNING forged log line " + "y" * 200


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"a": {"$ref": f"#/$defs/{_FORGED}"}}, "$defs": {}},
        {
            "type": "object",
            "allOf": [
                {"properties": {_FORGED: {"type": "string"}}},
                {"properties": {_FORGED: {"type": "integer"}}},
            ],
        },
        {"type": "object", "properties": {_FORGED: {"type": "number", "x-mcp-header": "A"}}},
    ],
    ids=["reference", "property", "header"],
)
def test_rejections_quote_server_text_escaped_and_short(schema: Mapping[str, Any]) -> None:
    with pytest.raises(SchemaRejected) as rejection:
        _schemas(schema)

    assert "\n" not in str(rejection.value)
    assert "WARNING" in str(rejection.value)  # still says what it rejects
    assert len(str(rejection.value)) < 200
