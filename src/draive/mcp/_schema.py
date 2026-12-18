import json
import re
from collections.abc import Mapping, Sequence
from typing import Final, Self, final

from haiway import BasicValue, ValidationError

from draive.mcp.types import (
    HTTP_TOKEN,
    MCP_SCHEMA_DEPTH_LIMIT,
    MCP_SCHEMA_SUBSCHEMA_LIMIT,
    MCP_SCHEMA_VALUE_LIMIT,
    PARAMETER_HEADER_PREFIX,
    MCPTool,
)
from draive.models import ModelToolFunctionSpecification, ModelToolParametersSpecification

__all__ = (
    "SchemaRejected",
    "ToolSchemas",
    "tool_parameters",
)

# Keywords whose value is one subschema, a sequence or a mapping of them, in any dialect;
# `items` is a sequence of schemas in drafts before 2020-12
_SINGLE_SUBSCHEMA: Final[frozenset[str]] = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SUBSCHEMA_SEQUENCE: Final[frozenset[str]] = frozenset(
    {"allOf", "anyOf", "items", "oneOf", "prefixItems"}
)
_SUBSCHEMA_MAPPING: Final[frozenset[str]] = frozenset(
    {"$defs", "definitions", "dependencies", "dependentSchemas", "patternProperties"}
)
# keywords holding values, never evaluated as schemas in any dialect
_DATA_KEYWORDS: Final[frozenset[str]] = frozenset({"const", "default", "enum", "examples"})
# server text quoted in a message, longer text is cut
_QUOTED_LENGTH: Final[int] = 64
# characters of a text counted as one value against MCP_SCHEMA_VALUE_LIMIT
_TEXT_VALUE_LENGTH: Final[int] = 64
_PLAIN_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_\-]{1,64}")
_HEADER_ANNOTATION: Final[str] = "x-mcp-header"
# the property types a header may mirror; a number has no portable text form (FR-38)
_HEADER_TYPES: Final[frozenset[str]] = frozenset({"boolean", "integer", "string"})
_DEFINITIONS: Final[Mapping[str, str]] = {
    "$defs": "#/$defs/",
    "definitions": "#/definitions/",
}
# annotations without an equivalent in the specification, dropped wherever they appear
_DROPPED_KEYWORDS: Final[frozenset[str]] = frozenset(
    ("$comment", "$defs", "$id", "$schema", "definitions", "title")
)
# keywords of the specification holding subschemas, a mapping of them in `properties`
_SPECIFICATION_SUBSCHEMAS: Final[frozenset[str]] = frozenset(
    ("additionalProperties", "anyOf", "items", "prefixItems", "properties", "propertyNames")
)
# in-place subschemas the translation drops, which only constrain what is accepted; the names
# they evaluate count for `unevaluatedProperties` though
_ANNOTATING_KEYWORDS: Final[frozenset[str]] = frozenset(
    ("$dynamicRef", "$recursiveRef", "dependencies", "dependentSchemas", "else", "if", "then")
)
_STRUCTURAL_KEYWORDS: Final[frozenset[str]] = frozenset(
    ("additionalProperties", "enum", "items", "prefixItems", "properties", "required", "type")
)
_ANCHOR_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][-A-Za-z0-9._]*$")

type _Properties = tuple[str, ...]
# the name or index of a subschema within its keyword, None for the one subschema of a keyword
type _Position = str | int | None


@final
class SchemaRejected(Exception):
    """A remote tool schema the client does not use; the text says why, quoting no value."""


@final
class ToolSchemas:
    """The tool parameters and parameter headers of one remote tool (FR-38, FR-59, FR-75).

    Built by ``of``, which rejects a tool whose ``inputSchema`` exceeds the schema limits, can
    not be translated into tool parameters or annotates parameters with invalid headers. Neither
    the arguments nor the results of a call are validated against the schemas of the server: the
    server validates its own input, the model sees its error, and ``structuredContent`` is
    passed through as received.
    """

    __slots__ = ("_headers", "parameters")

    @classmethod
    def of(
        cls,
        tool: MCPTool,
        /,
    ) -> Self:
        """Translate the ``inputSchema`` of ``tool``.

        Raises
        ------
        SchemaRejected
            When the tool can not be used, with the reason.
        """
        input_schema: dict[str, BasicValue] = _plain_object(tool.input_schema)
        headers: Mapping[_Properties, str] = _headers(_positions(input_schema))
        return cls(
            parameters=tool_parameters(tool.name, input_schema),
            headers=headers,
        )

    def __init__(
        self,
        *,
        parameters: ModelToolParametersSpecification,
        headers: Mapping[_Properties, str],
    ) -> None:
        self.parameters: ModelToolParametersSpecification = parameters
        self._headers: Mapping[_Properties, str] = headers

    def headers(
        self,
        arguments: Mapping[str, BasicValue],
        /,
    ) -> Mapping[str, str]:
        """The ``Mcp-Param-<name>`` headers of the annotated arguments present (FR-38).

        The values are not encoded yet: the transport encodes every header (FR-37).
        """
        headers: dict[str, str] = {}
        for path, name in self._headers.items():
            value: BasicValue = arguments
            for key in path:
                value = value.get(key) if isinstance(value, Mapping) else None

            match value:
                case bool():  # a bool is an int to python, not to json
                    headers[f"{PARAMETER_HEADER_PREFIX}{name}"] = "true" if value else "false"

                case str() | int() | float():
                    headers[f"{PARAMETER_HEADER_PREFIX}{name}"] = str(value)

                case _:
                    pass  # absent or null, no header

        return headers


def tool_parameters(
    name: str,
    input_schema: Mapping[str, BasicValue],
    /,
) -> ModelToolParametersSpecification:
    """Translate an ``inputSchema`` into tool parameters.

    Raises
    ------
    SchemaRejected
        When the schema can not be translated without changing what it accepts.
    """
    # server schemas carry keywords the specification does not declare (`default`,
    # `minimum`...), decoding skips them while validating the rest, arguments stay closed
    try:
        parameters: ModelToolParametersSpecification | None = (
            ModelToolFunctionSpecification.from_mapping(
                {
                    "name": name,
                    "parameters": {
                        **_counted_object(_Translation(input_schema).translated_arguments()),
                        "additionalProperties": False,
                    },
                },
                ignore_extra=True,
            ).parameters
        )

    except ValidationError as exc:
        raise SchemaRejected(str(exc)) from exc

    if parameters is None:
        raise SchemaRejected("arguments are missing")

    return parameters


def _plain_object(
    value: Mapping[str, BasicValue],
    /,
) -> dict[str, BasicValue]:
    # decoded messages hold tuples and frozen mappings, the translation knows only lists and
    # dicts; JSON is what was received
    plain: BasicValue = json.loads(json.dumps(value))
    assert isinstance(plain, dict)  # nosec: B101 - a mapping encodes as an object
    return plain


def _positions(
    schema: Mapping[str, BasicValue],
    /,
) -> Sequence[tuple[_Properties | None, Mapping[str, BasicValue]]]:
    # every object schema of the document with the chain of `properties` names leading to it
    # from the root, None off such a chain; the walk ends as soon as a limit is exceeded, so
    # its work is bounded by the limits whatever the size of the schema (FR-75)
    positions: list[tuple[_Properties | None, Mapping[str, BasicValue]]] = []
    pending: list[tuple[_Properties | None, Mapping[str, BasicValue], int]] = [((), schema, 0)]
    subschemas: int = 0
    while pending:
        path, node, depth = pending.pop()
        positions.append((path, node))
        for key, value in node.items():
            for position, child in _children(key, value):
                if not isinstance(child, Mapping | bool):
                    continue  # not a schema

                child_path: _Properties | None = (
                    (*path, position)
                    if key == "properties" and path is not None and isinstance(position, str)
                    else None
                )
                subschemas += 1
                if subschemas > MCP_SCHEMA_SUBSCHEMA_LIMIT:
                    raise SchemaRejected(
                        f"its inputSchema holds more than {MCP_SCHEMA_SUBSCHEMA_LIMIT} subschemas"
                    )

                if depth >= MCP_SCHEMA_DEPTH_LIMIT:
                    raise SchemaRejected(
                        f"its inputSchema nests deeper than {MCP_SCHEMA_DEPTH_LIMIT} levels"
                    )

                if isinstance(child, Mapping):
                    pending.append((child_path, child, depth + 1))

    return positions


def _children(
    key: str,
    value: BasicValue,
    /,
) -> Sequence[tuple[_Position, BasicValue]]:
    match value:
        case _ if key in _DATA_KEYWORDS:
            return ()  # values, never schemas

        case {**members} if key == "properties" or key in _SUBSCHEMA_MAPPING:
            return tuple(members.items())

        case [*members]:
            # in a keyword of another dialect or vocabulary (draft 3 `extends` or `type`...)
            # the objects of a sequence may be schemas
            return tuple(
                (index, member)
                for index, member in enumerate(members)
                if key in _SUBSCHEMA_SEQUENCE or isinstance(member, Mapping)
            )

        case _ if key in _SINGLE_SUBSCHEMA or isinstance(value, Mapping):
            return ((None, value),)  # an object may be a schema in a keyword of any dialect

        case _:
            return ()  # not a subschema


def _quoted(
    text: str,
    /,
) -> str:
    # server text within a message - escaped, so it forges no log line, and cut short
    if len(text) > _QUOTED_LENGTH:
        return f"{text[:_QUOTED_LENGTH]!r}..."

    return repr(text)


def _name(
    name: str,
    /,
) -> str:
    # a name of the schema or of the arguments within a location, quoted unless plain
    return name if _PLAIN_NAME.fullmatch(name) else _quoted(name)


def _headers(
    positions: Sequence[tuple[_Properties | None, Mapping[str, BasicValue]]],
    /,
) -> Mapping[_Properties, str]:
    # x-mcp-header names a header only on a property reached from the root through
    # `properties` alone, of a type with a text form, unique ignoring case (FR-38)
    headers: dict[_Properties, str] = {}
    names: set[str] = set()
    for path, node in positions:
        if _HEADER_ANNOTATION not in node:
            continue

        if not path:  # the root, or off a chain of properties
            raise SchemaRejected(f"its {_HEADER_ANNOTATION} annotates no parameter")

        location: str = ".".join(_name(key) for key in path)
        match node[_HEADER_ANNOTATION]:
            case str() as name if HTTP_TOKEN.fullmatch(name):
                pass

            case _:
                raise SchemaRejected(f"its {_HEADER_ANNOTATION} of {location} is no header name")

        match node.get("type"):
            case str() as kind if kind in _HEADER_TYPES:
                pass

            case _:
                raise SchemaRejected(
                    f"its {_HEADER_ANNOTATION} of {location} annotates no string, integer"
                    " or boolean"
                )

        if name.lower() in names:
            raise SchemaRejected(f"its {_HEADER_ANNOTATION} of {location} repeats a header")

        names.add(name.lower())
        headers[path] = name

    return headers


def _counted_tuples(
    key: str,
    value: BasicValue,
    /,
) -> BasicValue:
    # applied to the composed schema, after references were inlined and their siblings merged -
    # a count derived before would conflict with the bounds stated next to a reference; only
    # the subschemas of the specification are counted, values (`enum`, `default`...) and other
    # keywords stay as they are - they are no tuples, and may nest deeper than any limit
    match value:
        case {**members} if key == "properties":
            return {
                name: _counted_object(member) if isinstance(member, Mapping) else member
                for name, member in members.items()
            }

        case {**members} if key in _SPECIFICATION_SUBSCHEMAS:
            return _counted_object(members)

        case [*members] if key in _SPECIFICATION_SUBSCHEMAS:
            return [
                _counted_object(member) if isinstance(member, Mapping) else member
                for member in members
            ]

        case _:
            return value


def _counted_object(
    members: Mapping[str, BasicValue],
    /,
) -> dict[str, BasicValue]:
    return _counted_tuple({key: _counted_tuples(key, item) for key, item in members.items()})


def _counted_tuple(
    translated: dict[str, BasicValue],
    /,
) -> dict[str, BasicValue]:
    # a closed tuple of the specification states its length, a schema may leave it out - every
    # position is required then, a tool takes all of its arguments
    items: BasicValue = translated.get("prefixItems")
    if translated.get("items") is not False or not isinstance(items, list):
        return translated

    length: int = len(items)
    # a closed tuple holds no more than its positions, whatever the schema allows
    largest: int = length
    match translated.get("maxItems"):
        case int() as maximum if not isinstance(maximum, bool):
            largest = min(maximum, length)

        case _:
            pass

    translated["maxItems"] = largest
    # every position is required unless the schema states a smaller count
    smallest: int = largest
    match translated.get("minItems"):
        case int() as minimum if not isinstance(minimum, bool):
            if minimum > largest:
                # no array satisfies the schema, a tool which can not be called is refused
                raise SchemaRejected(
                    f"a closed tuple of {length} positions requires {minimum} items"
                )

            smallest = minimum

        case _:
            pass

    translated["minItems"] = smallest
    return translated


@final
class _Translation:
    """Translate a JSON schema into the form of a type specification, or refuse it.

    References to `$defs` and `definitions` are inlined, a recursive definition is anchored
    where it is inlined first and referenced as `#Name` afterwards, as a recursive State is.
    A reference with sibling keywords and every `allOf` branch are combined into a single
    schema, `oneOf` becomes `anyOf` and `const` a single value `enum`. Objects get an
    explicit `additionalProperties`, closed when they declare properties. Arguments declared
    by root `anyOf` branches become root properties. Anything which can not be translated
    without changing what the schema accepts raises `SchemaRejected`, keywords without
    an equivalent which only constrain values further (`minimum`, `pattern`...) are left
    for decoding to skip. Inlining repeats definitions, so the translated schema is held to
    the schema limits as well, its values to the value limit as they are produced (FR-75).
    """

    __slots__ = (
        "_active",
        "_anchored",
        "_definitions",
        "_recursive",
        "_root",
        "_translated",
        "_values",
    )

    def __init__(
        self,
        root: Mapping[str, BasicValue],
    ) -> None:
        self._root: Mapping[str, BasicValue] = root
        self._definitions: dict[str, Mapping[str, BasicValue]] = {}
        for keyword, prefix in _DEFINITIONS.items():
            match root.get(keyword):
                case None:
                    continue

                case {**definitions}:
                    self._definitions[prefix] = definitions

                case _:
                    raise SchemaRejected(f"{keyword} is not a mapping")

        self._active: list[str] = []
        self._recursive: set[str] = set()
        self._anchored: set[str] = set()
        self._translated: int = 0
        self._values: int = 0

    def translated_arguments(self) -> Mapping[str, BasicValue]:
        node: dict[str, BasicValue] = self.translated(self._root, path="$", depth=0)
        if node.pop("type", "object") != "object":
            raise SchemaRejected("$ is not an object")

        properties: dict[str, list[BasicValue]] = {
            key: [value] for key, value in _members(node.pop("properties", {})).items()
        }
        required: list[BasicValue] = list(_elements(node.pop("required", [])))
        match node.pop("anyOf", None):
            case None:
                pass

            case branches:
                shared: set[BasicValue] | None = None
                for index, branch in enumerate(_elements(branches)):
                    members: Mapping[str, BasicValue] = _members(branch)
                    if members.get("type", "object") != "object" or "anyOf" in members:
                        raise SchemaRejected(f"$.anyOf[{index}] is not a plain object")

                    for key, value in _members(members.get("properties", {})).items():
                        declared: list[BasicValue] = properties.setdefault(key, [])
                        if value not in declared:
                            declared.append(value)

                    branch_required: set[BasicValue] = set(_elements(members.get("required", [])))
                    shared = branch_required if shared is None else shared & branch_required

                required.extend(sorted(str(name) for name in shared or ()))

        if not properties and node.get("additionalProperties", False) is not False:
            # arguments of any name can not be declared, closing them would drop all
            if self._root.get("additionalProperties", False) is not False:
                raise SchemaRejected("$ declares open arguments only")

        arguments: dict[str, BasicValue] = {
            **{key: value for key, value in node.items() if key == "description"},
            "type": "object",
            "properties": {
                key: declared[0] if len(declared) == 1 else {"anyOf": declared}
                for key, declared in properties.items()
            },
        }
        if required:
            arguments["required"] = list(dict.fromkeys(required))

        _verify_references(arguments)
        return arguments

    def translated(
        self,
        schema: BasicValue,
        /,
        *,
        path: str,
        depth: int,
    ) -> dict[str, BasicValue]:
        # the root is no subschema, so it is counted before the check
        if self._translated > MCP_SCHEMA_SUBSCHEMA_LIMIT or depth > MCP_SCHEMA_DEPTH_LIMIT:
            raise SchemaRejected("its inputSchema exceeds the schema limits once translated")

        self._translated += 1

        if not isinstance(schema, Mapping):
            raise SchemaRejected(f"{path} is not a schema")

        node: dict[str, BasicValue] = {
            key: value for key, value in schema.items() if key not in _DROPPED_KEYWORDS
        }
        _verify_keywords(schema, path=path)
        reference: BasicValue = node.pop("$ref", None)
        branches: BasicValue = node.pop("allOf", None)
        _normalized_alternatives(node, path=path)
        node = self._translated_keywords(node, path=path, depth=depth)

        if reference is not None:
            if not isinstance(reference, str):
                raise SchemaRejected(f"{path}.$ref is not a string")

            node = _combined(self._resolved(reference, path=path, depth=depth), node, path=path)

        if branches is not None:
            if not _is_sequence(branches) or not branches:
                raise SchemaRejected(f"{path}.allOf is not a sequence of schemas")

            for index, branch in enumerate(_elements(branches)):
                # each combination walks what the branches before gathered again
                self._counted(
                    len(node)
                    + len(_members(node.get("properties")))
                    + len(_elements(node.get("required")))
                )
                node = _combined(
                    self.translated(branch, path=f"{path}.allOf[{index}]", depth=depth + 1),
                    node,
                    path=path,
                )

        if "$ref" in node and node.keys() - {"$ref", "description"}:
            raise SchemaRejected(f"{path} constrains a recursive reference")

        # alternatives alongside other structure require both, which a specification can not
        # express - the root is the exception as its alternatives become arguments
        if path != "$" and "anyOf" in node and node.keys() & _STRUCTURAL_KEYWORDS:
            raise SchemaRejected(f"{path} constrains its alternatives")

        _closed_object(node)
        return node

    def _translated_keywords(
        self,
        node: Mapping[str, BasicValue],
        /,
        *,
        path: str,
        depth: int,
    ) -> dict[str, BasicValue]:
        translated: dict[str, BasicValue] = {}
        self._counted_keys(node)
        for keyword, value in node.items():
            match keyword:
                case "properties":
                    if not isinstance(value, Mapping):
                        raise SchemaRejected(f"{path}.properties is not a mapping")

                    self._counted_keys(value)
                    translated[keyword] = {
                        key: self.translated(element, path=f"{path}.{_name(key)}", depth=depth + 1)
                        for key, element in value.items()
                    }

                case "required":
                    self._counted_values(value)
                    translated[keyword] = _names(value, path=path)

                case "items" | "additionalProperties" if isinstance(value, bool):
                    translated[keyword] = value

                case "items" | "additionalProperties":
                    translated[keyword] = self.translated(
                        value,
                        path=f"{path}.{keyword}",
                        depth=depth + 1,
                    )

                case "anyOf" | "prefixItems":
                    schemas: Sequence[BasicValue] = _schemas(value, path=f"{path}.{keyword}")
                    self._counted(len(schemas))
                    translated[keyword] = [
                        self.translated(element, path=f"{path}.{keyword}[{index}]", depth=depth + 1)
                        for index, element in enumerate(schemas)
                    ]

                case "enum":
                    if not _is_sequence(value):
                        raise SchemaRejected(f"{path}.enum is not a sequence")

                    self._counted_values(value)
                    translated[keyword] = list(_elements(value))

                case _:
                    self._counted_values(value)
                    translated[keyword] = value

        return translated

    def _counted(
        self,
        values: int,
        /,
    ) -> None:
        # members and elements are counted where the translation produces them, every inlining
        # again - so neither the translation nor any later pass walks more than the limit allows
        # (FR-75)
        self._values += values
        if self._values > MCP_SCHEMA_VALUE_LIMIT:
            raise SchemaRejected("its inputSchema exceeds the schema limits once translated")

    def _counted_keys(
        self,
        members: Mapping[str, BasicValue],
        /,
    ) -> None:
        self._counted(len(members))
        for key in members:
            self._counted_text(key)

    def _counted_text(
        self,
        text: str,
        /,
    ) -> None:
        # a long text repeated by inlining weighs on what the model is sent as much as many values
        self._counted(len(text) // _TEXT_VALUE_LENGTH)

    def _counted_values(
        self,
        value: BasicValue,
        /,
    ) -> None:
        # the walk ends as soon as the limit is exceeded, and needs no recursion as values may
        # nest deeper than python recurses
        pending: list[BasicValue] = [value]
        while pending:
            element: BasicValue = pending.pop()
            if isinstance(element, str):
                self._counted_text(element)
                continue

            if isinstance(element, Mapping):
                self._counted_keys(element)
                pending.extend(element.values())

            else:
                nested: Sequence[BasicValue] = _elements(element)
                self._counted(len(nested))
                pending.extend(nested)

    def _resolved(
        self,
        reference: str,
        /,
        *,
        path: str,
        depth: int,
    ) -> dict[str, BasicValue]:
        for prefix, definitions in self._definitions.items():
            if not reference.startswith(prefix):
                continue

            name: str = reference.removeprefix(prefix)
            if "/" in name or name not in definitions:
                break

            # names of both dialects can repeat, anchors have to stay distinct
            anchor: str = name if prefix == _DEFINITIONS["$defs"] else f"definitions.{name}"
            if anchor in self._active:
                if not _ANCHOR_PATTERN.match(anchor):
                    raise SchemaRejected(f"{path} recursive definition can not be anchored")

                self._recursive.add(anchor)
                return {"$ref": f"#{anchor}"}

            if anchor in self._anchored:
                return {"$ref": f"#{anchor}"}

            self._active.append(anchor)
            try:
                resolved: dict[str, BasicValue] = self.translated(
                    definitions[name],
                    path=f"{path}.$ref",
                    # a reference nests as deep as a subschema, a chain of them is held to
                    # the depth limit
                    depth=depth + 1,
                )

            finally:
                self._active.pop()

            if anchor in self._recursive:
                self._anchored.add(anchor)
                return {**resolved, "$anchor": anchor}

            return resolved

        raise SchemaRejected(f"{path} references {_quoted(reference)} which is not a definition")


def _verify_keywords(
    schema: Mapping[str, BasicValue],
    /,
    *,
    path: str,
) -> None:
    # arrays are translated open, so `unevaluatedItems` only constrains and is dropped
    match schema.get("unevaluatedProperties"):
        case None | True:
            pass

        case False if not any(
            isinstance(subschema, Mapping) and not _ANNOTATING_KEYWORDS.isdisjoint(subschema)
            for subschema in (schema, *_in_place_branches(schema))
        ):
            pass  # closes as the translation does

        case _:  # a schema, or names a dropped subschema evaluates, opens what it closes
            raise SchemaRejected(f"{path}.unevaluatedProperties can not be translated")

    if "patternProperties" in schema:  # the translation closes the names it accepts
        raise SchemaRejected(f"{path}.patternProperties can not be translated")


def _in_place_branches(
    schema: Mapping[str, BasicValue],
    /,
) -> Sequence[BasicValue]:
    branches: list[BasicValue] = []
    for keyword in ("allOf", "anyOf", "oneOf"):
        match schema.get(keyword):
            case [*elements]:
                branches.extend(elements)

            case _:
                pass

    return branches


def _schemas(
    value: BasicValue,
    /,
    *,
    path: str,
) -> Sequence[BasicValue]:
    match value:
        case [_, *_]:
            return value

        case _:
            raise SchemaRejected(f"{path} is not a sequence of schemas")


def _names(
    value: BasicValue,
    /,
    *,
    path: str,
) -> list[BasicValue]:
    match value:
        case [*names] if all(isinstance(name, str) for name in names):
            return names

        case _:
            raise SchemaRejected(f"{path}.required is not a sequence of names")


def _closed_object(
    node: dict[str, BasicValue],
    /,
) -> None:
    if node.get("type") != "object":
        return  # not an object

    if "properties" in node:
        # declared properties close the object, as the arguments are closed
        node["additionalProperties"] = False

    else:
        # an object without properties is open unless it declares its values
        node.setdefault("additionalProperties", True)


def _normalized_alternatives(
    node: dict[str, BasicValue],
    /,
    *,
    path: str,
) -> None:
    if "oneOf" in node:
        if "anyOf" in node:
            raise SchemaRejected(f"{path} declares both anyOf and oneOf")

        node["anyOf"] = node.pop("oneOf")

    if "const" in node:
        constant: BasicValue = node.pop("const")
        enum: BasicValue = node.get("enum")
        if enum is not None and (not _is_sequence(enum) or constant not in _elements(enum)):
            raise SchemaRejected(f"{path} declares const outside of its enum")

        node["enum"] = [constant]

    if "properties" in node:
        node.setdefault("type", "object")  # properties constrain objects only


def _combined(
    first: Mapping[str, BasicValue],
    second: Mapping[str, BasicValue],
    /,
    *,
    path: str,
) -> dict[str, BasicValue]:
    # both schemas apply - properties and requirements of both are kept, a keyword declared
    # differently by them can not be expressed, descriptions of the second take precedence
    for anchored, other in ((first, second), (second, first)):
        # a recursive definition is referenced wherever it recurs, what is combined into it
        # would apply there as well
        if "$anchor" in anchored and other.keys() - {"description"}:
            raise SchemaRejected(f"{path} constrains a recursive definition")

    combined: dict[str, BasicValue] = dict(first)
    for keyword, value in second.items():
        current: BasicValue = combined.get(keyword)
        if keyword not in combined or current == value or keyword == "description":
            combined[keyword] = value

        elif keyword == "properties":
            properties: dict[str, BasicValue] = dict(_members(current))
            for key, element in _members(value).items():
                if key in properties and properties[key] != element:
                    raise SchemaRejected(f"{path}.{_name(key)} is declared differently")

                properties[key] = element

            combined[keyword] = properties

        elif keyword == "required":
            combined[keyword] = list(dict.fromkeys((*_elements(current), *_elements(value))))

        elif keyword == "additionalProperties" and False in (current, value):
            combined[keyword] = False

        else:
            raise SchemaRejected(f"{path}.{_name(keyword)} is declared differently")

    return combined


def _verify_references(
    arguments: Mapping[str, BasicValue],
    /,
) -> None:
    anchors: set[str] = set()
    references: set[str] = set()
    pending: list[BasicValue] = [arguments]
    while pending:
        match pending.pop():
            case {**members}:
                for key, element in members.items():
                    # only a string names an anchor; any other value names none
                    if key == "$anchor" and isinstance(element, str):
                        anchors.add(element)

                    elif key == "$ref" and isinstance(element, str):
                        references.add(element)

                    elif key == "properties":
                        # names of properties, each holding a schema, whatever the name
                        pending.extend(_members(element).values())

                    elif key not in _DATA_KEYWORDS:
                        pending.append(element)  # values hold no reference, only text

            case [*elements]:
                pending.extend(elements)

            case _:
                pass

    if dangling := {reference for reference in references if reference[1:] not in anchors}:
        raise SchemaRejected(
            f"a reference lost its definition: {_quoted(min(dangling))}, of {len(dangling)}"
        )


def _members(
    value: BasicValue,
    /,
) -> Mapping[str, BasicValue]:
    # translated nodes hold mappings where the translation put them
    return value if isinstance(value, Mapping) else {}


def _elements(
    value: BasicValue,
    /,
) -> Sequence[BasicValue]:
    return value if isinstance(value, Sequence) and not isinstance(value, str) else ()


def _is_sequence(
    value: BasicValue,
    /,
) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, str)
