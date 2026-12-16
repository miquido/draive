import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Annotated, Any, Final, Literal, cast, final

import yaml
from haiway import Alias, BasicValue, Missing, State, ValidationError, Verifier

from draive.mcp.types import MCPResource

__all__ = (
    "MCP_SKILLS_EXTENSION",
    "MCPDirectoryReadResult",
    "MCPDynamicSkillManifest",
    "MCPGetSkillResult",
    "MCPListSkillsResult",
    "MCPServedSkills",
    "MCPSkillEntry",
    "MCPSkillFile",
    "MCPSkillManifest",
    "frontmatter_values",
    "skill_entry",
)

# identifier of the extension, private to draive.mcp (TDS-002 D-38)
MCP_SKILLS_EXTENSION: Final[str] = "io.modelcontextprotocol/skills"

_DIGEST: Final[re.Pattern[str]] = re.compile(r"sha256:[0-9a-f]{64}")


def _verified_digest(value: str) -> str:
    if _DIGEST.fullmatch(value) is None:
        raise ValueError("A skill file digest has to be sha256: and 64 lower-case hex digits")

    return value


def _verified_size(value: int) -> int:
    if value < 0:
        raise ValueError("A skill file size has to be at least 0")

    return value


@final
class MCPSkillFile(State):
    """``SkillResource`` of the extension schema: one file of a skill manifest."""

    uri: str
    digest: Annotated[str, Verifier(_verified_digest)]
    size: Annotated[int, Verifier(_verified_size)]


@final
class MCPSkillManifest(State):
    """``Skill`` of the extension schema whose ``resources`` lists the skill's files."""

    uri: str
    frontmatter: Mapping[str, BasicValue]
    resources: Sequence[MCPSkillFile]


@final
class MCPDynamicSkillManifest(State):
    """``Skill`` of the extension schema whose content is generated (``"dynamic"``)."""

    uri: str
    frontmatter: Mapping[str, BasicValue]
    resources: Literal["dynamic"]


type MCPSkillEntry = MCPSkillManifest | MCPDynamicSkillManifest


@final
class MCPListSkillsResult(State):
    """``ListSkillsResult`` of the extension schema."""

    skills: Sequence[MCPSkillEntry]
    next_cursor: Annotated[str | Missing, Alias("nextCursor")] = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPGetSkillResult(State):
    """``GetSkillResult`` of the extension schema."""

    skill: MCPSkillEntry
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPDirectoryReadResult(State):
    """Result of ``resources/directory/read``: the direct children of a directory, child
    directories with ``mimeType`` ``inode/directory``."""

    resources: Sequence[MCPResource]
    next_cursor: Annotated[str | Missing, Alias("nextCursor")] = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPServedSkills(State):
    """The skill entries an entered server serves, held by its serving state (TDS-002 FR-17).

    Attributes
    ----------
    entries
        The entry of every served skill, sorted by skill name.
    directories
        The direct children of every directory of the served skills, sorted by URI, by
        directory URI.
    """

    entries: Sequence[MCPSkillManifest]
    directories: Mapping[str, Sequence[MCPResource]]


def skill_entry(
    value: Mapping[str, BasicValue],
    /,
) -> MCPSkillEntry:
    """Decode a received skill entry, ignoring unknown members such as ``_meta``.

    Raises ``ValueError`` naming the first violated rule (TDS-002 FR-52), never a value.
    """
    resources: BasicValue = value.get("resources")
    kind: type[MCPSkillManifest] | type[MCPDynamicSkillManifest]
    if resources == "dynamic":
        kind = MCPDynamicSkillManifest

    elif isinstance(resources, Sequence) and not isinstance(resources, str):
        kind = MCPSkillManifest

    else:  # absent, or any other value (TDS-002 FR-52)
        raise ValueError("Skill entry resources are neither an array nor dynamic")

    entry: MCPSkillEntry
    try:
        entry = kind.from_mapping(value, ignore_extra=True)

    except (TypeError, ValueError, ValidationError) as exc:
        # by type only, the message may quote the entry
        raise ValueError(f"Skill entry is malformed: {type(exc).__name__}") from exc

    for key in ("name", "description"):
        if not isinstance(entry.frontmatter.get(key), str):
            raise ValueError(f"Skill entry frontmatter has no string {key}")

    if not entry.uri.endswith("/SKILL.md"):
        raise ValueError("Skill entry URI does not end in /SKILL.md")

    match entry:
        case MCPDynamicSkillManifest():
            return entry

        case MCPSkillManifest():
            _check_files(entry)
            return entry


def _check_files(
    entry: MCPSkillManifest,
    /,
) -> None:
    uris: Sequence[str] = tuple(file.uri for file in entry.resources)
    if entry.uri not in uris:
        raise ValueError("Skill entry files do not list its SKILL.md")

    root: str = entry.uri.removesuffix("SKILL.md")  # keeps the slash ending the root
    if any(not uri.startswith(root) for uri in uris):
        raise ValueError("Skill entry lists a file outside its root")

    if len(set(uris)) != len(uris):
        raise ValueError("Skill entry lists a file twice")


def frontmatter_values(
    source: str,
    /,
) -> Mapping[str, BasicValue]:
    """Map the YAML frontmatter of a ``SKILL.md`` to JSON values (TDS-002 D-30).

    Raises ``ValueError`` when it is no mapping or holds a value without a JSON value.
    """
    try:
        parsed: Any = yaml.safe_load(source)

    except yaml.YAMLError as exc:
        raise ValueError("SKILL.md frontmatter is malformed") from exc

    if not isinstance(parsed, dict):
        raise ValueError("SKILL.md frontmatter is not a mapping")

    return _json_object(cast(Mapping[object, object], parsed))


def _json_object(
    mapping: Mapping[object, object],
    /,
) -> Mapping[str, BasicValue]:
    values: dict[str, BasicValue] = {}
    for key, value in mapping.items():
        json_key: str = _json_key(key)
        if json_key in values:
            raise ValueError("SKILL.md frontmatter maps two keys to one string")

        values[json_key] = _json_value(value)

    return values


def _json_key(
    key: object,
    /,
) -> str:
    match key:
        case str():
            return key

        case bool():
            return "true" if key else "false"

        case int():
            return str(key)

        case None:
            return "null"

        case date():  # a datetime too
            return key.isoformat()

        case _:
            raise ValueError(f"SKILL.md frontmatter holds a {type(key).__name__} key")


def _json_value(
    value: object,
    /,
) -> BasicValue:
    match value:
        case str() | bool() | int() | None:
            return value

        case float() if math.isfinite(value):
            return value

        case date():  # a datetime too
            return value.isoformat()

        case list():
            return tuple(_json_value(item) for item in cast(Sequence[object], value))

        case dict():
            return _json_object(cast(Mapping[object, object], value))

        case _:
            raise ValueError(
                f"SKILL.md frontmatter holds a {type(value).__name__} without a JSON value"
            )
