import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, final

from haiway import Alias, BasicValue, Missing, State, ValidationError, Verifier

from draive.mcp.types import MCPResource
from draive.skills.types import ParsedFrontmatter

__all__ = (
    "MCP_SKILLS_EXTENSION",
    "MCPDirectoryReadResult",
    "MCPDynamicSkillManifest",
    "MCPGetSkillResult",
    "MCPListSkillsResult",
    "MCPReceivedSkill",
    "MCPServedSkills",
    "MCPSkillEntry",
    "MCPSkillFile",
    "MCPSkillManifest",
    "skill_entry",
)

# identifier of the extension, private to draive.mcp (TDS-002 D-38)
MCP_SKILLS_EXTENSION: Final[str] = "io.modelcontextprotocol/skills"

_DIGEST: Final[re.Pattern[str]] = re.compile(r"sha256:[0-9a-f]{64}")
# C0 controls, DEL and C1 controls: line breaks and terminal controls in a URI could forge
# lines of the catalog the skills tools show (TDS-002 FR-52)
_CONTROL: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f-\x9f]")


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


@final
class MCPReceivedSkill(State):
    """A valid received skill entry with the name and the description of its frontmatter."""

    entry: MCPSkillEntry
    name: str
    description: str


def skill_entry(
    value: Mapping[str, BasicValue],
    /,
) -> MCPReceivedSkill:
    """Decode a received skill entry, ignoring unknown members such as ``_meta``.

    Raises ``ValueError`` naming the first violated rule (TDS-002 FR-52), never a value.
    """
    resources: BasicValue = value.get("resources")
    kind: type[MCPSkillManifest] | type[MCPDynamicSkillManifest]
    if resources == "dynamic":
        kind = MCPDynamicSkillManifest

    elif isinstance(resources, Sequence) and not isinstance(resources, str):
        # decoding would take an integral float such as 1.0 as an int (TDS-002 FR-52)
        if any(
            isinstance(file, Mapping) and isinstance(file.get("size"), float) for file in resources
        ):
            raise ValueError("A skill file size has to be an integer")

        kind = MCPSkillManifest

    else:  # absent, or any other value (TDS-002 FR-52)
        raise ValueError("Skill entry resources are neither an array nor dynamic")

    entry: MCPSkillEntry
    try:
        entry = kind.from_mapping(value, ignore_extra=True)

    except (TypeError, ValueError, ValidationError) as exc:
        # by type only, the message may quote the entry
        raise ValueError(f"Skill entry is malformed: {type(exc).__name__}") from exc

    name: str
    description: str
    match entry.frontmatter:
        case {"name": str() as name, "description": str() as description}:
            pass

        case _:
            raise ValueError("Skill entry frontmatter has no string name or description")

    try:  # the Agent Skills rules local skills follow, naming the rule, never the value
        ParsedFrontmatter(name=name, description=description)

    except ValidationError as exc:
        raise ValueError(f"Skill entry frontmatter is invalid: {exc}") from exc

    if not entry.uri.endswith("/SKILL.md"):
        raise ValueError("Skill entry URI does not end in /SKILL.md")

    if _CONTROL.search(entry.uri) is not None:
        raise ValueError("Skill entry URI holds a control character")

    if isinstance(entry, MCPSkillManifest):
        _check_files(entry)

    return MCPReceivedSkill(entry=entry, name=name, description=description)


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

    if any(_CONTROL.search(uri) is not None for uri in uris):
        raise ValueError("Skill entry lists a file URI holding a control character")
