from base64 import b64encode
from collections.abc import Collection, Iterable, Mapping, MutableMapping, Sequence
from hashlib import sha256
from typing import Final

from haiway import BasicValue, ctx

from draive.mcp.extensions import (
    RESULT_CACHE_SCOPE,
    RESULT_TTL_MS,
    MCPRequest,
    MCPServerExtension,
    MCPServing,
    check_no_cursor,
)
from draive.mcp.skills.types import (
    MCP_SKILLS_EXTENSION,
    MCPDirectoryReadResult,
    MCPGetSkillResult,
    MCPListSkillsResult,
    MCPServedSkills,
    MCPSkillFile,
    MCPSkillManifest,
    is_skill_description,
    is_skill_uri,
)
from draive.mcp.types import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    MCPBlobResourceContents,
    MCPProtocolError,
    MCPResource,
    MCPResourceContents,
    MCPTextResourceContents,
)
from draive.resources import ResourceContent
from draive.skills.types import ParsedSkillFile, Skill

__all__ = (
    "SKILLS_EXTENSION",
    "prepared_skills",
    "skill_file_contents",
    "skill_files",
)

_SKILL_FILE: Final[str] = "SKILL.md"
_SKILL_FILE_MIME_TYPE: Final[str] = "text/markdown"
_DIRECTORY_MIME_TYPE: Final[str] = "inode/directory"
# limits of a skill a host has to support, a server warns beyond them (TDS-002 FR-13)
_FILES_LIMIT: Final[int] = 512
_BYTES_LIMIT: Final[int] = 16_777_216


def skill_files(
    skills: Iterable[Skill],
    /,
    *,
    resource_uris: Collection[str],
) -> Mapping[str, tuple[Skill, str]]:
    """The files of the skills a server serves, by URI with their skill and path, checked
    against the URIs of its exact resources.

    Raises ``ValueError`` for two skills with one name, a skill description with a control
    character other than whitespace (TDS-002 D-72), a skill file at the URI of an exact
    resource or with a character no skill URI holds (TDS-002 FR-15) and a dynamic skill
    (TDS-002 FR-14).
    """
    names: set[str] = set()
    files: dict[str, tuple[Skill, str]] = {}
    for skill in skills:
        if skill.name in names:
            raise ValueError(f"Two skills are named {skill.name}")

        names.add(skill.name)
        if not is_skill_description(skill.description):  # one its clients would refuse (FR-52)
            raise ValueError(f"Skill {skill.name} has a description with a control character")

        match skill.resources:
            case "dynamic":  # nothing to publish a digest of, so never served (TDS-002 FR-14)
                raise ValueError(
                    f"Skill {skill.name} is dynamic, a server serves listed files only"
                )

            case resources:
                for path in resources:
                    uri: str = _file_uri(skill, path)
                    if uri in resource_uris:
                        raise ValueError(f"Skill file {uri} is the URI of a resource")

                    if not is_skill_uri(uri):  # one its clients would refuse (FR-52)
                        raise ValueError(
                            f"Skill {skill.name} has a file path with a control, space or"
                            " bidirectional character"
                        )

                    files[uri] = (skill, path)

    return files


async def prepared_skills(
    files: Mapping[str, tuple[Skill, str]],
    /,
    *,
    server: str,
) -> MCPServedSkills:
    """Read every file of every skill of ``skill_files`` once and prepare what the server
    serves of them.

    Raises what a skill's loader raises, and ``ValueError`` for a ``SKILL.md`` whose
    frontmatter is invalid, has no JSON value or differs from the skill (TDS-002 FR-17).
    """
    skills: dict[str, tuple[Skill, list[str]]] = {}
    for skill, path in files.values():
        skills.setdefault(skill.name, (skill, []))[1].append(path)

    entries: list[MCPSkillManifest] = []
    directories: dict[str, Sequence[MCPResource]] = {}
    # a host enters its disposables outside of any scope, while loaders may need one, as
    # those reading through haiway Files do; nested in the current scope when there is one
    async with ctx.scope("draive.mcp.skills"):
        for name in sorted(skills):
            skill, paths = skills[name]
            entry, children = await _prepared_skill(skill, paths, server=server)
            entries.append(entry)
            directories.update(children)

    return MCPServedSkills(entries=entries, directories=directories)


async def _prepared_skill(
    skill: Skill,
    paths: Iterable[str],
    /,
    *,
    server: str,
) -> tuple[MCPSkillManifest, Mapping[str, Sequence[MCPResource]]]:
    root: str = _root_uri(skill)
    skill_file: ResourceContent = await skill.resource(_SKILL_FILE)
    frontmatter: Mapping[str, BasicValue] = _frontmatter(skill, skill_file.to_bytes())
    files: list[MCPSkillFile] = []
    children: dict[str, MutableMapping[str, MCPResource]] = {root: {}}
    for path in sorted(paths):  # code point order of the paths (TDS-002 FR-6)
        content: ResourceContent = skill_file if path == _SKILL_FILE else await skill.resource(path)
        data: bytes = content.to_bytes()
        uri: str = _file_uri(skill, path)
        files.append(
            MCPSkillFile(uri=uri, digest=f"sha256:{sha256(data).hexdigest()}", size=len(data))
        )
        parent: str = root
        *segments, name = path.split("/")
        for segment in segments:
            directory: str = f"{parent}/{segment}"
            children[parent][directory] = MCPResource(
                uri=directory,
                name=segment,
                mime_type=_DIRECTORY_MIME_TYPE,
            )
            children.setdefault(directory, {})
            parent = directory

        children[parent][uri] = MCPResource(uri=uri, name=name, mime_type=_mime_type(path, content))

    exceeded: list[str] = []
    if len(files) > _FILES_LIMIT:
        exceeded.append(f"{_FILES_LIMIT} files")

    if sum(file.size for file in files) > _BYTES_LIMIT:
        exceeded.append(f"{_BYTES_LIMIT} bytes")

    if exceeded:  # served unchanged (TDS-002 FR-13, D-17)
        ctx.log_warning(
            "MCP server %s serves skill %s beyond the limit of %s",
            server,
            skill.name,
            " and ".join(exceeded),
        )

    return (
        MCPSkillManifest(uri=f"{root}/{_SKILL_FILE}", frontmatter=frontmatter, resources=files),
        {
            directory: tuple(child for _, child in sorted(listing.items()))
            for directory, listing in children.items()
        },
    )


async def skill_file_contents(
    files: Mapping[str, tuple[Skill, str]],
    uri: str,
    /,
    *,
    server: str,
) -> MCPResourceContents | None:
    """Read the skill file at ``uri`` of ``skill_files`` through its skill's loader, ``None``
    when no skill file is at ``uri`` (TDS-002 FR-9).

    Raises ``MCPProtocolError`` ``-32603`` when the loader fails (TDS-002 FR-16).
    """
    file: tuple[Skill, str] | None = files.get(uri)  # exact URIs only
    if file is None:
        return None

    skill, path = file
    content: ResourceContent
    try:
        content = await skill.resource(path)

    # a loader is arbitrary code; whatever it raises is an internal error, logged by type
    # since its message may hold anything (TDS-002 FR-16, FR-147)
    except Exception as exc:
        ctx.log_error(
            "MCP server %s failed reading a file of skill %s: %s",
            server,
            skill.name,
            type(exc).__name__,
        )
        raise MCPProtocolError(INTERNAL_ERROR, "Internal error", server=server) from exc

    data: bytes = content.to_bytes()
    mime_type: str = _mime_type(path, content)
    text: str
    try:  # UTF-8 text, else blob, whatever the media type, re-encoding to these bytes (D-13)
        text = data.decode("utf-8")

    except UnicodeDecodeError:
        return MCPBlobResourceContents(uri=uri, mime_type=mime_type, blob=b64encode(data).decode())

    return MCPTextResourceContents(uri=uri, mime_type=mime_type, text=text)


async def _skills_list(
    request: MCPRequest,
) -> Mapping[str, BasicValue]:
    check_no_cursor(request)
    return MCPListSkillsResult(
        skills=ctx.state(MCPServing).skills.entries,
        ttl_ms=RESULT_TTL_MS,
        cache_scope=RESULT_CACHE_SCOPE,
    ).to_basic_object()


async def _skills_get(
    request: MCPRequest,
) -> Mapping[str, BasicValue]:
    uri: BasicValue = request.params.get("uri")
    if not isinstance(uri, str):
        raise MCPProtocolError(INVALID_PARAMS, "Invalid params")

    for entry in ctx.state(MCPServing).skills.entries:
        if entry.uri == uri:
            return MCPGetSkillResult(
                skill=entry,
                ttl_ms=RESULT_TTL_MS,
                cache_scope=RESULT_CACHE_SCOPE,
            ).to_basic_object()

    raise MCPProtocolError(INVALID_PARAMS, "Skill not found", {"uri": uri})


async def _directory_read(
    request: MCPRequest,
) -> Mapping[str, BasicValue]:
    uri: BasicValue = request.params.get("uri")
    if not isinstance(uri, str):
        raise MCPProtocolError(INVALID_PARAMS, "Invalid params")

    check_no_cursor(request)
    children: Sequence[MCPResource] | None = ctx.state(MCPServing).skills.directories.get(uri)
    if children is None:
        raise MCPProtocolError(INVALID_PARAMS, "Directory not found", {"uri": uri})

    return MCPDirectoryReadResult(
        resources=children,
        ttl_ms=RESULT_TTL_MS,
        cache_scope=RESULT_CACHE_SCOPE,
    ).to_basic_object()


# the skills extension a server with skills registers (TDS-001 FR-153); its methods answer
# from the entries of the serving state, a client not declaring it gets -32601 (FR-11)
SKILLS_EXTENSION: Final[MCPServerExtension] = MCPServerExtension(
    identifier=MCP_SKILLS_EXTENSION,
    settings={"directoryRead": True},
    unsupported="core",
    methods={
        "skills/list": _skills_list,
        "skills/get": _skills_get,
        "resources/directory/read": _directory_read,
    },
    wrapping={},
    subscription_members=(),
)


def _root_uri(
    skill: Skill,
    /,
) -> str:
    # a skill has no path prefix, its name is the whole skill path (TDS-002 FR-3)
    return f"skill://{skill.name}"


def _file_uri(
    skill: Skill,
    path: str,
    /,
) -> str:
    return f"{_root_uri(skill)}/{path}"


def _mime_type(
    path: str,
    content: ResourceContent,
    /,
) -> str:
    return _SKILL_FILE_MIME_TYPE if path == _SKILL_FILE else content.mime_type


def _frontmatter(
    skill: Skill,
    skill_file: bytes,
    /,
) -> Mapping[str, BasicValue]:
    try:
        frontmatter, parsed = ParsedSkillFile.with_values(skill_file)
        if not parsed.frontmatter.describes(skill):
            raise ValueError("SKILL.md frontmatter differs from the skill")

        return frontmatter

    # decoding failures included; no value in the message
    except ValueError as exc:
        raise ValueError(f"Skill {skill.name} has an invalid SKILL.md frontmatter") from exc
