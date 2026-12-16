import math
import mimetypes
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Final, Literal, Protocol, Self, cast, final

import yaml
from haiway import (
    Alias,
    BasicValue,
    Directory,
    FileException,
    Files,
    Map,
    Meta,
    MetaValues,
    State,
    ValidationError,
    Verifier,
    ctx,
)

from draive.models import ModelInstructions
from draive.resources import ResourceContent
from draive.tools.function import tool
from draive.tools.types import Tool, ToolError

__all__ = (
    "Skill",
    "SkillException",
    "SkillLoading",
    "SkillLoadingFailed",
    "SkillResource",
    "SkillResourceMissing",
    "SkillUnavailable",
    "SkillVerificationFailed",
)


class SkillException(Exception):
    """Base exception for skill-related failures.

    Parameters
    ----------
    *args : object
        Exception message arguments.
    skill : str
        Skill identifier associated with the failure.
    """

    __slots__ = ("skill",)

    def __init__(
        self,
        *args: object,
        skill: str,
    ) -> None:
        super().__init__(*args)
        self.skill: str = skill


@final
class SkillLoadingFailed(SkillException):
    """Raised when a skill file cannot be read.

    Parameters
    ----------
    skill : str
        Skill identifier.
    source : str
        Where the skill is read from, such as its directory.
    """

    __slots__ = ("source",)

    def __init__(
        self,
        skill: str,
        *,
        source: str,
    ) -> None:
        super().__init__(
            f"Failed to load skill `{skill}` from {source}",
            skill=skill,
        )
        self.source: str = source


@final
class SkillResourceMissing(SkillException):
    """Raised when a requested skill resource is not listed by the skill.

    Parameters
    ----------
    skill : str
        Skill identifier.
    path : str
        Requested relative resource path.
    """

    __slots__ = ("path",)

    def __init__(
        self,
        skill: str,
        *,
        path: str,
    ) -> None:
        super().__init__(
            f"Missing skill resource - {skill}:{path}",
            skill=skill,
        )
        self.path: str = path


@final
class SkillVerificationFailed(SkillException):
    """Raised when loaded skill content does not match what the skill promised.

    Parameters
    ----------
    skill : str
        Skill identifier.
    source : str
        Where the skill is read from.
    reason : Literal["digest", "size", "frontmatter", "unlisted"]
        Which verification failed.
    """

    __slots__ = ("reason", "source")

    def __init__(
        self,
        skill: str,
        *,
        source: str,
        reason: Literal["digest", "size", "frontmatter", "unlisted"],
    ) -> None:
        super().__init__(
            f"Skill `{skill}` from {source} failed {reason} verification",
            skill=skill,
        )
        self.source: str = source
        self.reason: Literal["digest", "size", "frontmatter", "unlisted"] = reason


@final
class SkillUnavailable(SkillException):
    """Raised when a remote skill cannot be obtained.

    Parameters
    ----------
    skill : str
        Skill identifier.
    source : str
        Where the skill was requested from.
    reason : Literal["unsupported", "not_served", "invalid"]
        Why the skill is unavailable.
    """

    __slots__ = ("reason", "source")

    def __init__(
        self,
        skill: str,
        *,
        source: str,
        reason: Literal["unsupported", "not_served", "invalid"],
    ) -> None:
        super().__init__(
            f"Skill `{skill}` from {source} is unavailable ({reason})",
            skill=skill,
        )
        self.source: str = source
        self.reason: Literal["unsupported", "not_served", "invalid"] = reason


class SkillLoading(Protocol):
    """Loader of skill file contents.

    Called with a normalized relative POSIX path of a file of the skill, it returns
    the content of that file at the time of the call. It may be called concurrently.
    """

    async def __call__(
        self,
        path: str,
        /,
    ) -> ResourceContent: ...


class _SkillUnlisted(Protocol):
    def __call__(
        self,
        skill: str,
        /,
        *,
        source: str,
        path: str,
    ) -> SkillResourceMissing | SkillVerificationFailed: ...


def _verified_path(value: str) -> str:
    if _normalize_path(value) != value:
        raise ValueError(f"Skill resource path is not normalized: {value}")

    return value


def _verified_resources(
    value: Mapping[str, SkillResource] | Literal["dynamic"],
) -> Mapping[str, SkillResource] | Literal["dynamic"]:
    match value:
        case "dynamic":
            return value

        case resources:
            if "SKILL.md" not in resources:
                raise ValueError("Skill resources have to list SKILL.md")

            for path, resource in resources.items():
                if path != resource.path:
                    raise ValueError(f"Skill resource listed under a different path: {path}")

            return resources


@final
class SkillResource(State, serializable=True):
    """Single skill file referenced by relative path.

    Parameters
    ----------
    path : str
        Normalized relative file path in POSIX format.
    meta : Meta, optional
        Additional file metadata.
    """

    @classmethod
    def of(
        cls,
        path: str,
        *,
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create a skill resource with normalized path and metadata.

        Parameters
        ----------
        path : str
            Relative file path in POSIX format.
        meta : Meta | MetaValues | None, optional
            Additional file metadata.

        Returns
        -------
        resource : Self
            Skill resource instance.

        Raises
        ------
        ValueError
            If `path` is invalid, absolute, or traverses outside skill root.
        """
        return cls(
            path=_normalize_path(path),
            meta=Meta.of(meta),
        )

    path: Annotated[str, Verifier(_verified_path)]
    meta: Meta = Meta.empty


@final
class Skill(State):
    """Lazy definition of a Draive skill.

    A skill holds its discovery metadata and the list of its files; the content of
    a file, `SKILL.md` included, is read through the skill's loader at the time it
    is requested. A skill holds a loader, so it is not serializable, and two skills
    built separately are not equal even when built from one source.

    Parameters
    ----------
    name : str
        Skill name.
    description : str
        Human-readable skill description.
    resources : Mapping[str, SkillResource] | Literal["dynamic"]
        Skill files indexed by normalized relative path, always holding `SKILL.md`,
        or `"dynamic"` for a remote skill whose files are not listed.
    meta : Meta
        Additional skill metadata.
    """

    @classmethod
    def of(
        cls,
        name: str,
        /,
        *,
        description: str,
        instructions: str,
        files: Mapping[str, ResourceContent] = {},
        meta: Meta | MetaValues | None = None,
    ) -> Self:
        """Create an in-memory skill.

        `SKILL.md` is rendered from `name`, `description` and `instructions`.

        Parameters
        ----------
        name : str
            Skill name, following the Agent Skills name rules.
        description : str
            Human-readable skill description, 1-1024 characters long.
        instructions : str
            Instruction text following the `SKILL.md` frontmatter.
        files : Mapping[str, ResourceContent], optional
            Additional skill files indexed by relative path.
        meta : Meta | MetaValues | None, optional
            Additional skill metadata.

        Returns
        -------
        skill : Self
            Skill instance.

        Raises
        ------
        ValueError
            If `name` or `description` is invalid, or a path of `files` is invalid,
            duplicated after normalization or names `SKILL.md`.
        """
        frontmatter: str = yaml.safe_dump(
            {
                "name": _verified_name(name),
                "description": _verified_description(description),
            },
            sort_keys=False,
        )
        contents: dict[str, ResourceContent] = {
            "SKILL.md": ResourceContent.of(
                # the line break ends the last line, reading the file removes it again
                f"---\n{frontmatter}---\n{instructions}\n".encode(),
                mime_type="text/markdown",
            )
        }
        for path, content in files.items():
            normalized_path: str = _normalize_path(path)
            if normalized_path in contents:
                raise ValueError(f"Duplicate or reserved skill file path: {path}")

            contents[normalized_path] = content

        async def load(
            path: str,
            /,
        ) -> ResourceContent:
            # the skill requests only the paths it lists, all of them are here
            return contents[path]

        return cls(
            name=name,
            description=description,
            resources={path: SkillResource(path=path) for path in contents},
            meta=Meta.of(meta),
            _loading=load,
            _source="memory",
            _unlisted=_resource_missing,
        )

    @classmethod
    async def from_directory(
        cls,
        path: Path | str,
        /,
    ) -> Self:
        """Load a skill from a directory with `SKILL.md` and bundled files.

        Only `SKILL.md` and the directory listing are read; other files are read
        when requested.

        Parameters
        ----------
        path : Path | str
            Skill root directory path.

        Returns
        -------
        skill : Self
            Skill with metadata parsed from `SKILL.md` frontmatter and files
            indexed by relative paths.

        Raises
        ------
        SkillLoadingFailed
            If the directory or `SKILL.md` cannot be accessed.
        ValueError
            If `SKILL.md` is missing or its contents are invalid.
        """
        requested_path: Path = Path(path)
        # haiway Files refuses symlinked ancestors, resolve them up front
        root_path: Path = requested_path.resolve()
        skill_name: str = requested_path.name or requested_path.absolute().name
        source: str = str(requested_path)

        async def load(
            path: str,
            /,
        ) -> ResourceContent:
            try:
                async with Files.access(root_path / path) as file:
                    data: bytes = await file.read()

            except FileException as exc:
                raise SkillLoadingFailed(skill_name, source=source) from exc

            mime_type: str | None
            mime_type, _ = mimetypes.guess_type(PurePosixPath(path).name)
            return ResourceContent.of(
                data,
                mime_type=mime_type or "application/octet-stream",
            )

        try:
            entries = await Files.traverse(root_path, recursive=True)

        except FileException as exc:
            raise SkillLoadingFailed(skill_name, source=source) from exc

        resources: Mapping[str, SkillResource] = {
            resource.path: resource
            for resource in (
                SkillResource.of(entry.path.relative_to(root_path).as_posix())
                for entry in entries
                if not isinstance(entry, Directory)
            )
        }
        if "SKILL.md" not in resources:
            raise ValueError(f"Missing SKILL.md in skill directory: {root_path}")

        parsed_skill: ParsedSkillFile = ParsedSkillFile.from_file(
            (await load("SKILL.md")).to_bytes().decode("utf-8")
        )
        if parsed_skill.frontmatter.name != skill_name:
            raise ValueError(
                "SKILL.md frontmatter name must match its parent directory: "
                f"{parsed_skill.frontmatter.name} != {skill_name}"
            )

        return cls(
            name=parsed_skill.frontmatter.name,
            description=parsed_skill.frontmatter.description,
            resources=resources,
            meta=Meta.of(
                {
                    **ParsedFrontmatter.meta_values(parsed_skill.frontmatter.to_mapping()),
                    "skill_source": source,
                }
            ),
            _loading=load,
            _source=source,
            _unlisted=_resource_missing,
        )

    name: str
    description: str
    resources: Annotated[
        Mapping[str, SkillResource] | Literal["dynamic"],
        Verifier(_verified_resources),
    ]
    meta: Meta
    _loading: SkillLoading
    _source: str
    _unlisted: _SkillUnlisted

    def __init__(
        self,
        *,
        name: str,
        description: str,
        resources: Mapping[str, SkillResource] | Literal["dynamic"],
        meta: Meta,
        _loading: SkillLoading,
        _source: str,
        _unlisted: _SkillUnlisted,
    ) -> None:
        """Initialize the skill.

        Use `Skill.of` or `Skill.from_directory` to create skills.

        Raises
        ------
        ValueError
            If `resources` lists no `SKILL.md` or keys files by other than their paths.
        """
        super().__init__(
            name=name,
            description=description,
            # verified here as well to raise ValueError, construction wraps it otherwise
            resources=_verified_resources(resources),
            meta=meta,
            _loading=_loading,
            _source=_source,
            _unlisted=_unlisted,
        )

    def has_resource(
        self,
        path: str,
        /,
    ) -> bool:
        """Check if the skill lists a file under a relative path.

        Reads nothing.

        Parameters
        ----------
        path : str
            Relative POSIX-like path.

        Returns
        -------
        exists : bool
            `True` when the normalized path is listed, always `False` for a dynamic skill.

        Raises
        ------
        ValueError
            When path is absolute or traverses outside the skill root.
        """
        normalized_path: str = _normalize_path(path)
        match self.resources:
            case "dynamic":
                return False

            case resources:
                return normalized_path in resources

    async def resource(
        self,
        path: str,
        /,
    ) -> ResourceContent:
        """Load a skill file by a relative path through the skill's loader.

        Parameters
        ----------
        path : str
            Relative POSIX-like path. Supports `./` path segments.

        Returns
        -------
        content : ResourceContent
            Content of the file at the time of the call.

        Raises
        ------
        ValueError
            When path is absolute or traverses outside the skill root.
        SkillResourceMissing
            When a local or in-memory skill lists no file under the normalized path.
        SkillVerificationFailed
            When a remote skill lists no file under the normalized path, or the
            loaded content fails verification.
        SkillException
            When the loader fails to load the file.
        """
        normalized_path: str = _normalize_path(path)
        match self.resources:
            case "dynamic":
                return await self._loading(normalized_path)

            case resources:
                if normalized_path in resources:
                    return await self._loading(normalized_path)

                raise self._unlisted(
                    self.name,
                    source=self._source,
                    path=normalized_path,
                )

    async def instructions(self) -> ModelInstructions:
        """Load the instructions of the skill from its `SKILL.md`.

        Returns
        -------
        instructions : ModelInstructions
            Body of `SKILL.md` following its frontmatter.

        Raises
        ------
        SkillVerificationFailed
            With reason `"frontmatter"` when the frontmatter of `SKILL.md` is invalid
            or its `name` or `description` differs from the skill's.
        SkillException
            When `SKILL.md` cannot be loaded.
        """
        content: ResourceContent = await self.resource("SKILL.md")
        try:
            parsed_skill: ParsedSkillFile = ParsedSkillFile.from_file(
                content.to_bytes().decode("utf-8")
            )
            if not parsed_skill.frontmatter.describes(self):
                raise ValueError("SKILL.md frontmatter differs from the skill")

        except ValueError as exc:
            # no frontmatter values other than the name, they may carry anything
            ctx.log_warning(
                f"Skill `{self.name}` from {self._source} failed frontmatter verification"
            )
            raise SkillVerificationFailed(
                self.name,
                source=self._source,
                reason="frontmatter",
            ) from exc

        return parsed_skill.instructions

    def resources_tool(
        self,
        name: str = "read_resource",
        description: str = "Read a resource file by relative path. "
        "Use this when you need access to instructions details or referenced resources.",
    ) -> Tool:
        """Create a tool reading one skill file by relative path.

        Textual files decoding as UTF-8 are returned as text, other files as
        `ResourceContent`. Failures are reported to the model as `ToolError`. Over a
        dynamic skill the returned tool counts the bytes it reads, from zero for as
        long as it exists, and fails every call after which the count exceeds 16 MiB.

        Parameters
        ----------
        name : str, optional
            Tool name.
        description : str, optional
            Tool description presented to the model.

        Returns
        -------
        tool : Tool
            Tool reading skill files.
        """
        # owned by this tool alone, counts its reads of a dynamic skill (TDS-002 FR-68)
        reads: SkillReads = SkillReads()

        @tool(
            name=name,
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "format": "path",
                        "description": "Relative resource path",
                    },
                },
                "required": ("path",),
                "additionalProperties": False,
            },
        )
        async def load_resource(
            path: str,
        ) -> str | ResourceContent:
            try:
                normalized_path: str = _normalize_path(path)

            except ValueError as exc:
                raise ToolError(f"Invalid skill resource path `{path}`") from exc

            try:
                content: ResourceContent = await self.resource(normalized_path)

            except SkillException as exc:
                raise ToolError(_read_failure(exc, path=normalized_path)) from exc

            return reads.result(
                self,
                content,
                failure=f"Reading resource `{normalized_path}` of skill `{self.name}` failed",
            )

        return load_resource


_DYNAMIC_READ_LIMIT: Final[int] = 16_777_216  # 16 MiB


@final
class SkillReads:
    """The bytes one reader read of a dynamic skill and the rule turning a read file into a
    tool result; private to draive.

    A reader is a tool of ``Skill.resources_tool`` (TDS-002 FR-68) or an activation of the MCP
    skills tools (TDS-002 FR-67); each owns its own count.
    """

    __slots__ = ("_read",)

    def __init__(self) -> None:
        self._read: int = 0

    def counted(
        self,
        skill: Skill,
        content: ResourceContent,
        /,
    ) -> bytes:
        """Count the bytes of ``content`` when ``skill`` is dynamic and return them."""
        data: bytes = content.to_bytes()
        # a skill with a file list is verified against it instead (TDS-002 FR-26)
        if skill.resources == "dynamic":
            self._read += len(data)

        return data

    def result(
        self,
        skill: Skill,
        content: ResourceContent,
        /,
        *,
        failure: str,
    ) -> str | ResourceContent:
        """Count ``content`` read of ``skill`` and return it as text when it is textual and
        decodes as UTF-8, as content otherwise.

        Raises ``ToolError`` starting with ``failure`` when the count exceeds 16 MiB.
        """
        # no await between the update and the check, concurrent reads count together
        data: bytes = self.counted(skill, content)
        if self._read > _DYNAMIC_READ_LIMIT:
            raise ToolError(
                f"{failure}: size verification failed, the reads exceeded"
                f" {_DYNAMIC_READ_LIMIT} bytes"
            )

        if _is_textual_mime_type(content.mime_type):
            try:
                return data.decode("utf-8")

            except UnicodeDecodeError:
                pass

        return content


def _resource_missing(
    skill: str,
    /,
    *,
    source: str,
    path: str,
) -> SkillResourceMissing:
    return SkillResourceMissing(skill, path=path)


def _read_failure(
    exc: SkillException,
    /,
    *,
    path: str,
) -> str:
    failure: str
    match exc:
        case SkillResourceMissing():
            failure = "the resource is missing"

        case SkillVerificationFailed():
            failure = f"{exc.reason} verification failed"

        case SkillLoadingFailed():
            failure = "loading failed"

        case SkillUnavailable():
            failure = f"the skill is unavailable ({exc.reason})"

        case _:  # SkillException is open to subclasses of other modules
            failure = type(exc).__name__

    return f"Reading resource `{path}` of skill `{exc.skill}` failed: {failure}"


_NAME_PATTERN: re.Pattern[str] = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _verified_name(value: str) -> str:
    if not (1 <= len(value) <= 64):  # noqa: PLR2004
        raise ValueError("SKILL.md frontmatter name must be 1-64 characters long")

    if not _NAME_PATTERN.fullmatch(value):
        raise ValueError(
            "SKILL.md frontmatter name must contain only lowercase letters, numbers, "
            "and single hyphens between alphanumeric segments"
        )

    return value


def _verified_description(value: str) -> str:
    if not (1 <= len(value) <= 1024):  # noqa: PLR2004
        raise ValueError("SKILL.md frontmatter description must be 1-1024 characters long")

    return value


def _verified_compatibility(value: str | None) -> str | None:
    if value is not None and not (1 <= len(value) <= 500):  # noqa: PLR2004
        raise ValueError("SKILL.md frontmatter compatibility must be 1-500 characters long")

    return value


_FRONTMATTER_KEYS: frozenset[str] = frozenset(
    ("name", "description", "license", "compatibility", "metadata", "allowed-tools")
)


@final
class ParsedFrontmatter(State):
    name: Annotated[str, Verifier(_verified_name)]
    description: Annotated[str, Verifier(_verified_description)]
    license: str | None = None
    compatibility: Annotated[str | None, Verifier(_verified_compatibility)] = None
    metadata: Mapping[str, str] = Map()
    allowed_tools: Annotated[str | None, Alias("allowed-tools")] = None

    @staticmethod
    def meta_values(
        frontmatter: Mapping[str, BasicValue],
        /,
    ) -> Mapping[str, str]:
        """The values of a frontmatter a skill keeps in its meta: the string entries of
        ``metadata``, then the string values of the optional keys; any other value is left out,
        which keeps a remote entry valid whatever these hold (TDS-002 FR-52)."""
        metadata: BasicValue = frontmatter.get("metadata")
        return {
            **(
                {key: value for key, value in metadata.items() if isinstance(value, str)}
                if isinstance(metadata, Mapping)
                else {}
            ),
            **{
                key: value
                for key in ("license", "compatibility", "allowed-tools")
                if isinstance(value := frontmatter.get(key), str)
            },
        }

    def describes(
        self,
        skill: Skill,
        /,
    ) -> bool:
        """Whether the name and the description are the skill's."""
        return self.name == skill.name and self.description == skill.description


@final
class ParsedSkillFile(State):
    @classmethod
    def from_file(
        cls,
        content: str,
    ) -> ParsedSkillFile:
        source, body = _split_skill_file(content, window=len(content))
        return _parsed_skill_file(_loaded_frontmatter(source), _unterminated(body))

    @classmethod
    def with_values(
        cls,
        content: bytes,
        /,
    ) -> tuple[Mapping[str, BasicValue], ParsedSkillFile]:
        """Parse a UTF-8 ``SKILL.md`` as ``from_file`` does, parsing its YAML once, and map its
        frontmatter, with every key, to JSON values (TDS-002 D-30, FR-10, FR-27).

        Raises ``ValueError`` as ``from_file`` does, for content that is no UTF-8, for a
        frontmatter larger than 64 KiB, which is no mapping, nests nodes deeper than 8 or
        holds a value without a JSON value, and for a frontmatter holding a YAML anchor or
        alias. The closing line is searched only within the characters a frontmatter of 64 KiB
        can take, and the body is normalized only once the frontmatter was parsed.
        """
        # refused before parsing: YAML parses at about 2 s per MB on the event loop (TDS-002
        # FR-10, FR-27); the closing line is searched as far as a frontmatter of the limit
        # reaches: two characters a byte at most (`\r\n`), its last break, a closing line of five
        source, body = _split_skill_file(
            content.decode("utf-8"),
            window=2 * _FRONTMATTER_LIMIT + 7,
        )
        if len(source.encode("utf-8")) > _FRONTMATTER_LIMIT:
            raise ValueError(f"SKILL.md frontmatter is larger than {_FRONTMATTER_LIMIT} bytes")

        loaded: Any = _unaliased_frontmatter(source)
        if not isinstance(loaded, dict):
            raise ValueError("SKILL.md frontmatter is not a mapping")

        return (
            _json_object(cast(Mapping[object, object], loaded)),
            _parsed_skill_file(loaded, _unterminated(body)),
        )

    frontmatter: ParsedFrontmatter
    instructions: ModelInstructions


# the line breaks of `str.splitlines`, `\r\n` being one
_LINE_BREAKS: Final[str] = "\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
_OPENING_LINE: Final[re.Pattern[str]] = re.compile(f"---(?:\r\n|[{_LINE_BREAKS}]|\\Z)")
_CLOSING_LINE: Final[re.Pattern[str]] = re.compile(
    f"(?<=[{_LINE_BREAKS}])---(?:\r\n|[{_LINE_BREAKS}]|\\Z)"
)


def _split_skill_file(
    content: str,
    /,
    *,
    window: int,
) -> tuple[str, str]:
    # the YAML between the `---` lines, normalized, and the body as it is, the closing line
    # searched within `window` characters after the opening one, so a longer file is not read
    # further
    content = content.removeprefix("﻿")
    if not content:
        raise ValueError("SKILL.md is empty")

    opening: re.Match[str] | None = _OPENING_LINE.match(content)
    if opening is None:
        raise ValueError("SKILL.md frontmatter is missing")

    # a match the window cuts short closes a frontmatter too long for it, which the caller
    # refuses by its size
    closing: re.Match[str] | None = _CLOSING_LINE.search(
        content,
        opening.end(),
        opening.end() + window,
    )
    if closing is None:
        raise ValueError("SKILL.md frontmatter is not closed")

    return _unterminated(content[opening.end() : closing.start()]), content[closing.end() :]


# bytes of the UTF-8 frontmatter text between the `---` lines, line breaks as `\n` and
# without the one ending its last line, that ``ParsedSkillFile.with_values`` parses at most
_FRONTMATTER_LIMIT: Final[int] = 65_536  # 64 KiB


# nodes a frontmatter ``ParsedSkillFile.with_values`` parses nests at most, its root mapping
# the first: Agent Skills take 3, a string of the `metadata` map; PyYAML takes seconds for
# flow collections nested hundreds deep within the size limit (TDS-002 FR-10, FR-27)
_FRONTMATTER_DEPTH: Final[int] = 8


class _UnaliasedLoader(yaml.SafeLoader):
    """A ``SafeLoader`` refusing every anchor and alias while composing, before any value is
    constructed: nested aliases expand exponentially once mapped to JSON values (TDS-002
    FR-10, FR-27); and refusing a node nested deeper than ``_FRONTMATTER_DEPTH`` before it is
    read."""

    def __init__(
        self,
        stream: str,
    ) -> None:
        super().__init__(stream)
        # the nodes being composed, of this loader alone
        self._depth: int = 0

    def compose_node(
        self,
        parent: yaml.Node | None,
        index: int,
    ) -> yaml.Node | None:
        if self._depth == _FRONTMATTER_DEPTH:
            raise ValueError(f"SKILL.md frontmatter nests nodes deeper than {_FRONTMATTER_DEPTH}")

        self._depth += 1
        node: yaml.Node | None = super().compose_node(parent, index)
        self._depth -= 1
        # an anchor is kept from its node on, before any node completes, so the node of the
        # first anchor or of its first child fails; an alias without one is malformed
        if self.anchors:
            raise ValueError("SKILL.md frontmatter holds a YAML anchor or alias")

        return node


# what PyYAML raises for a malformed frontmatter: its own errors, and those its constructors
# let out for malformed tagged values (`!!int`, `!!bool abc`, an overflowing sexagesimal)
_MALFORMED: Final[tuple[type[Exception], ...]] = (
    yaml.YAMLError,
    ArithmeticError,
    AttributeError,
    LookupError,
    TypeError,
)


def _loaded_frontmatter(
    source: str,
    /,
) -> Any:
    try:
        return yaml.safe_load(source)

    except _MALFORMED as exc:
        raise ValueError("SKILL.md frontmatter is malformed") from exc


def _unaliased_frontmatter(
    source: str,
    /,
) -> Any:
    try:
        # as yaml.safe_load, without its dispose, which only breaks the loader's cycles early
        return _UnaliasedLoader(source).get_single_data()

    except _MALFORMED as exc:
        raise ValueError("SKILL.md frontmatter is malformed") from exc


def _parsed_skill_file(
    frontmatter: Any,
    body: str,
    /,
) -> ParsedSkillFile:
    try:
        if isinstance(frontmatter, Mapping):
            # other agent skill formats define additional keys, ignore what is unknown
            frontmatter = {
                key: value
                for key, value in cast(Mapping[Any, Any], frontmatter).items()
                if key in _FRONTMATTER_KEYS
            }

        parsed_frontmatter = ParsedFrontmatter.from_mapping(frontmatter)

    except (TypeError, ValueError, ValidationError) as exc:
        raise ValueError(f"SKILL.md frontmatter is malformed: {exc}") from exc

    return ParsedSkillFile(
        frontmatter=parsed_frontmatter,
        instructions=body,
    )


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
        case str() | bool() | None:
            return value

        case int():
            # one with too many digits for a decimal string, so for JSON, raises ValueError
            str(value)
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


def _normalize_path(path: str) -> str:
    normalized_path: PurePosixPath = PurePosixPath(path)

    if not normalized_path.parts:
        raise ValueError(f"Invalid resource path: {path}")

    # `//` starts an absolute path as `/` does
    if normalized_path.is_absolute() or normalized_path.parts[0].startswith("~"):
        raise ValueError(f"Invalid resource path: {path}")

    for segment in normalized_path.parts:
        if segment == "..":
            raise ValueError(f"Invalid resource path: {path}")

    return str(normalized_path)


def _unterminated(text: str) -> str:
    # line breaks of any form become `\n`, the break ending the last line is no part of the
    # text (TDS-002 FR-49); `\r\n` first, as one break
    text = text.replace("\r\n", "\n")
    for line_break in _LINE_BREAKS:
        text = text.replace(line_break, "\n")

    return text.removesuffix("\n")


def _is_textual_mime_type(mime_type: str) -> bool:
    normalized: str = mime_type.partition(";")[0].lower()
    return (
        normalized.startswith("text/")
        or normalized
        in {
            "application/javascript",
            "application/json",
            "application/sql",
            "application/xml",
            "application/yaml",
        }
        or normalized.endswith(("+json", "+xml"))
    )
