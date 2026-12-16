import mimetypes
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Final, Literal, Protocol, Self, cast, final

import yaml
from haiway import (
    Alias,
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
                    **parsed_skill.frontmatter.metadata,
                    **parsed_skill.frontmatter.optional_metadata,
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
            if (
                parsed_skill.frontmatter.name != self.name
                or parsed_skill.frontmatter.description != self.description
            ):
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
        # owned by this tool alone, counts its reads of a dynamic skill
        read_bytes: int = 0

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
            nonlocal read_bytes
            try:
                normalized_path: str = _normalize_path(path)

            except ValueError as exc:
                raise ToolError(f"Invalid skill resource path `{path}`") from exc

            try:
                content: ResourceContent = await self.resource(normalized_path)

            except SkillException as exc:
                raise ToolError(_read_failure(exc, path=normalized_path)) from exc

            data: bytes = content.to_bytes()
            if self.resources == "dynamic":
                # no await between the check and the update, concurrent calls count together
                read_bytes += len(data)
                if read_bytes > DYNAMIC_READ_LIMIT:
                    raise ToolError(
                        f"Reading resource `{normalized_path}` of skill `{self.name}` failed: "
                        f"size verification failed, reads of this tool exceeded "
                        f"{DYNAMIC_READ_LIMIT} bytes"
                    )

            if is_textual_mime_type(content.mime_type):
                try:
                    return data.decode("utf-8")

                except UnicodeDecodeError:
                    pass

            return content

        return load_resource


DYNAMIC_READ_LIMIT: Final[int] = 16_777_216  # 16 MiB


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

    @property
    def optional_metadata(self) -> Meta:
        return Meta.of(
            {
                **({"license": self.license} if self.license is not None else {}),
                **({"compatibility": self.compatibility} if self.compatibility is not None else {}),
                **({"allowed-tools": self.allowed_tools} if self.allowed_tools is not None else {}),
            }
        )


@final
class ParsedSkillFile(State):
    @classmethod
    def from_file(
        cls,
        content: str,
    ) -> ParsedSkillFile:
        content = content.removeprefix("﻿")
        if not content:
            raise ValueError("SKILL.md is empty")

        lines: Sequence[str] = content.splitlines(keepends=True)
        if not lines or _unterminated(lines[0]) != "---":
            raise ValueError("SKILL.md frontmatter is missing")

        closing: int | None = next(
            (index for index, line in enumerate(lines) if index and _unterminated(line) == "---"),
            None,
        )
        if closing is None:
            raise ValueError("SKILL.md frontmatter is not closed")

        frontmatter_source: str = "\n".join(_unterminated(line) for line in lines[1:closing])
        body: Sequence[str] = lines[closing + 1 :]

        try:
            frontmatter = yaml.safe_load(frontmatter_source)

        except yaml.YAMLError as exc:
            raise ValueError("SKILL.md frontmatter is malformed") from exc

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
            frontmatter_source=frontmatter_source,
            # line breaks of any form become `\n`, the break ending the last line is no part of
            # the instructions (TDS-002 FR-49)
            instructions="\n".join(_unterminated(line) for line in body),
        )

    frontmatter: ParsedFrontmatter
    # the YAML between the `---` lines, which draive.mcp serves with every key (TDS-002 FR-10)
    frontmatter_source: str
    instructions: ModelInstructions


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


def _unterminated(line: str) -> str:
    return line.splitlines()[0]


def is_textual_mime_type(mime_type: str) -> bool:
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
