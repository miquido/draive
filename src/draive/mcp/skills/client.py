from base64 import b64decode
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from hashlib import sha256
from time import monotonic_ns
from typing import Annotated, Any, ClassVar, Final, Literal, final
from urllib.parse import unquote

from haiway import Alias, BasicValue, Meta, Missing, State, ValidationError, ctx

from draive.mcp.client import MCPClient
from draive.mcp.extensions import MCPClientExtension, expiry, listing_deadline, loggable
from draive.mcp.skills.types import (
    MCP_SKILLS_EXTENSION,
    MCPDirectoryReadResult,
    MCPDynamicSkillManifest,
    MCPReceivedSkill,
    MCPSkillEntry,
    MCPSkillFile,
    MCPSkillManifest,
    check_directory_child,
    skill_entry,
)
from draive.mcp.types import (
    INVALID_PARAMS,
    MCPBlobResourceContents,
    MCPException,
    MCPInvalidMessage,
    MCPProtocolError,
    MCPReadResourceResult,
    MCPResource,
    MCPTextResourceContents,
)
from draive.resources import ResourceContent
from draive.skills.types import (
    ParsedFrontmatter,
    ParsedSkillFile,
    Skill,
    SkillException,
    SkillLoading,
    SkillLoadingFailed,
    SkillReads,
    SkillResource,
    SkillResourceMissing,
    SkillUnavailable,
    SkillVerificationFailed,
)
from draive.tools import Tool, ToolError, ToolsProvider, tool

__all__ = ("MCPSkillsClient",)

_SKILL_FILE: Final[str] = "SKILL.md"
# skills a search returns at most (FR-56)
_SEARCH_LIMIT: Final[int] = 20


@final
class _SkillsPage(State):
    """A ``skills/list`` result, its entries decoded one by one (TDS-002 FR-52)."""

    skills: Sequence[BasicValue]
    next_cursor: Annotated[str | Missing, Alias("nextCursor")] = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing


@final
class _SkillGot(State):
    """A ``skills/get`` result, its entry decoded on its own (TDS-002 FR-52)."""

    skill: BasicValue
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing


@final
class _RemoteSkill(State):
    """A skill of the server with the entry it was built from and verifies against (FR-46)."""

    skill: Skill
    entry: MCPSkillEntry

    @property
    def directory(self) -> str:
        """URI of the skill's root directory, without a trailing slash."""
        return self.entry.uri.removesuffix(f"/{_SKILL_FILE}")

    def covers(
        self,
        uri: str,
        /,
    ) -> bool:
        """Whether ``uri`` is the root directory of the skill or a normalized path below it.

        A path with an empty, ``.`` or ``..`` segment, also once percent-decoded, or with an
        encoded ``/`` is not covered: it must not escape the root on a server normalizing it
        (FR-47), as no listed file has one (FR-52).
        """
        if uri == self.directory:
            return True

        path: str = uri.removeprefix(f"{self.directory}/")
        return path != uri and all(
            segment not in ("", ".", "..") and "/" not in segment
            for segment in (unquote(segment) for segment in path.split("/"))
        )


@final
class _Listing(State):
    """A complete listing, reusable until ``expires``, a monotonic_ns (FR-24)."""

    skills: Sequence[_RemoteSkill]
    expires: int


@final
class _Got(State):
    """A ``skills/get`` result, reusable until ``expires``, a monotonic_ns (FR-24)."""

    remote: _RemoteSkill
    expires: int


@final
class _Directory(State):
    """The children of a directory of a skill, child directories with ``inode/directory``."""

    children: Sequence[MCPResource]


@final
class _DirectoryUnavailable(State):
    """The server reads no directories (FR-31)."""


type _SkillRead = ResourceContent | _Directory | _DirectoryUnavailable


@final
class MCPSkillsClient:
    """The skills of an MCP server, through the Beta skills extension.

    The extension (``io.modelcontextprotocol/skills``) is opt-in: the wrapped client declares
    it only when built with ``extensions=(MCPSkillsClient,)``. Skills are lazy: listing or
    getting them reads no file, and every file read is verified against the entry the skill
    was built from, by size and SHA-256 digest and, for ``SKILL.md``, by frontmatter. The
    wrapper keeps the listing and the entries for their ``ttlMs`` and every verified file for
    as long as it lives; a verification failure drops what it keeps of that skill.

    Examples
    --------
    >>> client = MCPClient.streamable_http("docs", url=url, extensions=(MCPSkillsClient,))
    >>> skills = MCPSkillsClient(client)
    >>> async with ctx.scope("app", disposables=(client,)):
    ...     for skill in await skills.skills():
    ...         print(skill.name, skill.description)
    """

    __MCP_CLIENT_EXTENSION__: ClassVar[MCPClientExtension] = MCPClientExtension(
        identifier=MCP_SKILLS_EXTENSION,
        settings={},
        unsupported="core",
        result_types={},
    )

    __slots__ = ("_client", "_entries", "_files", "_invalidations", "_listing")

    def __init__(
        self,
        client: MCPClient,
        /,
    ) -> None:
        """Wrap a client built with the extension; sends nothing.

        Parameters
        ----------
        client
            The client, owned by the caller, who enters and exits it.

        Raises
        ------
        ValueError
            When ``client`` was not built with ``MCPSkillsClient`` in ``extensions``.
        """
        if not client.__mcp_carries__(MCPSkillsClient):
            raise ValueError(
                "MCPSkillsClient needs a client built with extensions=(MCPSkillsClient,)"
            )

        self._client: MCPClient = client
        # the last complete listing while it may be reused, None otherwise (FR-24)
        self._listing: _Listing | None = None
        # skills/get results by requested URI, only those that may be reused (FR-24)
        self._entries: dict[str, _Got] = {}
        # verified file contents by URI and digest (FR-55)
        self._files: dict[tuple[str, str], ResourceContent] = {}
        # verification failures so far: a result requested before one is not kept (FR-45)
        self._invalidations: int = 0

    async def skills(self) -> Sequence[Skill]:
        """List the skills of the server as lazy skills, reading no file.

        The listing follows ``nextCursor`` until it is absent or repeats, its pages within
        one ``request_timeout`` of the client, and is reused while the smallest ``ttlMs`` of
        its pages has not passed. Invalid entries are skipped with a warning.

        Returns
        -------
        Sequence[Skill]
            One skill per valid entry in the order received; empty when the server does not
            declare the extension, or declares a ``revision`` of it.

        Raises
        ------
        MCPException
            When the client is not entered, or any failure of ``MCPClient.request``.
        MCPTimeout
            When the pages of the listing take longer than ``request_timeout`` together.
        MCPInvalidMessage
            When a ``skills/list`` result is invalid.
        """
        return tuple(remote.skill for remote in await self.__mcp_listed__())

    async def skill(
        self,
        uri: str,
        /,
    ) -> Skill:
        """Get one skill by the URI of its ``SKILL.md``, listed or not, reading no file.

        A skill of a listing or ``skills/get`` result whose ``ttlMs`` has not passed is
        reused; otherwise ``skills/get`` is sent.

        Parameters
        ----------
        uri
            The URI of the skill's ``SKILL.md``.

        Returns
        -------
        Skill
            The lazy skill.

        Raises
        ------
        SkillUnavailable
            With reason ``"unsupported"`` when the server does not declare the extension
            (nothing is sent), ``"not_served"`` when it answers ``-32602`` and ``"invalid"``
            for an invalid entry.
        MCPException
            When the client is not entered, or any other failure of ``MCPClient.request``.
        MCPInvalidMessage
            When the ``skills/get`` result is invalid.
        """
        return (await self.__mcp_skill__(uri)).skill

    @staticmethod
    def tools(
        *clients: MCPSkillsClient,
        skills_limit: int = 100,
    ) -> ToolsProvider:
        """The skills tools of one or more servers.

        ``load()`` of the provider returns ``read_skill``, whose description lists the first
        ``skills_limit`` skills of the clients, ``read_skill_resource`` and, when more skills
        exist, ``search_skills``. Each call of ``tools`` returns a provider with its own
        activation registry, which lives as long as the provider: ``read_skill_resource``
        reads only files of skills ``read_skill`` activated through it. A provider keeps the
        activations and read counts of one agent or conversation, so create one per agent or
        conversation: sharing a provider shares them. A client whose skills can not be
        listed is left out with a warning. Failures reach the model as ``ToolError`` naming
        the server and the URI.

        Parameters
        ----------
        *clients
            The wrapped clients, entered by their owners; at least one, with distinct
            identifiers.
        skills_limit
            How many skills the description of ``read_skill`` lists.

        Returns
        -------
        ToolsProvider
            The provider of the tools.

        Raises
        ------
        ValueError
            When given no client, two clients with one identifier or a ``skills_limit``
            below 1.

        Examples
        --------
        >>> skills = MCPSkillsClient(client)
        >>> async with ctx.scope("app", disposables=(client,)):
        ...     tools = await MCPSkillsClient.tools(skills).load()
        """
        if not clients:
            raise ValueError("MCPSkillsClient.tools needs at least one client")

        if skills_limit < 1:
            raise ValueError("MCPSkillsClient.tools needs a skills_limit of at least 1")

        identified: dict[str, MCPSkillsClient] = {}
        for client in clients:
            identifier: str = client._client.identifier
            if identifier in identified:
                raise ValueError(f"Duplicate MCP client identifier: {identifier}")

            identified[identifier] = client

        return ToolsProvider(loading=_SkillsTools(identified, skills_limit).load)

    # --- private to draive.mcp: used by the skills tools ---

    async def __mcp_listed__(self) -> Sequence[_RemoteSkill]:
        if self._settings() is None:
            return ()  # no request of an undeclared extension (FR-21, FR-22)

        match self._listing:
            case _Listing(skills=skills, expires=expires) if monotonic_ns() < expires:
                return skills

            case _:
                pass  # none, or stale

        invalidations: int = self._invalidations
        listing: _Listing = await self._listing_requested()
        # none kept when a verification failure came while it was requested (FR-45)
        if invalidations == self._invalidations:
            self._listing = listing if monotonic_ns() < listing.expires else None

        return listing.skills

    async def _listing_requested(self) -> _Listing:
        skills: list[_RemoteSkill] = []
        expiries: list[int] = []
        cursor: str | None = None
        requested: set[str | None] = {cursor}
        # one deadline over every page, as for the core listings (TDS-001 FR-19)
        async with listing_deadline(
            "skills/list",
            limit=self._client.__mcp_session__().request_timeout,
            server=self._client.identifier,
        ):
            while True:
                page: _SkillsPage = self._decoded(
                    _SkillsPage,
                    await self._client.request(
                        "skills/list",
                        {} if cursor is None else {"cursor": cursor},
                    ),
                    method="skills/list",
                )
                expiries.append(expiry(page.ttl_ms))
                for value in page.skills:
                    try:
                        skills.append(self._remote(value))

                    # one invalid entry does not hide the others (FR-52)
                    except ValueError as exc:
                        self._log_invalid(value, exc)

                # a cursor requested before means the server cycles (FR-23)
                if page.next_cursor is Missing or page.next_cursor in requested:
                    break

                cursor = page.next_cursor
                requested.add(cursor)

        # a listing is as fresh as its stalest page (FR-24)
        return _Listing(skills=tuple(skills), expires=min(expiries))

    async def __mcp_skill__(
        self,
        uri: str,
        /,
    ) -> _RemoteSkill:
        source: str = f"{self._client.identifier} {uri}"
        if self._settings() is None:  # nothing is sent (FR-21)
            raise SkillUnavailable(uri, source=source, reason="unsupported")

        cached: _RemoteSkill | None = self._cached(uri)
        if cached is not None:
            return cached

        invalidations: int = self._invalidations
        result: Mapping[str, BasicValue]
        try:
            result = await self._client.request("skills/get", {"uri": uri})

        except MCPProtocolError as exc:
            if exc.code == INVALID_PARAMS:  # the server serves no such skill (FR-43)
                raise SkillUnavailable(uri, source=source, reason="not_served") from exc

            raise

        got: _SkillGot = self._decoded(_SkillGot, result, method="skills/get")
        remote: _RemoteSkill
        try:
            remote = self._remote(got.skill)
            if remote.entry.uri != uri:  # identity is the server and the URI (FR-30)
                raise ValueError("Skill entry URI differs from the requested URI")

        except ValueError as exc:
            self._log_invalid(got.skill, exc)
            raise SkillUnavailable(uri, source=source, reason="invalid") from exc

        expires: int = expiry(got.ttl_ms)
        now: int = monotonic_ns()
        if invalidations == self._invalidations and now < expires:
            # stale results are dropped on the way, so only reusable ones are kept
            self._entries = {
                key: kept
                for key, kept in self._entries.items()
                if now < kept.expires and key != uri
            }
            self._entries[uri] = _Got(remote=remote, expires=expires)

        return remote

    def _cached(
        self,
        uri: str,
        /,
    ) -> _RemoteSkill | None:
        # a reusable skills/get result, or the entry of a reusable listing, which is
        # complete (FR-24); None when there is neither
        now: int = monotonic_ns()
        match self._entries.get(uri):
            case _Got(remote=remote, expires=expires) if now < expires:
                return remote

            case _:
                pass  # none, or stale

        match self._listing:
            case _Listing(skills=skills, expires=expires) if now < expires:
                return next((remote for remote in skills if remote.entry.uri == uri), None)

            case _:
                return None  # none, or stale

    async def __mcp_resource_at__(
        self,
        remote: _RemoteSkill,
        uri: str,
        /,
    ) -> _SkillRead:
        """Read the file or the directory at ``uri``, which ``remote`` covers (FR-31, FR-44,
        FR-69).

        A file of a skill with a file list is read through the skill, a directory above its
        files is listed filtered to them; any other URI fails verification as unlisted. A
        URI of a dynamic skill is read as a file first and, when the server answers
        ``-32602`` and reads directories, listed unfiltered.

        Raises what reading the skill raises.
        """
        match remote.entry:
            case MCPSkillManifest() as entry:
                return await self._listed_resource_at(remote, entry, uri)

            case MCPDynamicSkillManifest() as entry:
                return await self._dynamic_resource_at(remote, entry, uri)

    async def _listed_resource_at(
        self,
        remote: _RemoteSkill,
        entry: MCPSkillManifest,
        uri: str,
        /,
    ) -> _SkillRead:
        for file in entry.resources:
            if file.uri == uri:
                return await remote.skill.resource(file.uri.removeprefix(f"{remote.directory}/"))

        files: Sequence[str] = sorted(file.uri for file in entry.resources)
        if not _above(files, uri):  # a read of an unlisted file (FR-44)
            raise self._verification_failed(entry, remote.skill.name, "unlisted")

        match await self._directory(remote, uri):
            case _Directory(children=children):
                # a live listing does not extend the held entry (FR-31)
                return _Directory(
                    children=tuple(
                        child
                        for child in children
                        if _holds(files, child.uri)
                        or (remote.covers(child.uri) and _above(files, child.uri))
                    )
                )

            case _DirectoryUnavailable() as unavailable:
                return unavailable

    async def _dynamic_resource_at(
        self,
        remote: _RemoteSkill,
        entry: MCPDynamicSkillManifest,
        uri: str,
        /,
    ) -> _SkillRead:
        if uri == entry.uri:  # through the skill, verifying the frontmatter (FR-27)
            return await remote.skill.resource(_SKILL_FILE)

        try:
            return await self._read(entry, remote.skill.name, uri)

        except SkillResourceMissing:
            # no file there, perhaps a directory (FR-69); missing on a server reading no
            # directories
            match await self._directory(remote, uri):
                case _Directory() as directory:
                    return directory

                case _DirectoryUnavailable():
                    raise

    async def _directory(
        self,
        remote: _RemoteSkill,
        uri: str,
        /,
    ) -> _Directory | _DirectoryUnavailable:
        settings: Mapping[str, BasicValue] | None
        try:
            settings = self._settings()

        except MCPException as exc:  # not entered, as a request would fail
            raise self._read_failed(remote.entry, remote.skill.name, uri, exc) from exc

        if settings is None or settings.get("directoryRead") is not True:
            return _DirectoryUnavailable()  # no directory read is sent (FR-31)

        children: list[MCPResource] = []
        cursor: str | None = None
        requested: set[str | None] = {cursor}
        try:
            # one deadline over every page, as for the core listings (TDS-001 FR-19)
            async with listing_deadline(
                "resources/directory/read",
                limit=self._client.__mcp_session__().request_timeout,
                server=self._client.identifier,
            ):
                while True:
                    page: MCPDirectoryReadResult = self._decoded(
                        MCPDirectoryReadResult,
                        await self._client.request(
                            "resources/directory/read",
                            {"uri": uri} if cursor is None else {"uri": uri, "cursor": cursor},
                        ),
                        method="resources/directory/read",
                    )
                    for child in page.resources:
                        try:
                            check_directory_child(child)

                        # one invalid child does not hide the others (FR-52)
                        except ValueError as exc:
                            ctx.log_warning(
                                "MCP skills client %s skipped the invalid child %s of %s: %s",
                                self._client.identifier,
                                loggable(child.uri),
                                loggable(uri),
                                exc,  # the rule violated, never a value
                            )
                            continue

                        children.append(child)

                    # a cursor requested before means the server cycles (FR-64)
                    if page.next_cursor is Missing or page.next_cursor in requested:
                        break

                    cursor = page.next_cursor
                    requested.add(cursor)

        # a passed deadline fails as a page timing out does (FR-34)
        except MCPException as exc:
            raise self._read_failed(remote.entry, remote.skill.name, uri, exc) from exc

        return _Directory(children=tuple(children))

    # --- building skills ---

    def _remote(
        self,
        value: BasicValue,
        /,
    ) -> _RemoteSkill:
        # raises ValueError naming the violated rule, never a received value (FR-52)
        if not isinstance(value, Mapping):
            raise ValueError("Skill entry is no object")

        received: MCPReceivedSkill = skill_entry(value)
        name: str = received.name
        root: str = received.entry.uri.removesuffix(_SKILL_FILE)  # keeps the slash ending it
        match received.entry:
            case MCPSkillManifest() as entry:
                files: Mapping[str, MCPSkillFile] = {
                    file.uri.removeprefix(root): file for file in entry.resources
                }

                async def load_listed(
                    path: str,
                    /,
                ) -> ResourceContent:
                    if path == _SKILL_FILE:
                        content, _ = await self._skill_file(entry, name)
                        return content

                    # the skill requests only the paths it lists (FR-44)
                    return await self._verified(entry, name, files[path])

                return self._built(received, _skill_resources(files), load_listed)

            case MCPDynamicSkillManifest() as entry:

                async def load_dynamic(
                    path: str,
                    /,
                ) -> ResourceContent:
                    if path == _SKILL_FILE:
                        content, _ = await self._skill_file(entry, name)
                        return content

                    return await self._read(entry, name, f"{root}{path}")  # unverified (FR-28)

                return self._built(received, "dynamic", load_dynamic)

    def _built(
        self,
        received: MCPReceivedSkill,
        resources: Mapping[str, SkillResource] | Literal["dynamic"],
        loading: SkillLoading,
        /,
    ) -> _RemoteSkill:
        entry: MCPSkillEntry = received.entry

        def unlisted(
            skill: str,
            /,
            *,
            source: str,
            path: str,
        ) -> SkillVerificationFailed:
            # a read of a file the held entry does not list (FR-44); a dynamic skill lists
            # no files, so it never asks
            return self._verification_failed(entry, skill, "unlisted")

        return _RemoteSkill(
            skill=Skill(
                name=received.name,
                description=received.description,
                resources=resources,
                meta=Meta.of(
                    {
                        **ParsedFrontmatter.meta_values(entry.frontmatter),
                        "mcp_server": self._client.identifier,
                        "skill_uri": entry.uri,
                    }
                ),
                _loading=loading,
                _source=f"{self._client.identifier} {entry.uri}",
                _unlisted=unlisted,
            ),
            entry=entry,
        )

    # --- reading and verifying files ---

    async def __mcp_skill_file__(
        self,
        remote: _RemoteSkill,
        /,
    ) -> tuple[ResourceContent, ParsedSkillFile]:
        """Read the ``SKILL.md`` of ``remote`` as the skill reads it, with the parse that
        verified it.

        Raises what reading the skill raises.
        """
        return await self._skill_file(remote.entry, remote.skill.name)

    async def _skill_file(
        self,
        entry: MCPSkillEntry,
        name: str,
        /,
    ) -> tuple[ResourceContent, ParsedSkillFile]:
        content: ResourceContent
        match entry:
            case MCPSkillManifest():
                content = await self._verified(
                    entry,
                    name,
                    # every entry lists its SKILL.md (FR-52)
                    next(file for file in entry.resources if file.uri == entry.uri),
                )

            case MCPDynamicSkillManifest():
                content = await self._read(entry, name, entry.uri)

        # also of a cached file: another entry may hold the same file with another frontmatter
        return content, self._check_frontmatter(entry, name, content)

    async def _verified(
        self,
        entry: MCPSkillManifest,
        name: str,
        file: MCPSkillFile,
        /,
    ) -> ResourceContent:
        key: tuple[str, str] = (file.uri, file.digest)
        invalidations: int = self._invalidations
        content: ResourceContent | None = self._files.get(key)
        if content is None:
            content = await self._read(entry, name, file.uri)
            data: bytes = content.to_bytes()
            # the size first, the digest is not computed for a file of another size (FR-26)
            if len(data) != file.size:
                raise self._verification_failed(entry, name, "size")

            # inline on the event loop, a deliberate exception (NFR-2, D-22)
            if f"sha256:{sha256(data).hexdigest()}" != file.digest:
                raise self._verification_failed(entry, name, "digest")

        # verified bytes only (FR-55), none kept when a verification failure came while the
        # file was read (FR-45); a SKILL.md whose frontmatter fails next is dropped with the
        # files of its skill (FR-27)
        if invalidations == self._invalidations:
            self._files[key] = content

        return content

    async def _read(
        self,
        entry: MCPSkillEntry,
        name: str,
        uri: str,
        /,
    ) -> ResourceContent:
        contents: MCPReadResourceResult
        try:
            contents = self._decoded(
                MCPReadResourceResult,
                # the URI as the server sent it, never scoped by the client identifier
                await self._client.request("resources/read", {"uri": uri}),
                method="resources/read",
            )
            match contents.contents:
                case [MCPTextResourceContents(text=text, mime_type=mime_type)]:
                    encoded: bytes
                    try:  # the bytes of a text are its UTF-8 encoding (FR-26, D-13)
                        encoded = text.encode()

                    # a lone surrogate; not chained: the exception quotes the received text
                    except UnicodeEncodeError:
                        raise MCPInvalidMessage(
                            "MCP server answered resources/read with a text without UTF-8 encoding",
                            server=self._client.identifier,
                        ) from None

                    return ResourceContent.of(
                        encoded,
                        mime_type="text/plain" if mime_type is Missing else mime_type,
                    )

                case [MCPBlobResourceContents(blob=blob, mime_type=mime_type)]:
                    data: bytes
                    try:
                        data = b64decode(blob, validate=True)

                    # not chained: the exception may quote the received data
                    except ValueError:
                        raise MCPInvalidMessage(
                            "MCP server answered resources/read with an invalid blob",
                            server=self._client.identifier,
                        ) from None

                    return ResourceContent.of(
                        data,
                        mime_type="application/octet-stream" if mime_type is Missing else mime_type,
                    )

                case _:
                    raise MCPInvalidMessage(
                        "MCP server answered resources/read of a skill file with other than"
                        " one content",
                        server=self._client.identifier,
                    )

        except MCPException as exc:
            raise self._read_failed(entry, name, uri, exc) from exc

    def _read_failed(
        self,
        entry: MCPSkillEntry,
        name: str,
        uri: str,
        exc: MCPException,
        /,
    ) -> SkillResourceMissing | SkillLoadingFailed:
        if isinstance(exc, MCPProtocolError) and exc.code == INVALID_PARAMS:
            # an unknown file or directory (FR-34, FR-69)
            return SkillResourceMissing(
                name,
                path=uri.removeprefix(entry.uri.removesuffix(_SKILL_FILE)),
            )

        return SkillLoadingFailed(name, source=f"{self._client.identifier} {uri}")

    def _check_frontmatter(
        self,
        entry: MCPSkillEntry,
        name: str,
        content: ResourceContent,
        /,
    ) -> ParsedSkillFile:
        values: Mapping[str, BasicValue]
        parsed: ParsedSkillFile
        try:  # parsed as the server parses it (FR-10, FR-27)
            values, parsed = ParsedSkillFile.with_values(content.to_bytes())

        # no JSON value, or no frontmatter at all
        except ValueError as exc:
            raise self._verification_failed(entry, name, "frontmatter") from exc

        if not _same(values, entry.frontmatter):
            raise self._verification_failed(entry, name, "frontmatter")

        return parsed

    def _verification_failed(
        self,
        entry: MCPSkillEntry,
        name: str,
        reason: Literal["digest", "size", "frontmatter", "unlisted"],
        /,
    ) -> SkillVerificationFailed:
        # no content and no frontmatter value but the name (FR-39)
        ctx.log_warning(
            "MCP skills client %s: skill %s failed %s verification",
            self._client.identifier,
            loggable(entry.uri),
            reason,
        )
        # refreshed on the next use, the failed read is not retried (FR-45, D-31)
        self._invalidations += 1
        self._listing = None
        self._entries.pop(entry.uri, None)
        root: str = entry.uri.removesuffix(_SKILL_FILE)
        self._files = {
            key: content for key, content in self._files.items() if not key[0].startswith(root)
        }
        return SkillVerificationFailed(
            name,
            source=f"{self._client.identifier} {entry.uri}",
            reason=reason,
        )

    # --- helpers ---

    def _settings(self) -> Mapping[str, BasicValue] | None:
        # raises when the client is not entered, before any cache is read (FR-21); None
        # when the server does not declare the extension, or a revision of it (FR-22)
        declared: Mapping[str, Mapping[str, BasicValue]] | Missing = (
            self._client.description.capabilities.extensions
        )
        if declared is Missing:
            return None

        settings: Mapping[str, BasicValue] | None = declared.get(MCP_SKILLS_EXTENSION)
        if settings is None or "revision" in settings:
            return None

        return settings

    def _decoded[Result: State](
        self,
        kind: type[Result],
        result: Mapping[str, BasicValue],
        /,
        *,
        method: str,
    ) -> Result:
        try:
            return kind.from_mapping(result, ignore_extra=True)

        # not chained: the exception may quote the received data
        except TypeError, ValueError, ValidationError:
            raise MCPInvalidMessage(
                f"MCP server answered {method} with an invalid result",
                server=self._client.identifier,
            ) from None

    def _log_invalid(
        self,
        value: BasicValue,
        exc: ValueError,
        /,
    ) -> None:
        uri: BasicValue = value.get("uri") if isinstance(value, Mapping) else None
        ctx.log_warning(
            "MCP skills client %s skipped the invalid skill entry %s: %s",
            self._client.identifier,
            loggable(uri) if isinstance(uri, str) else "without a URI",
            exc,  # the rule violated, never a value
        )


@final
class _CatalogSkill(State):
    """A listed skill of a server, with the name the catalog shows for it (FR-30)."""

    server: str
    remote: _RemoteSkill
    name: str

    @property
    def line(self) -> str:
        description: str = " ".join(self.remote.skill.description.split())
        return f"- {self.name}: {description} (server {self.server}, URI {self.remote.entry.uri})"


@final
class _Activation:
    """A skill activated by ``read_skill`` and the bytes read through it, counted for a dynamic
    skill (FR-62, FR-67); owned by one provider."""

    __slots__ = ("reads", "remote")

    def __init__(
        self,
        remote: _RemoteSkill,
        reads: SkillReads,
        /,
    ) -> None:
        self.remote: _RemoteSkill = remote
        self.reads: SkillReads = reads


@final
class _SkillsTools:
    """The tools of one provider returned by ``MCPSkillsClient.tools``, and its registry."""

    __slots__ = ("_activations", "_clients", "_limit")

    def __init__(
        self,
        clients: Mapping[str, MCPSkillsClient],
        limit: int,
        /,
    ) -> None:
        self._clients: Mapping[str, MCPSkillsClient] = clients
        self._limit: int = limit
        # by server and SKILL.md URI, replaced in one step by each successful read_skill (FR-62)
        self._activations: dict[tuple[str, str], _Activation] = {}

    async def load(
        self,
        **extra: Any,
    ) -> Sequence[Tool]:
        catalog: Sequence[_CatalogSkill] = await self._catalog()
        lines: list[str] = [skill.line for skill in catalog[: self._limit]]
        more: int = len(catalog) - self._limit
        if more > 0:
            lines.append(
                f"More skills exist ({more} not listed above), find them with search_skills."
            )

        description: str = "\n".join(
            (
                "Read the instructions of a skill by the server and the URI shown below."
                " Read a skill before reading its files with read_skill_resource.",
                "Skills:",
                *lines,
            )
        )
        tools: list[Tool] = [self._read_skill_tool(description), self._read_skill_resource_tool()]
        if more > 0:
            tools.append(self._search_skills_tool())

        return tools

    def _read_skill_tool(
        self,
        description: str,
        /,
    ) -> Tool:
        @tool(
            name="read_skill",
            description=description,
            parameters={
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "Server of the skill"},
                    "uri": {"type": "string", "description": "URI of the skill's SKILL.md"},
                },
                "required": ("server", "uri"),
                "additionalProperties": False,
            },
        )
        async def read_skill(
            server: str,
            uri: str,
        ) -> str:
            return await self._read_skill(server, uri)

        return read_skill

    def _read_skill_resource_tool(self) -> Tool:
        @tool(
            name="read_skill_resource",
            description="Read a file or list a directory of a skill read with read_skill, by the"
            " server of the skill and the URI of the file, as the skill refers to it.",
            parameters={
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "Server of the skill"},
                    "uri": {"type": "string", "description": "URI of the file or directory"},
                },
                "required": ("server", "uri"),
                "additionalProperties": False,
            },
        )
        async def read_skill_resource(
            server: str,
            uri: str,
        ) -> str | ResourceContent:
            return await self._read_skill_resource(server, uri)

        return read_skill_resource

    def _search_skills_tool(self) -> Tool:
        @tool(
            name="search_skills",
            description=f"Search the skills of all servers by words of their name or"
            f" description, at most {_SEARCH_LIMIT} are returned.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Words to search for"},
                },
                "required": ("query",),
                "additionalProperties": False,
            },
        )
        async def search_skills(
            query: str,
        ) -> str:
            return await self._search(query)

        return search_skills

    async def _catalog(self) -> Sequence[_CatalogSkill]:
        listed: list[tuple[str, _RemoteSkill]] = []
        for server, client in self._clients.items():
            try:
                listed.extend((server, remote) for remote in await client.__mcp_listed__())

            # one unavailable server does not take down the others (FR-65)
            except MCPException as exc:
                ctx.log_warning(
                    "MCP skills tools skipped client %s: %s",
                    server,
                    type(exc).__name__,
                )

        servers: dict[str, set[str]] = {}
        for server, remote in listed:
            servers.setdefault(remote.skill.name, set()).add(server)

        return tuple(
            _CatalogSkill(
                server=server,
                remote=remote,
                # prefixed exactly when a skill of another client has the name (FR-30)
                name=remote.skill.name
                if servers[remote.skill.name] == {server}
                else f"{server}_{remote.skill.name}",
            )
            for server, remote in listed
        )

    def _client(
        self,
        server: str,
        /,
    ) -> MCPSkillsClient:
        client: MCPSkillsClient | None = self._clients.get(server)
        if client is None:
            raise ToolError(
                f"Unknown skill server `{server}`, the servers are: {', '.join(self._clients)}"
            )

        return client

    async def _read_skill(
        self,
        server: str,
        uri: str,
        /,
    ) -> str:
        client: MCPSkillsClient = self._client(server)
        remote: _RemoteSkill
        content: ResourceContent
        parsed: ParsedSkillFile
        try:
            remote = await client.__mcp_skill__(uri)
            # the verified SKILL.md and its parse, counted for a dynamic skill below
            content, parsed = await client.__mcp_skill_file__(remote)

        except (SkillException, MCPException) as exc:
            raise ToolError(
                f"Reading skill `{uri}` of server `{server}` failed: {_failure(exc)}"
            ) from exc

        reads: SkillReads = SkillReads()
        reads.counted(remote.skill, content)
        # one step, no await since the skill was read
        self._activations[server, uri] = _Activation(remote, reads)
        return (
            f"Skill {remote.skill.name} from server {server}, base URI {remote.directory};"
            f" resolve relative references against the base URI.\n\n{parsed.instructions}"
        )

    async def _read_skill_resource(
        self,
        server: str,
        uri: str,
        /,
    ) -> str | ResourceContent:
        client: MCPSkillsClient = self._client(server)
        # the activation found now is the one the whole call uses (FR-62)
        activation: _Activation = self._activation(server, uri)
        read: _SkillRead
        try:
            read = await client.__mcp_resource_at__(activation.remote, uri)

        except (SkillException, MCPException) as exc:
            raise ToolError(
                f"Reading `{uri}` of server `{server}` failed: {_failure(exc)}"
            ) from exc

        match read:
            case _Directory(children=children):  # counts no bytes (FR-69)
                return "\n".join(
                    (
                        f"Directory {uri}:",
                        *(
                            f"- {child.uri}"
                            if child.mime_type is Missing
                            else f"- {child.uri} ({child.mime_type})"
                            for child in children
                        ),
                    )
                )

            case _DirectoryUnavailable():
                return f"Listing the directory {uri} is not available on server `{server}`"

            case ResourceContent() as content:
                return activation.reads.result(
                    activation.remote.skill,
                    content,
                    failure=f"Reading `{uri}` of server `{server}` failed",
                )

    def _activation(
        self,
        server: str,
        uri: str,
        /,
    ) -> _Activation:
        covering: list[_Activation] = [
            activation
            for (activated, _), activation in self._activations.items()
            if activated == server and activation.remote.covers(uri)
        ]
        if not covering:
            raise ToolError(
                f"`{uri}` of server `{server}` is no file of a skill read in this session,"
                " call read_skill for the skill first"
            )

        # the innermost skill when roots are nested
        return max(covering, key=lambda activation: len(activation.remote.directory))

    async def _search(
        self,
        query: str,
        /,
    ) -> str:
        tokens: Sequence[str] = query.casefold().split()
        if not tokens:
            raise ToolError("Searching skills needs a query with at least one word")

        matches: list[tuple[int, _CatalogSkill]] = []
        for skill in await self._catalog():
            name: str = skill.remote.skill.name.casefold()
            description: str = skill.remote.skill.description.casefold()
            if all(token in name or token in description for token in tokens):
                matches.append((sum(token in name for token in tokens), skill))

        if not matches:
            return "No skill matches."

        matches.sort(
            key=lambda match: (-match[0], match[1].name, match[1].server, match[1].remote.entry.uri)
        )
        return "\n".join(skill.line for _, skill in matches[:_SEARCH_LIMIT])


def _failure(
    exc: SkillException | MCPException,
    /,
) -> str:
    # the class of the failure, never a received value or a file content (FR-36)
    match exc:
        case SkillUnavailable():
            return f"the skill is unavailable ({exc.reason})"

        case SkillResourceMissing():
            return "the resource is missing"

        case SkillVerificationFailed():
            return f"{exc.reason} verification failed"

        case SkillLoadingFailed():
            return "loading failed"

        case _:
            return type(exc).__name__


def _same(
    left: BasicValue,
    right: BasicValue,
    /,
) -> bool:
    # equality of JSON values (Frontmatter values): one JSON type and equal content, numbers
    # by value, booleans only to booleans
    match left:
        case bool():
            return isinstance(right, bool) and left == right

        case int() | float():
            return isinstance(right, int | float) and not isinstance(right, bool) and left == right

        case str():
            return isinstance(right, str) and left == right

        case None:
            return right is None

        case Mapping():
            return (
                isinstance(right, Mapping)
                and left.keys() == right.keys()
                and all(_same(value, right[key]) for key, value in left.items())
            )

        case Sequence():
            return (
                isinstance(right, Sequence)
                and not isinstance(right, str)
                and len(left) == len(right)
                and all(_same(item, other) for item, other in zip(left, right, strict=True))
            )


def _holds(
    files: Sequence[str],
    uri: str,
    /,
) -> bool:
    # whether the sorted file URIs hold `uri`
    index: int = bisect_left(files, uri)
    return index < len(files) and files[index] == uri


def _above(
    files: Sequence[str],
    directory: str,
    /,
) -> bool:
    # whether a URI of the sorted file URIs is below `directory`, of a skill covering it: the
    # URIs starting with its path are next to each other in code point order, so the first of
    # them tells without building the URI of every directory above every file
    index: int = bisect_left(files, f"{directory}/")
    return index < len(files) and files[index].startswith(f"{directory}/")


def _skill_resources(
    files: Mapping[str, MCPSkillFile],
    /,
) -> Mapping[str, SkillResource]:
    resources: dict[str, SkillResource] = {}
    for path in files:
        try:
            resources[path] = SkillResource(path=path)

        # a URI under the root which is no normalized relative path, such as one with `..`
        except (ValueError, ValidationError) as exc:
            raise ValueError("Skill entry lists a file at no relative path") from exc

    return resources
