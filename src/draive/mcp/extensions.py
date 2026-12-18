import re
from asyncio import Timeout, timeout
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Mapping,
)
from contextlib import asynccontextmanager
from time import monotonic, monotonic_ns
from typing import ClassVar, Final, Literal, Protocol, ReadOnly, Self, TypedDict, final
from uuid import UUID

from haiway import BasicValue, Missing, State, ValidationError, ctx

from draive.mcp.skills.types import MCPServedSkills
from draive.mcp.types import (
    INVALID_PARAMS,
    MCPClientCapabilities,
    MCPImplementation,
    MCPInvalidMessage,
    MCPProtocolError,
    MCPTimeout,
)
from draive.tools import Tool, ToolError

__all__ = (
    "MCPClientExtension",
    "MCPClientSession",
    "MCPDispatchWrapping",
    "MCPExtensionClient",
    "MCPRequest",
    "MCPResultCompletion",
    "MCPSentRequest",
    "MCPServerExtension",
    "MCPServerMethod",
    "MCPServing",
)

# dot-separated labels (a letter first, a letter or digit last, letters, digits and `-`
# inside), a `/`, and a name of alphanumerics, `-`, `_` and `.` with an alphanumeric at both
# ends (FR-65)
_EXTENSION_IDENTIFIER: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*"
    r"/[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
)


def _checked_identifier(identifier: str) -> str:
    if _EXTENSION_IDENTIFIER.fullmatch(identifier) is None:
        raise ValueError(f"Invalid MCP extension identifier: {identifier!r}")

    return identifier


@final
class MCPRequest(State):
    """The request a server handles, bound as context state for its handler (FR-67).

    It round-trips through ``to_json`` and ``from_json`` (FR-159).

    Attributes
    ----------
    method
        Method of the request.
    params
        Parameters of the request, without ``_meta``.
    meta
        The ``_meta`` of the request, request metadata included.
    protocol_version
        Protocol version of the request metadata.
    client_capabilities
        Client capabilities of the request metadata.
    client_info
        Client implementation of the request metadata, ``Missing`` when the client sent none.
    """

    method: str
    params: Mapping[str, BasicValue]
    meta: Mapping[str, BasicValue]
    protocol_version: str
    client_capabilities: MCPClientCapabilities
    client_info: MCPImplementation | Missing = Missing


type MCPServerMethod = Callable[[MCPRequest], Awaitable[Mapping[str, BasicValue]]]
type MCPDispatchWrapping = Callable[
    [MCPRequest, Callable[[], Awaitable[Mapping[str, BasicValue]]]],
    Awaitable[Mapping[str, BasicValue]],
]


@final
class MCPServerExtension(State):
    """A server extension: its methods, wrappers of core methods and subscription members.

    Attributes
    ----------
    identifier
        Extension identifier (FR-65).
    settings
        Settings advertised under ``capabilities.extensions`` (FR-66).
    unsupported
        Behavior for a request not declaring the extension (FR-87).
    methods
        Methods the extension serves, by method name (FR-69).
    wrapping
        Wrappers of core methods, by core method name (FR-70).
    subscription_members
        Members of ``params.notifications`` the extension owns (FR-167).

    Raises
    ------
    ValueError
        When constructed with an invalid ``identifier`` (FR-65).
    """

    identifier: str
    settings: Mapping[str, BasicValue]
    unsupported: Literal["core", "reject"]
    methods: Mapping[str, MCPServerMethod]
    wrapping: Mapping[str, MCPDispatchWrapping]
    subscription_members: Collection[str]

    def __init__(
        self,
        *,
        identifier: str,
        settings: Mapping[str, BasicValue],
        unsupported: Literal["core", "reject"],
        methods: Mapping[str, MCPServerMethod],
        wrapping: Mapping[str, MCPDispatchWrapping],
        subscription_members: Collection[str],
    ) -> None:
        super().__init__(
            identifier=_checked_identifier(identifier),
            settings=settings,
            unsupported=unsupported,
            methods=methods,
            wrapping=wrapping,
            subscription_members=subscription_members,
        )


@final
class MCPServing(State):
    """The serving state an entered ``MCPServer`` binds in its host context (FR-131).

    Private to ``draive.mcp``. Its endpoint serves only while its host context holds the
    serving state of its own server (FR-114). Extension code reads it with
    ``ctx.state(MCPServing)``.

    Attributes
    ----------
    server
        Name of the server, the ``server`` of the exceptions it raises.
    identity
        Identity token of the server the state belongs to, generated once per server.
    principal
        The class of every principal of the server (``MCPServerAuthorization.principal``),
        ``None`` for a server without authorization.
    skills
        The skill entries prepared when the server was entered (FR-131, TDS-002 FR-17),
        empty for a server without skills.
    tool
        The tool of the server with a given name, ``None`` when it has none (FR-163).
    tools_call
        Runs the core ``tools/call`` handler for a given request in the current scope and
        returns its result object, raising its ``MCPProtocolError`` (FR-164); it catches
        only ``Exception``, so a cancellation propagates.
    """

    server: str
    identity: UUID
    principal: type[State] | None
    skills: MCPServedSkills
    tool: Callable[[str], Tool | None]
    tools_call: Callable[[MCPRequest], Awaitable[Mapping[str, BasicValue]]]

    def bound_principal(self) -> State | None:
        """Read the principal bound for the current request, whatever its class (FR-162).

        The endpoint binds the principal ``authorizing`` returned in the request scope
        (FR-111, FR-137); it is found by ``principal``, the class every principal of the
        server has.

        Returns
        -------
        State | None
            The principal, ``None`` when the server has no authorization or no principal
            is bound in the current context.
        """
        if self.principal is None or not ctx.contains_state(self.principal):
            return None

        return ctx.state(self.principal)


@final
class MCPSentRequest(State):
    """A request as the client sent it, without ``_meta``."""

    method: str
    params: Mapping[str, BasicValue]


class MCPClientSession(Protocol):
    """The entered client as client extension code sees it, valid until the client exits."""

    @property
    def identifier(self) -> str:
        """Equal to ``MCPClient.identifier`` (FR-165)."""
        ...

    @property
    def request_timeout(self) -> float:
        """The client's ``request_timeout``, also the deadline of a whole listing (FR-19)."""
        ...

    async def request(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None = None,
    ) -> Mapping[str, BasicValue]:
        """Send a request and return its final result object, as ``MCPClient.request``."""
        ...

    async def raw_request(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None = None,
        headers: Mapping[str, str] = ...,
    ) -> Mapping[str, BasicValue]:
        """Send a request and return its result object as received, calling no completion
        (FR-171); ``headers`` go with the request and its retries, none by default."""
        ...

    async def tool_headers(
        self,
        tool: str,
        arguments: Mapping[str, BasicValue],
        /,
    ) -> Mapping[str, str]:
        """The headers a remote tool call of ``tool`` sends for ``arguments`` (FR-38), read
        from the tool listing as ``MCPClient.tools_fetch`` lists it, none for a tool not
        listed."""
        ...


type MCPResultCompletion = Callable[
    [MCPClientSession, MCPSentRequest, Mapping[str, BasicValue]],
    Awaitable[Mapping[str, BasicValue]],
]


@final
class MCPClientExtension(State):
    """A client extension: its declaration and the result types it completes.

    Attributes
    ----------
    identifier
        Extension identifier (FR-65).
    settings
        Settings declared in ``clientCapabilities.extensions`` (FR-68).
    unsupported
        Behavior when the server does not declare the extension (FR-150).
    result_types
        Completions of the result types the extension adds, by ``resultType`` (FR-86).

    Raises
    ------
    ValueError
        When constructed with an invalid ``identifier`` (FR-65).
    """

    identifier: str
    settings: Mapping[str, BasicValue]
    unsupported: Literal["core", "reject"]
    result_types: Mapping[str, MCPResultCompletion]

    def __init__(
        self,
        *,
        identifier: str,
        settings: Mapping[str, BasicValue],
        unsupported: Literal["core", "reject"],
        result_types: Mapping[str, MCPResultCompletion],
    ) -> None:
        super().__init__(
            identifier=_checked_identifier(identifier),
            settings=settings,
            unsupported=unsupported,
            result_types=result_types,
        )


class MCPExtensionClient(Protocol):
    """A client wrapper class carrying its client extension, such as ``MCPTasksClient``.

    ``MCPClient.streamable_http(extensions=...)`` takes such classes and declares the
    extension each carries (FR-173); the wrapper checks with ``MCPClient.__mcp_carries__``
    that a client was built with it. The class attribute is spelled as a dunder name to keep
    it out of the public names of the wrapper while ``draive.mcp`` reads it across modules.
    """

    __MCP_CLIENT_EXTENSION__: ClassVar[MCPClientExtension]


# --- private to draive.mcp ---


class _ResultCache(TypedDict):
    ttl_ms: ReadOnly[int]
    cache_scope: ReadOnly[Literal["private"]]


# cache fields of every cacheable result a server sends, splatted into each (FR-16, D-15)
RESULT_CACHE: Final[_ResultCache] = {"ttl_ms": 0, "cache_scope": "private"}
# characters of a received text a log line holds at most
_LOGGED_TEXT_LIMIT: Final[int] = 128


def check_no_cursor(
    request: MCPRequest,
    /,
) -> None:
    """Refuse a cursor: every list a server sends is one page, so it issued none (FR-18)."""
    if request.params.get("cursor") is not None:
        raise MCPProtocolError(INVALID_PARAMS, "Invalid cursor")


# request metrics of the client peer and the server dispatch

type RequestOutcome = Literal["complete", "error", "timeout", "cancelled", "failure"]


def record_request(
    method: str,
    outcome: RequestOutcome,
    started: float,
    /,
    *,
    server: str,
) -> None:
    """Record the metrics of a completed request (FR-73), ``started`` being its ``monotonic``."""
    attributes: Mapping[str, str] = {
        "mcp.method": method,
        "mcp.server": server,
        "mcp.outcome": outcome,
    }
    ctx.record_info(
        metric="mcp.requests",
        value=1,
        unit="count",
        kind="counter",
        attributes=attributes,
    )
    ctx.record_info(
        metric="mcp.request.duration",
        value=(monotonic() - started) * 1000,
        unit="ms",
        kind="histogram",
        attributes=attributes,
    )


def expiry(
    ttl_ms: int | Missing,
    /,
) -> int:
    # in integer nanoseconds, exact for any ttlMs; an absent one is 0, a result never reused
    return monotonic_ns() + (0 if ttl_ms is Missing else ttl_ms) * 1_000_000


@asynccontextmanager
async def overall_deadline(
    method: str,
    /,
    *,
    limit: float,
    server: str,
) -> AsyncGenerator[None]:
    """Bound a sequence of requests by one deadline of ``limit`` seconds, raising
    ``MCPTimeout`` with ``method`` when it passes: every page of one listing (FR-19, D-103),
    every read and sleep of a task wait (TDS-003 FR-37)."""
    # one deadline over the whole sequence, as a server can issue a fresh cursor or keep a task
    # working forever; each request keeps its own timeout, which never ends later than this one
    deadline: Timeout = timeout(limit)
    try:
        async with deadline:
            yield

    except TimeoutError as exc:
        if not deadline.expired():
            raise  # not the deadline's: from the authentication hook

        raise MCPTimeout(method=method, timeout=limit, server=server) from exc


def loggable(
    text: str,
    /,
) -> str:
    # text a server or a caller controls, cut so it can not flood a log, its line ends and
    # other unprintable characters escaped as in a literal so it can not forge log lines
    escaped: str = repr(text[:_LOGGED_TEXT_LIMIT])[1:-1]
    return escaped if len(text) <= _LOGGED_TEXT_LIMIT else f"{escaped}..."


def routed[Client](
    clients: Mapping[str, Client],
    server: str,
    /,
) -> Client:
    # the server a model names, refused visibly to the model when unknown, its name escaped
    # as the text of a tool error is logged (TDS-002 FR-36, TDS-003 FR-47)
    client: Client | None = clients.get(server)
    if client is None:
        raise ToolError(f"Unknown MCP server: {loggable(server)}")

    return client


class _Decodable(Protocol):
    @classmethod
    def from_mapping(cls, value: Mapping[str, BasicValue], /, *, ignore_extra: bool) -> Self: ...


class _Page(_Decodable, Protocol):
    @property
    def next_cursor(self) -> str | Missing: ...

    @property
    def ttl_ms(self) -> int | Missing: ...


def decoded[Result: _Decodable](
    kind: type[Result],
    result: Mapping[str, BasicValue],
    /,
    *,
    method: str,
    server: str,
) -> Result:
    try:
        return kind.from_mapping(result, ignore_extra=True)

    # not chained: the exception may quote the received data, a task ID included (TDS-003 FR-41)
    except TypeError, ValueError, ValidationError:
        raise MCPInvalidMessage(
            f"MCP server answered {method} with an invalid result",
            server=server,
        ) from None


async def paged[Page: _Page](
    session: MCPClientSession,
    method: str,
    params: Mapping[str, BasicValue],
    kind: type[Page],
    each: Callable[[Page], None],
    /,
) -> int:
    # every page of a listing within one deadline (FR-19, D-103), handed to ``each``; the
    # listing is as fresh as its stalest page (FR-17), each counted from its receipt
    # (TDS-002 FR-24)
    expiries: list[int] = []
    cursor: str | None = None
    requested: set[str | None] = {cursor}
    async with overall_deadline(method, limit=session.request_timeout, server=session.identifier):
        while True:
            page: Page = decoded(
                kind,
                await session.request(
                    method, params if cursor is None else {**params, "cursor": cursor}
                ),
                method=method,
                server=session.identifier,
            )
            expiries.append(expiry(page.ttl_ms))
            each(page)
            # a cursor requested before means the server cycles (FR-19, TDS-002 FR-23, FR-64)
            if page.next_cursor is Missing or page.next_cursor in requested:
                return min(expiries)

            cursor = page.next_cursor
            requested.add(cursor)


def identified[Item](
    items: Iterable[Item],
    /,
    *,
    identifier: Callable[[Item], str],
) -> Mapping[str, Item]:
    by_identifier: dict[str, Item] = {}
    for item in items:
        key: str = identifier(item)
        if key in by_identifier:
            raise ValueError(f"Duplicate MCP client identifier: {key}")

        by_identifier[key] = item

    return by_identifier
