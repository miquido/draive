import json
from asyncio import CancelledError, Task, TaskGroup, current_task, gather
from base64 import b64decode, urlsafe_b64decode, urlsafe_b64encode
from collections import Counter
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Collection,
    Coroutine,
    Generator,
    Iterable,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager
from importlib.metadata import version
from time import monotonic_ns
from types import TracebackType
from typing import Any, Final, Self, final
from urllib.parse import ParseResult, urlparse, urlsplit
from uuid import uuid4

from haiway import (
    BasicValue,
    HTTPRequesting,
    Meta,
    MetaTags,
    Missing,
    Paginated,
    Pagination,
    PaginationToken,
    State,
    ValidationError,
    ctx,
)
from haiway.httpx import HTTPXClient

from draive.mcp._schema import SchemaRejected, ToolSchemas
from draive.mcp.extensions import (
    MCPClientExtension,
    MCPClientSession,
    MCPExtensionClient,
    MCPResultCompletion,
    MCPSentRequest,
    decoded,
    expiry,
    identified,
    loggable,
    overall_deadline,
)
from draive.mcp.http import MCPHTTPTransport, transport_owned
from draive.mcp.peer import NO_HEADERS, MCPPeer
from draive.mcp.types import (
    INVALID_PARAMS,
    MCP_DEFAULT_MESSAGE_LIMIT,
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_CLIENT_INFO,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SUBSCRIPTION_ID,
    MCP_MRTR_RETRY_LIMIT,
    MCP_PROTOCOL_VERSION,
    MCP_RESOURCE_PAGE_CACHE_LIMIT,
    MESSAGE_LIMIT_MINIMUM,
    RESOURCE_NOT_FOUND,
    UNSUPPORTED_PROTOCOL_VERSION,
    MCPAudioContent,
    MCPBlobResourceContents,
    MCPCallToolResult,
    MCPClientAuthentication,
    MCPConnectionError,
    MCPContentBlock,
    MCPEmbeddedResource,
    MCPException,
    MCPImageContent,
    MCPIncompatiblePeer,
    MCPInputRequiredResult,
    MCPInvalidMessage,
    MCPListResourcesResult,
    MCPListToolsResult,
    MCPNotificationMessage,
    MCPProtocolError,
    MCPReadResourceResult,
    MCPResource,
    MCPResourceContents,
    MCPResourceLink,
    MCPResultMessage,
    MCPServerDescription,
    MCPServerNotification,
    MCPSubscriptionFilter,
    MCPTextContent,
    MCPTextResourceContents,
    MCPTool,
)
from draive.multimodal import ArtifactContent, MultimodalContent, MultimodalContentPart, TextContent
from draive.resources import ResourceContent, ResourceReference, ResourcesRepository
from draive.tools import CoroutineTool, Tool, ToolError, ToolsProvider

__all__ = (
    "MCPClient",
    "MCPClients",
)

_DRAIVE_VERSION: Final[str] = version("draive")
# the methods whose params take an echoed requestState (FR-28)
_INPUT_RESPONDING_METHODS: Final[frozenset[str]] = frozenset({"tools/call", "resources/read"})
_ACKNOWLEDGED: Final[str] = "notifications/subscriptions/acknowledged"
# the answers to resources/read meaning a missing resource, -32002 being retired (FR-143)
_MISSING_RESOURCE: Final[frozenset[int]] = frozenset({RESOURCE_NOT_FOUND, INVALID_PARAMS})
_DEFAULT_PAGINATION_LIMIT: Final[int] = 32
# prefix of the pagination tokens the clients issue themselves, kept from client.py
_PAGINATION_TOKEN_PREFIX: Final[str] = "mcp:"  # nosec: B105
_AGGREGATE: Final[str] = "mcp_aggregate"
_DEFAULT_MIME_TYPE: Final[str] = "application/octet-stream"


# --- client state (Data model, Client state) ---


@final
class _ToolListing:
    """A complete tool listing, converted, reusable until ``expires`` (FR-17)."""

    __slots__ = ("expires", "schemas", "tools")

    def __init__(
        self,
        *,
        tools: Sequence[CoroutineTool[..., MultimodalContent]],
        schemas: Mapping[str, ToolSchemas],
        expires: int,
    ) -> None:
        self.tools: Sequence[CoroutineTool[..., MultimodalContent]] = tools
        # the schemas each tool of ``tools`` calls with, by tool name
        self.schemas: Mapping[str, ToolSchemas] = schemas
        # the monotonic_ns instant the stalest page of the listing expires at
        self.expires: int = expires


@final
class _ResourcesPage(State):
    """A ``resources/list`` result, reusable until ``expires``, a monotonic_ns (FR-17)."""

    result: MCPListResourcesResult
    expires: int


@final
class _New(State):
    """Constructed and never entered."""


@final
class _Opening(State):
    """Entering: the transport opens and the server is discovered."""


@final
class _Open(State):
    """Entered: requests are sent through the peer."""

    description: MCPServerDescription
    peer: MCPPeer
    # the configured extensions the server declares, the only ones declared from now on
    extensions: Mapping[str, MCPClientExtension]
    # the HTTP client created on entering, closed on exit; None when it was injected
    http_client: HTTPXClient | None
    # the last complete tool listing of the entering, Missing before the first (FR-17, FR-166)
    tools: _ToolListing | Missing
    # the reusable resources/list results by the cursor requested, None for the first page
    # (FR-17), in storing order; a result is kept only while it may be reused, and only the
    # latest MCP_RESOURCE_PAGE_CACHE_LIMIT ones
    resource_pages: Mapping[str | None, _ResourcesPage]


@final
class _Closing(State):
    """Exiting: requests in flight fail, the transport closes."""


@final
class _Exited(State):
    """Exited, or failed entering; never entered again (FR-172)."""


type _ClientState = _New | _Opening | _Open | _Closing | _Exited


@final
class MCPClient:
    """A client of an MCP server over the Streamable HTTP transport, entered once.

    Build it with ``streamable_http``. Entering opens the transport, discovers the server
    (FR-13) and returns the requested features the server declares (FR-58); exiting fails
    the requests in flight and releases the transport. A client is entered at most once
    (FR-172).

    Examples
    --------
    >>> client = MCPClient.streamable_http("docs", url="https://docs.example.com/mcp")
    >>> async with ctx.scope("app", disposables=(client,)):
    ...     tools = await ToolsProvider.load()
    """

    @classmethod
    def streamable_http(
        cls,
        identifier: str | None = None,
        *,
        url: str,
        headers: Mapping[str, str] = NO_HEADERS,
        authentication: MCPClientAuthentication | None = None,
        authentication_retry_limit: int = 1,
        request_timeout: float = 60.0,
        message_limit: int = MCP_DEFAULT_MESSAGE_LIMIT,
        features: Collection[type[ResourcesRepository] | type[ToolsProvider]] = (
            ResourcesRepository,
            ToolsProvider,
        ),
        keep_alive_interval: float = 15.0,
        extensions: Collection[type[MCPExtensionClient]] = (),
        tags: MetaTags = (),
        http_client: HTTPRequesting | None = None,
    ) -> Self:
        """Prepare a client of the MCP endpoint ``url`` (FR-37).

        Parameters
        ----------
        identifier
            Routing name of the client (FR-62), the ``mcp_server`` of its metadata and logs;
            a generated UUID when ``None``. It is not sent to the server.
        url
            The MCP endpoint, an absolute ``http`` or ``https`` URL (FR-130).
        headers
            Headers sent with every request; their values are never logged (FR-124).
        authentication
            Hook adding headers to every POST and deciding on rejections (FR-122, FR-123).
        authentication_retry_limit
            Resends of one request after rejections the hook asked to retry, at least 0.
        request_timeout
            Total timeout of a request in seconds, above 0 (FR-20).
        message_limit
            Largest response body or event accepted, in bytes, at least 1024 (FR-76).
        features
            The states returned on entering, of those the server declares (FR-58).
        keep_alive_interval
            Keep-alive interval of subscriptions in seconds, above 0; a subscription silent
            for three of them ends (FR-141).
        extensions
            Client wrapper classes, such as ``MCPTasksClient``, whose extensions the client
            declares (FR-173).
        tags
            Tags of the metadata of the returned features (FR-58).
        http_client
            HTTP client the requests go through, neither entered nor closed by the client;
            when ``None`` the client creates one on entering and closes it on exit (FR-139).

        Returns
        -------
        Self
            The client, not entered.

        Raises
        ------
        ValueError
            When ``url`` is not an absolute ``http`` or ``https`` URL with a host (FR-130), a
            setting is out of its range, or two ``extensions`` classes carry one extension
            (FR-173).
        ValidationError
            When ``headers`` names a header the transport sets itself (FR-189).
        """
        return cls(
            identifier,
            url=url,
            headers=headers,
            authentication=authentication,
            authentication_retry_limit=authentication_retry_limit,
            request_timeout=request_timeout,
            message_limit=message_limit,
            features=features,
            keep_alive_interval=keep_alive_interval,
            extensions=extensions,
            tags=tags,
            http_client=http_client,
        )

    __slots__ = (
        "_authentication",
        "_authentication_retry_limit",
        "_extensions",
        "_features",
        "_headers",
        "_http_client",
        "_identifier",
        "_keep_alive_interval",
        "_message_limit",
        "_request_timeout",
        "_state",
        "_tags",
        "_url",
    )

    def __init__(
        self,
        identifier: str | None,
        /,
        *,
        url: str,
        headers: Mapping[str, str],
        authentication: MCPClientAuthentication | None,
        authentication_retry_limit: int,
        request_timeout: float,
        message_limit: int,
        features: Collection[type[ResourcesRepository] | type[ToolsProvider]],
        keep_alive_interval: float,
        extensions: Collection[type[MCPExtensionClient]],
        tags: MetaTags,
        http_client: HTTPRequesting | None,
    ) -> None:
        """Prepare a client; ``streamable_http`` documents the parameters and errors."""
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            # the URL is not quoted: it may carry credentials
            raise ValueError("The MCP endpoint must be an absolute http or https URL")

        # written as negations to reject NaN as well
        if not request_timeout > 0:
            raise ValueError("The MCP request_timeout must be above 0")

        if not keep_alive_interval > 0:
            raise ValueError("The MCP keep_alive_interval must be above 0")

        if message_limit < MESSAGE_LIMIT_MINIMUM:
            raise ValueError(f"The MCP message_limit must be at least {MESSAGE_LIMIT_MINIMUM}")

        if authentication_retry_limit < 0:
            raise ValueError("The MCP authentication_retry_limit must be at least 0")

        for name in headers:
            if transport_owned(name):
                # the name only: the value may be a credential
                raise ValidationError(
                    path=(".headers", f"[{name}]"),
                    cause=ValueError(f"The MCP transport sets the header {name} itself"),
                )

        # one declaration per identifier: clientCapabilities.extensions is a map (FR-173)
        configured: dict[str, MCPClientExtension] = {}
        for wrapper in extensions:
            extension: MCPClientExtension = wrapper.__MCP_CLIENT_EXTENSION__
            if extension.identifier in configured:
                raise ValueError(f"Two MCP client extensions declare {extension.identifier}")

            configured[extension.identifier] = extension

        self._identifier: str = identifier if identifier is not None else str(uuid4())
        self._url: str = url
        self._headers: Mapping[str, str] = headers
        self._authentication: MCPClientAuthentication | None = authentication
        self._authentication_retry_limit: int = authentication_retry_limit
        self._request_timeout: float = request_timeout
        self._message_limit: int = message_limit
        self._features: Collection[type[ResourcesRepository] | type[ToolsProvider]] = tuple(
            features
        )
        self._keep_alive_interval: float = keep_alive_interval
        self._extensions: Mapping[str, MCPClientExtension] = configured
        self._tags: MetaTags = tuple(tags)
        self._http_client: HTTPRequesting | None = http_client
        self._state: _ClientState = _New()

    @property
    def identifier(self) -> str:
        """The routing name of the client (FR-62): the given identifier or a UUID."""
        return self._identifier

    @property
    def description(self) -> MCPServerDescription:
        """The ``server/discover`` result of the entering.

        Raises
        ------
        MCPException
            When the client is not entered.
        """
        match self._state:
            case _Open(description=description):
                return description

            case _New() | _Opening() | _Closing() | _Exited():
                raise MCPException("MCP client is not entered", server=self._identifier)

    async def __aenter__(self) -> Sequence[ResourcesRepository | ToolsProvider]:
        """Open the transport, discover the server and return the declared features.

        Returns
        -------
        Sequence[ResourcesRepository | ToolsProvider]
            The states of the requested ``features`` the server declares (FR-58).

        Raises
        ------
        MCPException
            When the client was entered before (FR-172); nothing is sent.
        MCPConnectionError
            When the transport fails.
        MCPTimeout
            When ``server/discover`` has no response within ``request_timeout``.
        MCPIncompatiblePeer
            For a legacy server, a server sharing no protocol version (FR-9, FR-89), or one
            not declaring an extension with ``unsupported="reject"`` (FR-150).
        MCPInvalidMessage
            When ``server/discover`` returns no valid ``DiscoverResult`` (FR-13).
        MCPProtocolError
            For any other JSON-RPC error of ``server/discover``.
        MCPHTTPError
            For an HTTP status the client does not process (FR-89, FR-140).
        MCPAuthenticationError
            When the authentication hook does not get the request accepted (FR-123).
        ValueError
            When the authentication hook returns a header the client owns (FR-122).
        """
        match self._state:
            case _New():
                self._state = _Opening()

            case _Opening() | _Open() | _Closing() | _Exited():
                raise MCPException(
                    "MCP client was entered before, it is entered only once",
                    server=self._identifier,
                )

        http_client: HTTPXClient | None = None
        try:
            requesting: HTTPRequesting
            if self._http_client is None:
                created = HTTPXClient()
                await created.__aenter__()
                http_client = created
                requesting = created.request

            else:
                requesting = self._http_client

            peer = MCPPeer(
                server=self._identifier,
                transport=MCPHTTPTransport(
                    server=self._identifier,
                    url=self._url,
                    headers=self._headers,
                    authentication=self._authentication,
                    authentication_retry_limit=self._authentication_retry_limit,
                    message_limit=self._message_limit,
                    requesting=requesting,
                ),
                request_timeout=self._request_timeout,
                keep_alive_interval=self._keep_alive_interval,
            )
            # the first request declares every configured extension: the server's support is
            # not known before its answer (FR-150)
            description: MCPServerDescription = _described(
                await _sent(
                    peer,
                    "server/discover",
                    {},
                    extensions=self._extensions,
                    timeout=None,
                    headers=NO_HEADERS,
                    server=self._identifier,
                ),
                server=self._identifier,
            )
            opened = _Open(
                description=description,
                peer=peer,
                extensions=self._negotiated(description),
                http_client=http_client,
                tools=Missing,
                resource_pages={},
            )

        except BaseException:
            self._state = _Exited()
            if http_client is not None:
                await _released(http_client, server=self._identifier)

            raise

        self._state = opened
        meta: Meta = self._meta()
        features: list[ResourcesRepository | ToolsProvider] = []
        if (
            ResourcesRepository in self._features
            and description.capabilities.resources is not Missing
        ):
            features.append(
                ResourcesRepository(
                    list_fetching=self.resources_list,
                    fetching=self.resource_fetch,
                    uploading=self.resource_upload,
                    deleting=self.resource_delete,
                    meta=meta,
                )
            )

        if ToolsProvider in self._features and description.capabilities.tools is not Missing:
            features.append(
                ToolsProvider(
                    loading=self.tools_fetch,
                    meta=meta,
                )
            )

        return features

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Fail the requests in flight and the open subscriptions, release the transport.

        Requests in flight raise ``MCPConnectionError``; the HTTP client created on entering
        is closed (FR-139). Teardown errors of the HTTP client are logged by type, never
        raised.

        Raises
        ------
        MCPException
            When the client is not entered.
        """
        match self._state:
            case _Open() as opened:
                self._state = _Closing()

            case _Closing() | _Exited():
                return  # exited before

            case _New() | _Opening():
                raise MCPException("MCP client is not entered", server=self._identifier)

        try:
            await opened.peer.close()

        finally:
            if opened.http_client is not None:
                await _released(opened.http_client, server=self._identifier)

            self._state = _Exited()

    async def request(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None = None,
    ) -> Mapping[str, BasicValue]:
        """Send a request with request metadata and return its final result object.

        The request metadata (FR-6) is sent in ``_meta``, merged over a ``_meta`` mapping of
        ``params``. A state-only input-required result of ``tools/call`` and
        ``resources/read`` is retried with its ``requestState`` (FR-28), and a result type of
        a declared extension is completed by that extension (FR-86).

        Parameters
        ----------
        method
            The method of the request.
        params
            The parameters of the request.
        timeout
            Total timeout of each request sent in seconds, ``None`` for ``request_timeout``.

        Returns
        -------
        Mapping[str, BasicValue]
            The result object of type ``"complete"``, as the server sent it.

        Raises
        ------
        MCPException
            When the client is not entered.
        MCPConnectionError
            When the transport fails, or the client exits with the request in flight.
        MCPTimeout
            When the request has no response within the timeout (FR-20).
        MCPInvalidMessage
            For an unrecognized ``resultType`` (FR-11), input requests (FR-29), or a request
            still input-required after ``MCP_MRTR_RETRY_LIMIT`` retries (FR-28).
        MCPIncompatiblePeer
            When the server answers ``-32022`` (FR-9).
        MCPProtocolError
            For any other JSON-RPC error.
        MCPHTTPError
            For an HTTP status the client does not process.
        MCPAuthenticationError
            When the authentication hook does not get the request accepted (FR-123).
        ValueError
            When the authentication hook returns a header the client owns (FR-122).
        """
        return await self._requested(self._opened(), method, params, timeout)

    async def _requested(
        self,
        opened: _Open,
        method: str,
        params: Mapping[str, BasicValue],
        timeout: float | None,
        /,
        *,
        headers: Mapping[str, str] = NO_HEADERS,
    ) -> Mapping[str, BasicValue]:
        # headers go with the request and its retries, not with the requests of completions
        sent, result = await self._answered(
            opened,
            method,
            params,
            timeout=timeout,
            headers=headers,
        )
        while True:
            result_type: str = _result_type(result, server=self._identifier)
            if result_type == "complete":
                return result

            completion: MCPResultCompletion | None = _completion(opened, result_type)
            if completion is None:
                # inactive extensions, input_required out of a completion included (FR-11)
                raise MCPInvalidMessage(
                    f"MCP server answered {method} with an unrecognized resultType",
                    server=self._identifier,
                )

            # bound to this entering: once it exits, the completion's requests fail as the
            # requests in flight do
            result = await completion(
                _Session(
                    self._identifier,
                    self._request_timeout,
                    lambda method, params, timeout: self._requested(
                        opened, method, params, timeout
                    ),
                    lambda method, params, timeout, headers: self._raw_requested(
                        opened, method, params, timeout, headers=headers
                    ),
                    self._tool_headers,
                ),
                sent,
                result,
            )

    @asynccontextmanager
    async def listen(
        self,
        notifications: MCPSubscriptionFilter,
        /,
    ) -> AsyncGenerator[AsyncIterator[MCPServerNotification]]:
        """Open a subscription for the duration of the context (FR-27).

        Entering sends ``subscriptions/listen`` and waits for its acknowledgement; the
        iterator yields the notifications tagged with the subscription and ends without
        raising when the server ends the subscription (FR-142). Leaving the context closes
        the subscription's stream (FR-21). Notifications of other subscriptions, untagged
        ones and malformed ones are skipped.

        Parameters
        ----------
        notifications
            The notifications to subscribe to.

        Returns
        -------
        AsyncGenerator[AsyncIterator[MCPServerNotification]]
            The notifications in receiving order, the acknowledgement excluded.

        Raises
        ------
        MCPException
            When the client is not entered.
        MCPInvalidMessage
            When the subscription ends before it is acknowledged.
        MCPConnectionError
            When the stream fails, or from the iterator when it is silent for three
            keep-alive intervals (FR-141) or the client exits.
        MCPIncompatiblePeer
            When the server answers ``-32022`` (FR-9).
        MCPProtocolError
            When the server answers with any other JSON-RPC error.
        """
        opened: _Open = self._opened()
        async with opened.peer.listen(
            {
                "notifications": notifications.to_basic_object(),
                "_meta": _request_meta(opened.extensions),
            }
        ) as messages:
            subscription: str | int = await _acknowledged(messages, server=self._identifier)
            yield _subscribed(messages, subscription, server=self._identifier)

    async def tools_fetch(
        self,
        **extra: Any,
    ) -> Sequence[Tool]:
        """List the tools of the server and convert them (FR-19, FR-59).

        The listing follows ``nextCursor`` until it is absent or repeats (FR-19), all of its
        pages within one ``request_timeout``, and is reused while its ``ttlMs`` has not passed
        (FR-17). A tool whose ``inputSchema`` can not be translated into tool parameters or
        exceeds the schema limits (FR-59, FR-75), or whose ``x-mcp-header`` annotations are
        invalid (FR-38), is left out with a warning naming it. Each tool sends its arguments as
        the model produced them, the server validating them, and raises ``ToolError`` for a
        result with ``isError`` (FR-60).

        Parameters
        ----------
        **extra
            Arguments of ``ToolsProvider.load``, unused.

        Returns
        -------
        Sequence[Tool]
            The tools of the server, named as the server names them.

        Raises
        ------
        MCPException
            When the client is not entered, or any failure of ``request``.
        MCPTimeout
            When the pages of the listing take longer than ``request_timeout`` together.
        MCPInvalidMessage
            When a ``tools/list`` result is invalid.
        """
        return await self.__mcp_tools__()

    async def __mcp_tools__(self) -> Sequence[CoroutineTool[..., MultimodalContent]]:
        """The tools of ``tools_fetch`` as built, which ``MCPClients`` renames (FR-63).

        Private to ``draive.mcp``.
        """
        return (await self._tool_listing()).tools

    async def _tool_listing(self) -> _ToolListing:
        match self._opened().tools:
            case _ToolListing() as listing if monotonic_ns() < listing.expires:
                return listing

            case _:
                pass  # none yet, or stale

        listing: _ToolListing = await self._tools_listed()
        match self._state:
            case _Open() as current:
                self._state = current.updating(tools=listing)

            case _New() | _Opening() | _Closing() | _Exited():
                pass  # exited while listing, nothing to keep

        return listing

    async def _tool_headers(
        self,
        tool: str,
        arguments: Mapping[str, BasicValue],
        /,
    ) -> Mapping[str, str]:
        match (await self._tool_listing()).schemas.get(tool):
            case None:
                return NO_HEADERS  # not listed, nothing known of its headers

            case schemas:
                return schemas.headers(arguments)

    async def _tools_listed(self) -> _ToolListing:
        listed: list[MCPTool] = []
        expiries: list[int] = []
        cursor: str | None = None
        requested: set[str | None] = {cursor}
        async with overall_deadline(
            "tools/list", limit=self._request_timeout, server=self._identifier
        ):
            while True:
                page: MCPListToolsResult = decoded(
                    MCPListToolsResult,
                    await self._requested(
                        self._opened(),
                        "tools/list",
                        {} if cursor is None else {"cursor": cursor},
                        None,
                    ),
                    method="tools/list",
                    server=self._identifier,
                )
                expiries.append(expiry(page.ttl_ms))
                listed.extend(page.tools)
                # a cursor requested before means the server cycles (FR-19)
                if page.next_cursor is Missing or page.next_cursor in requested:
                    break

                cursor = page.next_cursor
                requested.add(cursor)

        meta: Meta = self._meta()
        tools: list[CoroutineTool[..., MultimodalContent]] = []
        schemas_by_name: dict[str, ToolSchemas] = {}
        for tool in listed:
            schemas: ToolSchemas
            try:
                schemas = ToolSchemas.of(tool)

            # one tool the client can not use does not hide the others
            except SchemaRejected as exc:
                ctx.log_warning(
                    "MCP client %s skipped the tool %s: %s",
                    self._identifier,
                    loggable(tool.name),
                    loggable(str(exc)),
                )
                continue

            tools.append(self._remote_tool(tool, schemas, meta=meta))
            # a name listed twice is the server's error, the last one is looked up as a
            # toolbox of ``tools`` keeps the last one
            schemas_by_name[tool.name] = schemas

        # a listing is as fresh as its stalest page (FR-17)
        return _ToolListing(tools=tuple(tools), schemas=schemas_by_name, expires=min(expiries))

    def _remote_tool(
        self,
        tool: MCPTool,
        schemas: ToolSchemas,
        /,
        *,
        meta: Meta,
    ) -> CoroutineTool[..., MultimodalContent]:
        name: str = tool.name

        async def remote_call(**arguments: BasicValue) -> MultimodalContent:
            return await self._tool_called(name, arguments, schemas)

        # annotations are not trusted, they shape nothing (FR-59)
        return CoroutineTool(
            remote_call,
            name=name,
            description=None if tool.description is Missing else tool.description,
            parameters=schemas.parameters,
            handling="response",
            meta=meta,
        )

    async def _tool_called(
        self,
        name: str,
        arguments: Mapping[str, BasicValue],
        schemas: ToolSchemas,
        /,
    ) -> MultimodalContent:
        # sent as the model produced them, the server validates its own input (FR-59)
        result: Mapping[str, BasicValue] = await self._requested(
            self._opened(),
            "tools/call",
            {"name": name, "arguments": arguments},
            None,
            headers=schemas.headers(arguments),
        )
        return self._tool_output(name, result)

    def __mcp_tool_output__(
        self,
        tool: str,
        result: Mapping[str, BasicValue],
        /,
    ) -> MultimodalContent:
        """Convert a ``tools/call`` result of ``tool`` as a remote tool call does (FR-166).

        Private to ``draive.mcp``: the tasks extension converts task results with it. Nothing is
        sent and ``structuredContent`` is not checked against an ``outputSchema``.

        Raises
        ------
        MCPException
            When the client is not entered.
        ToolError
            For a result with ``isError`` (FR-60).
        MCPInvalidMessage
            For an invalid result.
        """
        self._opened()  # raises when the client is not entered
        return self._tool_output(tool, result)

    def _tool_output(
        self,
        tool: str,
        result: Mapping[str, BasicValue],
        /,
    ) -> MultimodalContent:
        called: MCPCallToolResult = decoded(
            MCPCallToolResult,
            result,
            method="tools/call",
            server=self._identifier,
        )
        if called.is_error:
            # the content of an error result is meant for the model (FR-60)
            raise ToolError(
                f"Remote tool {tool} failed: {_error_text(called.content)}",
                meta=self._meta(),
            )

        match called.structured_content:
            case {**artifact}:
                # the artifact alone, named by the tool as the server lists it (FR-145)
                return MultimodalContent.of(ArtifactContent.of(artifact, category=tool))

            case structured if structured is Missing:
                pass  # converted from the content blocks below

            case _:
                raise MCPInvalidMessage(
                    f"MCP tool {tool} returned structured content that is no object",
                    server=self._identifier,
                )

        try:
            return MultimodalContent.of(
                *(
                    _content_part(block, scoped=self._with_uri_identifier)
                    for block in called.content
                )
            )

        # not chained: the exception may quote the received data; a JSON blob nested too
        # deep for the parser raises RecursionError
        except ValueError, ValidationError, RecursionError:
            raise MCPInvalidMessage(
                f"MCP tool {tool} returned invalid content",
                server=self._identifier,
            ) from None

    async def resources_list(
        self,
        pagination: Pagination | None,
        **extra: Any,
    ) -> Paginated[ResourceReference]:
        """List the resources of the server as references scoped by the identifier (FR-62).

        A page of ``pagination.limit`` references may span pages of the server; the token
        returned continues where the page ended, also within a page of the server. The pages
        of one call take at most ``request_timeout`` together. A ``resources/list`` result is
        reused while its ``ttlMs`` has not passed (FR-17), the latest
        ``MCP_RESOURCE_PAGE_CACHE_LIMIT`` results at most.

        Parameters
        ----------
        pagination
            The page to list, the first 32 references when ``None``.
        **extra
            Arguments of the resource protocols, unused.

        Returns
        -------
        Paginated[ResourceReference]
            The references, with the token of the next page or ``None`` at the end.

        Raises
        ------
        MCPException
            When the client is not entered, or any failure of ``request``.
        MCPTimeout
            When the pages of the listing take longer than ``request_timeout`` together.
        MCPInvalidMessage
            When a ``resources/list`` result is invalid.
        """
        requested: Pagination = (
            pagination
            if pagination is not None
            else Pagination.of(token=None, limit=_DEFAULT_PAGINATION_LIMIT)
        )
        if requested.limit <= 0:
            return Paginated[ResourceReference]((), pagination=requested.with_token(None))

        position: _PagePosition = _page_position(requested.token)
        cursor: str | None = position.cursor
        offset: int = position.offset
        remaining: int = requested.limit
        references: list[ResourceReference] = []
        next_token: str | None = None
        visited: set[str | None] = {cursor}
        async with overall_deadline(
            "resources/list",
            limit=self._request_timeout,
            server=self._identifier,
        ):
            while remaining > 0:
                page: MCPListResourcesResult = await self._resources_page(cursor)
                next_cursor: str | None = None if page.next_cursor is Missing else page.next_cursor
                if offset >= len(page.resources):
                    # a position past the page, as when the server shortened it, walks on
                    offset -= len(page.resources)
                    if next_cursor is None or next_cursor in visited:
                        next_token = None
                        break

                    cursor = next_cursor
                    visited.add(cursor)
                    continue

                available: Sequence[MCPResource] = page.resources[offset:]
                consumed: int = min(len(available), remaining)
                references.extend(
                    self._resource_reference(resource) for resource in available[:consumed]
                )
                remaining -= consumed
                if consumed < len(available):
                    next_token = _page_token(_PagePosition(cursor=cursor, offset=offset + consumed))
                    break

                # a cursor seen before means the server cycles (FR-19)
                if next_cursor is None or next_cursor in visited:
                    next_token = None
                    break

                cursor = next_cursor
                visited.add(cursor)
                offset = 0
                next_token = cursor

        return Paginated[ResourceReference](
            tuple(references),
            pagination=requested.with_token(next_token),
        )

    async def _resources_page(
        self,
        cursor: str | None,
        /,
    ) -> MCPListResourcesResult:
        match self._opened().resource_pages.get(cursor):
            case _ResourcesPage(result=result, expires=expires) if monotonic_ns() < expires:
                return result

            case _:
                pass  # none, or stale

        page: MCPListResourcesResult = decoded(
            MCPListResourcesResult,
            await self._requested(
                self._opened(),
                "resources/list",
                {} if cursor is None else {"cursor": cursor},
                None,
            ),
            method="resources/list",
            server=self._identifier,
        )
        expires: int = expiry(page.ttl_ms)
        match self._state:
            case _Open() as current:
                now: int = monotonic_ns()
                # stale results are dropped, so only results in use are kept
                pages: list[tuple[str | None, _ResourcesPage]] = [
                    (key, kept)
                    for key, kept in current.resource_pages.items()
                    if now < kept.expires and key != cursor
                ]
                if now < expires:
                    pages.append((cursor, _ResourcesPage(result=page, expires=expires)))

                # the cursors are the server's: only the latest stored results are kept
                self._state = current.updating(
                    resource_pages=dict(pages[-MCP_RESOURCE_PAGE_CACHE_LIMIT:])
                )

            case _New() | _Opening() | _Closing() | _Exited():
                pass  # exited while listing, nothing to keep

        return page

    def _resource_reference(
        self,
        resource: MCPResource,
        /,
    ) -> ResourceReference:
        return ResourceReference(
            uri=self._with_uri_identifier(resource.uri),
            mime_type=_DEFAULT_MIME_TYPE if resource.mime_type is Missing else resource.mime_type,
            meta=self._meta().merged_with(
                {
                    "name": resource.name,
                    "description": None
                    if resource.description is Missing
                    else resource.description,
                }
            ),
        )

    async def resource_fetch(
        self,
        uri: str,
        **extra: Any,
    ) -> Collection[ResourceReference] | ResourceContent | None:
        """Read a resource of the server, ``None`` when it is missing (FR-62, FR-143).

        Parameters
        ----------
        uri
            The URI as listed, scoped by the identifier; it is restored for the server.
        **extra
            Arguments of the resource protocols, unused.

        Returns
        -------
        Collection[ResourceReference] | ResourceContent | None
            The content of a resource read as one content, references scoped by the
            identifier for several, ``None`` when the server answers ``-32002`` or
            ``-32602``.

        Raises
        ------
        MCPException
            When the client is not entered, or any failure of ``request``.
        MCPInvalidMessage
            When the result is invalid.
        """
        result: Mapping[str, BasicValue]
        try:
            result = await self._requested(
                self._opened(),
                "resources/read",
                {"uri": self._without_uri_identifier(uri)},
                None,
            )

        except MCPProtocolError as exc:
            if exc.code in _MISSING_RESOURCE:
                return None

            raise

        read: MCPReadResourceResult = decoded(
            MCPReadResourceResult,
            result,
            method="resources/read",
            server=self._identifier,
        )
        match read.contents:
            case [contents]:
                return self._resource_content(contents)

            case several:
                # the identifier resolves each reference back to this client
                return [
                    ResourceReference(
                        uri=self._with_uri_identifier(contents.uri),
                        mime_type=_DEFAULT_MIME_TYPE
                        if contents.mime_type is Missing
                        else contents.mime_type,
                        meta=self._meta(),
                    )
                    for contents in several
                ]

    def _resource_content(
        self,
        contents: MCPResourceContents,
        /,
    ) -> ResourceContent:
        try:
            match contents:
                case MCPTextResourceContents(text=text, mime_type=mime_type):
                    # the text is decoded, the content holds it encoded
                    return ResourceContent.of(
                        text.encode(),
                        mime_type="text/plain" if mime_type is Missing else mime_type,
                        meta=self._meta(),
                    )

                case MCPBlobResourceContents(blob=blob, mime_type=mime_type):
                    return ResourceContent.of(
                        blob,
                        mime_type=_DEFAULT_MIME_TYPE if mime_type is Missing else mime_type,
                        meta=self._meta(),
                    )

        # not chained: the exception may quote the received data
        except ValueError:
            raise MCPInvalidMessage(
                "MCP server answered resources/read with invalid contents",
                server=self._identifier,
            ) from None

    async def resource_upload(
        self,
        uri: str,
        content: ResourceContent,
        **extra: Any,
    ) -> Meta:
        """Not supported by MCP servers.

        Raises
        ------
        NotImplementedError
            Always; nothing is sent.
        """
        raise NotImplementedError("Resource uploading is not supported by MCP servers")

    async def resource_delete(
        self,
        uri: str,
        **extra: Any,
    ) -> None:
        """Not supported by MCP servers.

        Raises
        ------
        NotImplementedError
            Always; nothing is sent.
        """
        raise NotImplementedError("Resource deleting is not supported by MCP servers")

    def __mcp_carries__(
        self,
        wrapper: type[MCPExtensionClient],
        /,
    ) -> bool:
        """Check whether the client was built with the extension of ``wrapper`` (FR-173).

        Private to ``draive.mcp``: the wrapper classes check their client with it.
        """
        extension: MCPClientExtension = wrapper.__MCP_CLIENT_EXTENSION__
        return self._extensions.get(extension.identifier) is extension

    def __mcp_session__(self) -> MCPClientSession:
        """The client as client extension code sees it, with the raw-result request (FR-171).

        Private to ``draive.mcp``: the wrapper classes send their requests through it.
        """
        # resolves the entering on every request: a wrapper is built before its client enters
        return _Session(
            self._identifier,
            self._request_timeout,
            lambda method, params, timeout: self._requested(
                self._opened(), method, params, timeout
            ),
            lambda method, params, timeout, headers: self._raw_requested(
                self._opened(), method, params, timeout, headers=headers
            ),
            self._tool_headers,
        )

    async def _raw_requested(
        self,
        opened: _Open,
        method: str,
        params: Mapping[str, BasicValue],
        timeout: float | None,
        /,
        *,
        headers: Mapping[str, str],
    ) -> Mapping[str, BasicValue]:
        _, result = await self._answered(
            opened,
            method,
            params,
            timeout=timeout,
            headers=headers,
        )
        return result

    async def _answered(
        self,
        opened: _Open,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None,
        headers: Mapping[str, str],
    ) -> tuple[MCPSentRequest, Mapping[str, BasicValue]]:
        # sends the request until its result is not input-required (FR-28, FR-29); returns
        # the request as last sent, without _meta, and its result
        sent: Mapping[str, BasicValue] = params
        retries: int = 0
        while True:
            result: Mapping[str, BasicValue] = await _sent(
                opened.peer,
                method,
                sent,
                extensions=opened.extensions,
                timeout=timeout,
                headers=headers,
                server=self._identifier,
            )
            if _result_type(result, server=self._identifier) != "input_required":
                return (
                    MCPSentRequest(
                        method=method,
                        params={key: value for key, value in sent.items() if key != "_meta"},
                    ),
                    result,
                )

            request_state: str = _request_state(result, server=self._identifier)
            if method not in _INPUT_RESPONDING_METHODS:
                raise MCPInvalidMessage(
                    f"MCP server answered {method} as input-required",
                    server=self._identifier,
                )

            if retries == MCP_MRTR_RETRY_LIMIT:
                raise MCPInvalidMessage(
                    f"MCP server answered {method} as input-required"
                    f" after {MCP_MRTR_RETRY_LIMIT} retries",
                    server=self._identifier,
                )

            retries += 1
            sent = {**sent, "requestState": request_state}

    def _meta(self) -> Meta:
        return Meta.of({"mcp_server": self._identifier, "tags": tuple(self._tags)})

    def _with_uri_identifier(
        self,
        uri: str,
        /,
    ) -> str:
        # scopes a URI the server sent (FR-62)
        if not uri:
            return uri

        parsed: ParseResult
        try:
            parsed = urlparse(uri)

        # not chained: the exception quotes the URI
        except ValueError:
            raise MCPInvalidMessage(
                "MCP server sent a resource URI which does not parse",
                server=self._identifier,
            ) from None
        if parsed.netloc:
            return _assemble_uri(
                parsed,
                scheme=parsed.scheme,
                netloc=f"{_encode_identifier(self._identifier)}.{parsed.netloc}",
                path=parsed.path,
            )

        # the path starts with / once there is an authority
        path: str = parsed.path
        if not path.startswith("/"):
            path = "/" + path

        return _assemble_uri(
            parsed,
            # the mcp scheme stands in for none
            scheme=parsed.scheme or "mcp",
            # the identifier is the authority
            netloc=_encode_identifier(self._identifier),
            path=path,
        )

    def _without_uri_identifier(
        self,
        uri: str,
        /,
    ) -> str:
        if not uri:
            return uri

        parsed: ParseResult = urlparse(uri)
        if not parsed.netloc:
            return uri

        identifier: str = _encode_identifier(self._identifier)
        if parsed.netloc == identifier:
            # an empty authority is kept as `scheme:///path`, the local `mcp` scheme is dropped
            return _assemble_uri(
                parsed,
                scheme=parsed.scheme if parsed.scheme != "mcp" else "",
                netloc="",
                path=parsed.path,
            )

        if parsed.netloc.startswith(f"{identifier}."):
            return _assemble_uri(
                parsed,
                scheme=parsed.scheme,
                netloc=parsed.netloc[len(identifier) + 1 :],
                path=parsed.path,
            )

        return uri

    def _opened(self) -> _Open:
        match self._state:
            case _Open() as opened:
                return opened

            case _Closing():
                raise MCPConnectionError("MCP client is closing", server=self._identifier)

            case _New() | _Opening() | _Exited():
                raise MCPException("MCP client is not entered", server=self._identifier)

    def _negotiated(
        self,
        description: MCPServerDescription,
        /,
    ) -> Mapping[str, MCPClientExtension]:
        declared: Mapping[str, Mapping[str, BasicValue]] | Missing = (
            description.capabilities.extensions
        )
        active: dict[str, MCPClientExtension] = {}
        for identifier, extension in self._extensions.items():
            if declared is not Missing and identifier in declared:
                active[identifier] = extension
                continue

            match extension.unsupported:
                case "reject":
                    raise MCPIncompatiblePeer(
                        f"MCP server does not support the extension {identifier}",
                        supported=description.supported_versions,
                        server=self._identifier,
                    )

                case "core":
                    pass  # inactive: not declared, its result types unrecognized (FR-150)

        return active


type _Requesting = Callable[
    [str, Mapping[str, BasicValue], float | None],
    Awaitable[Mapping[str, BasicValue]],
]
type _RawRequesting = Callable[
    [str, Mapping[str, BasicValue], float | None, Mapping[str, str]],
    Awaitable[Mapping[str, BasicValue]],
]
type _ToolHeaders = Callable[[str, Mapping[str, BasicValue]], Awaitable[Mapping[str, str]]]


@final
class _Session:
    """The ``MCPClientSession`` given to completions and wrapper classes."""

    __slots__ = (
        "_identifier",
        "_raw_requesting",
        "_request_timeout",
        "_requesting",
        "_tool_headers",
    )

    def __init__(
        self,
        identifier: str,
        request_timeout: float,
        requesting: _Requesting,
        raw_requesting: _RawRequesting,
        tool_headers: _ToolHeaders,
        /,
    ) -> None:
        self._identifier: str = identifier
        self._request_timeout: float = request_timeout
        self._requesting: _Requesting = requesting
        self._raw_requesting: _RawRequesting = raw_requesting
        self._tool_headers: _ToolHeaders = tool_headers

    @property
    def identifier(self) -> str:
        return self._identifier

    @property
    def request_timeout(self) -> float:
        return self._request_timeout

    async def request(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None = None,
    ) -> Mapping[str, BasicValue]:
        return await self._requesting(method, params, timeout)

    async def raw_request(
        self,
        method: str,
        params: Mapping[str, BasicValue],
        /,
        *,
        timeout: float | None = None,
        headers: Mapping[str, str] = NO_HEADERS,
    ) -> Mapping[str, BasicValue]:
        return await self._raw_requesting(method, params, timeout, headers)

    async def tool_headers(
        self,
        tool: str,
        arguments: Mapping[str, BasicValue],
        /,
    ) -> Mapping[str, str]:
        return await self._tool_headers(tool, arguments)


async def _sent(
    peer: MCPPeer,
    method: str,
    params: Mapping[str, BasicValue],
    /,
    *,
    extensions: Mapping[str, MCPClientExtension],
    timeout: float | None,
    headers: Mapping[str, str],
    server: str,
) -> Mapping[str, BasicValue]:
    meta: BasicValue = params.get("_meta")
    with _compatible(server=server):
        return await peer.request(
            method,
            {
                **params,
                "_meta": {
                    **(meta if isinstance(meta, Mapping) else {}),
                    **_request_meta(extensions),
                },
            },
            timeout=timeout,
            headers=headers,
        )


def _request_meta(
    extensions: Mapping[str, MCPClientExtension],
    /,
) -> Mapping[str, BasicValue]:
    # only extensions are ever declared (FR-78), and only the active ones (FR-68, FR-150)
    return {
        MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
        MCP_META_CLIENT_CAPABILITIES: {
            "extensions": {
                identifier: extension.settings for identifier, extension in extensions.items()
            }
        }
        if extensions
        else {},
        MCP_META_CLIENT_INFO: {"name": "draive", "version": _DRAIVE_VERSION},
    }


@contextmanager
def _compatible(
    *,
    server: str,
) -> Generator[None]:
    try:
        yield

    except MCPProtocolError as exc:
        if exc.code != UNSUPPORTED_PROTOCOL_VERSION:
            raise

        # the server shares no version with the client, which speaks only one (FR-9)
        supported: Sequence[str] = ()
        match exc.data:
            case {"supported": [*versions]}:
                named: Sequence[str] = tuple(
                    version for version in versions if isinstance(version, str)
                )
                if len(named) == len(versions):
                    supported = named

            case _:
                pass  # unknown

        raise MCPIncompatiblePeer(
            "MCP server does not support the protocol version of the client",
            supported=supported,
            server=server,
        ) from exc


def _described(
    result: Mapping[str, BasicValue],
    /,
    *,
    server: str,
) -> MCPServerDescription:
    if _result_type(result, server=server) != "complete":
        raise MCPInvalidMessage(
            "MCP server answered server/discover with an unexpected resultType",
            server=server,
        )

    try:
        return MCPServerDescription.from_result(result)

    # not chained: the exception may quote the received data
    except ValueError:
        raise MCPInvalidMessage(
            "MCP server answered server/discover with an invalid result",
            server=server,
        ) from None


def _result_type(
    result: Mapping[str, BasicValue],
    /,
    *,
    server: str,
) -> str:
    try:
        return MCPResultMessage.result_type(result)

    except ValueError as exc:
        raise MCPInvalidMessage(
            "MCP server sent a result with a malformed resultType",
            server=server,
        ) from exc


def _request_state(
    result: Mapping[str, BasicValue],
    /,
    *,
    server: str,
) -> str:
    try:
        input_required: MCPInputRequiredResult = MCPInputRequiredResult.from_mapping(
            result,
            ignore_extra=True,
        )

    # not chained: the exception may quote the received data
    except TypeError, ValueError, ValidationError:
        raise MCPInvalidMessage(
            "MCP server sent an invalid input-required result",
            server=server,
        ) from None

    # the client declares no input kinds, so it can answer no input request (FR-29)
    if input_required.input_requests is not Missing or input_required.request_state is Missing:
        raise MCPInvalidMessage(
            "MCP server requested input the client did not declare",
            server=server,
        )

    return input_required.request_state


def _completion(
    opened: _Open,
    result_type: str,
    /,
) -> MCPResultCompletion | None:
    for extension in opened.extensions.values():
        completion: MCPResultCompletion | None = extension.result_types.get(result_type)
        if completion is not None:
            return completion

    return None


async def _acknowledged(
    messages: AsyncIterator[MCPNotificationMessage],
    /,
    *,
    server: str,
) -> str | int:
    # the tag of the acknowledgement is the subscription ID; messages before it are skipped
    with _compatible(server=server):
        async for message in messages:
            if message.method != _ACKNOWLEDGED:
                continue

            subscription: str | int | None = _subscription(message)
            if subscription is not None:
                return subscription  # leaving the loop keeps the messages open

    raise MCPInvalidMessage(
        "MCP server ended a subscription before acknowledging it",
        server=server,
    )


async def _subscribed(
    messages: AsyncIterator[MCPNotificationMessage],
    subscription: str | int,
    /,
    *,
    server: str,
) -> AsyncGenerator[MCPServerNotification]:
    with _compatible(server=server):
        async for message in messages:
            if _subscription(message) != subscription:
                continue  # not of this subscription (FR-27)

            notification: MCPServerNotification
            try:
                notification = message.server_notification()

            except ValueError:
                ctx.log_warning(
                    "MCP client %s skipped a malformed %s notification",
                    server,
                    message.method,  # one of the known methods, never server text
                )
                continue

            yield notification


def _subscription(
    message: MCPNotificationMessage,
    /,
) -> str | int | None:
    match message.params:
        case {"_meta": {**meta}}:
            match meta.get(MCP_META_SUBSCRIPTION_ID):
                case bool():
                    return None  # a bool is an int to python, not to json

                case str() | int() as subscription:
                    return subscription

                case _:
                    return None

        case _:
            return None


async def _released(
    http_client: HTTPXClient,
    /,
    *,
    server: str,
) -> None:
    try:
        await http_client.__aexit__(None, None, None)

    except Exception as exc:
        # teardown errors are logged by type only, never raised
        ctx.log_warning(
            "MCP client %s failed to close its HTTP client: %s",
            server,
            type(exc).__name__,
        )


def _content_part(
    block: MCPContentBlock,
    /,
    *,
    scoped: Callable[[str], str],
) -> MultimodalContentPart:
    match block:
        case MCPTextContent(text=text):
            return TextContent(text=text)

        case MCPImageContent(data=data, mime_type=mime_type):
            return ResourceContent.of(data, mime_type=mime_type)

        case MCPAudioContent(data=data, mime_type=mime_type):
            return ResourceContent.of(data, mime_type=mime_type)

        case MCPEmbeddedResource(resource=contents):
            match contents:
                case MCPTextResourceContents(text=text):
                    return TextContent(text=text)

                case MCPBlobResourceContents():
                    return _blob_part(contents)

        case MCPResourceLink():
            return ResourceReference.of(
                scoped(block.uri),
                name=block.name,
                description=None if block.description is Missing else block.description,
                mime_type=None if block.mime_type is Missing else block.mime_type,
            )


def _blob_part(
    blob: MCPBlobResourceContents,
    /,
) -> MultimodalContentPart:
    match blob.mime_type:
        case "text/plain":
            return TextContent(text=b64decode(blob.blob, validate=True).decode())

        case "application/json":
            match json.loads(b64decode(blob.blob, validate=True)):
                case {**artifact}:
                    return ArtifactContent.of(artifact, category="json")

                case _:
                    raise ValueError("The JSON blob holds no object")

        case str() as mime_type:
            return ResourceContent.of(blob.blob, mime_type=mime_type)

        case _:  # Missing, given the default type (FR-61)
            return ResourceContent.of(blob.blob, mime_type=_DEFAULT_MIME_TYPE)


def _error_text(
    content: Sequence[MCPContentBlock],
    /,
) -> str:
    # a block that does not convert does not hide the failure, it is named by its type
    parts: list[MultimodalContentPart] = []
    for block in content:
        try:
            parts.append(_content_part(block, scoped=_unscoped))

        except ValueError, ValidationError, RecursionError:
            parts.append(TextContent(text=f"<{block.type}/>"))

    return MultimodalContent.of(*parts).to_str()


def _unscoped(
    uri: str,
    /,
) -> str:
    return uri  # links of error results are kept as the server sent them


def _encode_identifier(
    identifier: str,
    /,
) -> str:
    # dots separate the identifier from the original authority, escaping them within
    # the identifier keeps the encoded uri unambiguous (`my.server` != `my` + `server`)
    return identifier.replace("%", "%25").replace(".", "%2E")


def _assemble_uri(
    parsed: ParseResult,
    /,
    *,
    scheme: str,
    netloc: str,
    path: str,
) -> str:
    # `urlunparse` restores the `//` authority separator only for schemes it knows, custom
    # schemes like `notes:///docs/a` would lose it - the uri is assembled explicitly instead
    uri: str = f"{scheme}://{netloc}" if scheme else (f"//{netloc}" if netloc else "")
    uri += path
    if parsed.params:
        uri += f";{parsed.params}"

    if parsed.query:
        uri += f"?{parsed.query}"

    if parsed.fragment:
        uri += f"#{parsed.fragment}"

    return uri


@final
class _PagePosition(State):
    """Where a listing continues: the cursor of a server page and the offset within it."""

    cursor: str | None
    offset: int


@final
class _AggregatePosition(State):
    """Where an aggregated listing continues: the sources not listed to their end."""

    pending: Mapping[str, _PagePosition]


def _page_token(
    position: _PagePosition | _AggregatePosition,
    /,
) -> str:
    return _PAGINATION_TOKEN_PREFIX + urlsafe_b64encode(position.to_json().encode()).decode()


def _page_position(
    token: PaginationToken | None,
    /,
) -> _PagePosition:
    match token:
        case str() if token.startswith(_PAGINATION_TOKEN_PREFIX):
            try:
                position: _PagePosition = _PagePosition.from_json(
                    urlsafe_b64decode(token.removeprefix(_PAGINATION_TOKEN_PREFIX)).decode()
                )

            except ValueError, ValidationError:
                # not a token of the client, a cursor of the server
                return _PagePosition(cursor=token, offset=0)

            return _PagePosition(cursor=position.cursor, offset=max(position.offset, 0))

        case str():  # a cursor of the server
            return _PagePosition(cursor=token, offset=0)

        case _:  # the first page, or a token no server issues
            return _PagePosition(cursor=None, offset=0)


def _aggregate_position(
    token: PaginationToken | None,
    /,
    *,
    sources: Collection[str],
) -> dict[str, _PagePosition]:
    start: dict[str, _PagePosition] = {
        source: _PagePosition(cursor=None, offset=0) for source in sources
    }
    match token:
        case str() if token.startswith(_PAGINATION_TOKEN_PREFIX):
            try:
                position: _AggregatePosition = _AggregatePosition.from_json(
                    urlsafe_b64decode(token.removeprefix(_PAGINATION_TOKEN_PREFIX)).decode()
                )

            except ValueError, ValidationError:
                return start  # not a token of the clients, listed from the start

            return {
                source: _PagePosition(cursor=pending.cursor, offset=max(pending.offset, 0))
                for source, pending in position.pending.items()
                if source in sources
            }

        case _:
            return start


@final
class _Unaggregated(State):
    """Not entered, or exited."""


@final
class _Aggregated(State):
    """Entered: the clients of each feature."""

    resources: Mapping[str, MCPClient]
    tools: Sequence[MCPClient]


@final
class MCPClients:
    """Several MCP clients entered together, their features aggregated.

    Entering enters every client concurrently and returns one ``ResourcesRepository`` and
    one ``ToolsProvider`` over the clients declaring them, with meta
    ``{"mcp_server": "mcp_aggregate"}``. Resource URIs route to the client which listed
    them (FR-62); tools listed by more than one client are prefixed by its identifier
    (FR-63).

    Parameters
    ----------
    client
        The first client.
    *clients
        The other clients.

    Raises
    ------
    ValueError
        When two clients share an identifier.

    Examples
    --------
    >>> clients = MCPClients(
    ...     MCPClient.streamable_http("docs", url="https://docs.example.com/mcp"),
    ...     MCPClient.streamable_http("search", url="https://search.example.com/mcp"),
    ... )
    >>> async with ctx.scope("app", disposables=(clients,)):
    ...     tools = await ToolsProvider.load()
    """

    __slots__ = ("_clients", "_state")

    def __init__(
        self,
        client: MCPClient,
        *clients: MCPClient,
    ) -> None:
        self._clients: Mapping[str, MCPClient] = identified(
            (client, *clients),
            identifier=lambda candidate: candidate.identifier,
        )
        self._state: _Unaggregated | _Aggregated = _Unaggregated()

    async def __aenter__(self) -> Sequence[ResourcesRepository | ToolsProvider]:
        """Enter every client concurrently and return the aggregated features.

        When one client fails to enter, the others stop entering, those entered exit and
        the failure propagates.

        Returns
        -------
        Sequence[ResourcesRepository | ToolsProvider]
            The features any client returned, aggregated.

        Raises
        ------
        MCPException
            Any failure of ``MCPClient.__aenter__``.
        """
        resources: dict[str, MCPClient] = {}
        tools: list[MCPClient] = []
        for client, features in await self._entered_clients():
            for feature in features:
                match feature:
                    case ResourcesRepository():
                        resources[client.identifier] = client

                    case ToolsProvider():
                        tools.append(client)

        self._state = _Aggregated(resources=resources, tools=tools)
        meta: Meta = Meta.of({"mcp_server": _AGGREGATE})
        aggregated: list[ResourcesRepository | ToolsProvider] = []
        if resources:
            aggregated.append(
                ResourcesRepository(
                    list_fetching=self.resources_list,
                    fetching=self.resource_fetch,
                    uploading=self.resource_upload,
                    deleting=self.resource_delete,
                    meta=meta,
                )
            )

        if tools:
            aggregated.append(ToolsProvider(loading=self.tools_fetch, meta=meta))

        return aggregated

    async def _entered_clients(
        self,
    ) -> Sequence[tuple[MCPClient, Sequence[ResourcesRepository | ToolsProvider]]]:
        clients: Sequence[MCPClient] = tuple(self._clients.values())
        entering: list[Task[Sequence[ResourcesRepository | ToolsProvider]]] = []
        try:
            await _concurrently((client.__aenter__() for client in clients), tasks=entering)

        except BaseException:
            # failure or cancellation - the other enterings were cancelled and ended; the
            # clients which entered exit, a client failing to enter released itself
            await gather(
                *(
                    client.__aexit__(None, None, None)
                    for client, task in zip(clients, entering, strict=True)
                    if not task.cancelled() and task.exception() is None
                ),
                return_exceptions=True,
            )
            raise

        return tuple(zip(clients, (task.result() for task in entering), strict=True))

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit every client, also when some fail to.

        Raises
        ------
        BaseException
            The failure of the one client failing to exit, or a ``BaseExceptionGroup`` of
            the failures of several.
        """
        self._state = _Unaggregated()
        results: Sequence[BaseException | None] = await gather(
            *(client.__aexit__(exc_type, exc_val, exc_tb) for client in self._clients.values()),
            return_exceptions=True,
        )
        failures: Sequence[BaseException] = [
            result for result in results if isinstance(result, BaseException)
        ]
        if len(failures) == 1:
            raise failures[0]

        if failures:
            raise BaseExceptionGroup("Failed to close MCP clients", failures)

    async def resources_list(
        self,
        *,
        mcp_server: str | None = None,
        pagination: Pagination | None,
        **extra: Any,
    ) -> Paginated[ResourceReference]:
        """List the resources of one client, or of all of them.

        Parameters
        ----------
        mcp_server
            Identifier of the client to list, ``None`` for all of them.
        pagination
            The page to list, the first 32 references when ``None``.
        **extra
            Arguments passed to ``MCPClient.resources_list``.

        Returns
        -------
        Paginated[ResourceReference]
            The references, with the token of the next page or ``None`` at the end; an
            empty page for an unknown client.

        Raises
        ------
        MCPException
            When the clients are not entered, or any failure of a client.
        """
        requested: Pagination = (
            pagination
            if pagination is not None
            else Pagination.of(token=None, limit=_DEFAULT_PAGINATION_LIMIT)
        )
        sources: Mapping[str, MCPClient] = self._aggregated().resources
        if mcp_server is None:
            return await _aggregated_listing(sources, requested, **extra)

        source: MCPClient | None = sources.get(mcp_server)
        if source is None:
            return Paginated[ResourceReference]((), pagination=requested.with_token(None))

        return await source.resources_list(requested, **extra)

    async def resource_fetch(
        self,
        uri: str,
        **extra: Any,
    ) -> Collection[ResourceReference] | ResourceContent | None:
        """Read a resource from the client which listed it (FR-62).

        Returns
        -------
        Collection[ResourceReference] | ResourceContent | None
            As ``MCPClient.resource_fetch``; ``None`` when no client with resources
            listed the URI.

        Raises
        ------
        MCPException
            When the clients are not entered, or any failure of the client.
        """
        identifier: str | None = self._client_identifier_for_uri(uri)
        source: MCPClient | None = (
            None if identifier is None else self._aggregated().resources.get(identifier)
        )
        if source is None:
            ctx.log_warning("Requested resource (%s) from unknown source", loggable(uri))
            return None

        return await source.resource_fetch(uri, **extra)

    async def resource_upload(
        self,
        uri: str,
        content: ResourceContent,
        **extra: Any,
    ) -> Meta:
        """Not supported by MCP servers.

        Raises
        ------
        NotImplementedError
            Always; nothing is sent.
        """
        raise NotImplementedError("Resource uploading is not supported by MCP servers")

    async def resource_delete(
        self,
        uri: str,
        **extra: Any,
    ) -> None:
        """Not supported by MCP servers.

        Raises
        ------
        NotImplementedError
            Always; nothing is sent.
        """
        raise NotImplementedError("Resource deleting is not supported by MCP servers")

    async def tools_fetch(
        self,
        *,
        mcp_server: str | None = None,
        **extra: Any,
    ) -> Sequence[Tool]:
        """List the tools of one client, or of all of them (FR-63).

        The tools of all clients keep their names, except names listed by more than one
        client, which become ``<identifier>_<name>``; a renamed tool still calls its server
        with the name the server lists.

        Parameters
        ----------
        mcp_server
            Identifier of the client to list, ``None`` for all of them.
        **extra
            Arguments passed to ``MCPClient.tools_fetch``.

        Returns
        -------
        Sequence[Tool]
            The tools; none for an unknown client.

        Raises
        ------
        MCPException
            When the clients are not entered, or any failure of a client.
        ValueError
            When tools of different origins share a name after the renaming, naming them.
        """
        clients: Sequence[MCPClient] = self._aggregated().tools
        if mcp_server is not None:
            for client in clients:
                if client.identifier == mcp_server:
                    return await client.tools_fetch(**extra)

            return ()

        listings: Sequence[Sequence[CoroutineTool[..., MultimodalContent]]] = await _concurrently(
            client.__mcp_tools__() for client in clients
        )
        listed_by: Counter[str] = Counter(
            name for listing in listings for name in {tool.name for tool in listing}
        )
        # origin: the client and the name the server lists
        entries: Sequence[tuple[tuple[str, str], Tool]] = tuple(
            (
                (client.identifier, tool.name),
                tool.updating(name=f"{client.identifier}_{tool.name}")
                if listed_by[tool.name] > 1
                else tool,
            )
            for client, listing in zip(clients, listings, strict=True)
            for tool in listing
        )
        # a name listed twice by one server passes through as the client passes it, a renamed
        # tool can meet a name of another origin
        if clashing := sorted(
            name
            for name, count in Counter(
                name for name, _ in {(tool.name, origin) for origin, tool in entries}
            ).items()
            if count > 1
        ):
            raise ValueError(f"MCP tools share their names: {', '.join(clashing)}")

        return tuple(tool for _, tool in entries)

    def _aggregated(self) -> _Aggregated:
        match self._state:
            case _Aggregated() as aggregated:
                return aggregated

            case _Unaggregated():
                raise MCPException("MCP clients are not entered", server=_AGGREGATE)

    def _client_identifier_for_uri(
        self,
        uri: str,
        /,
    ) -> str | None:
        if not uri:
            return None

        parsed: ParseResult = urlparse(uri)
        if not parsed.netloc:
            return None

        for identifier in self._clients:
            if _encode_identifier(identifier) == parsed.netloc:
                return identifier

        # the authority of the server follows a dot, as in `mcp://source.host/item`
        encoded_identifier: str = parsed.netloc.split(".", 1)[0]
        for identifier in self._clients:
            if _encode_identifier(identifier) == encoded_identifier:
                return identifier

        return None


async def _aggregated_listing(
    sources: Mapping[str, MCPClient],
    pagination: Pagination,
    /,
    **extra: Any,
) -> Paginated[ResourceReference]:
    # each source is listed from its position, items it delivered beyond the page stay
    # reachable through the same cursor with a larger offset
    pending: dict[str, _PagePosition] = _aggregate_position(pagination.token, sources=sources)
    references: list[ResourceReference] = []
    remaining: int = pagination.limit
    while remaining > 0 and pending:
        listed: Sequence[tuple[str, _PagePosition]] = tuple(pending.items())
        pages: Sequence[Paginated[ResourceReference]] = await _concurrently(
            sources[source].resources_list(
                # the items delivered before are listed again to be skipped below
                Pagination.of(token=position.cursor, limit=position.offset + remaining),
                **extra,
            )
            for source, position in listed
        )
        progressed: bool = False
        for (source, position), page in zip(listed, pages, strict=True):
            if remaining <= 0:
                break  # the other pages are discarded, their positions kept

            available: Sequence[ResourceReference] = tuple(page.items)[position.offset :]
            consumed: int = min(len(available), remaining)
            if consumed > 0:
                references.extend(available[:consumed])
                remaining -= consumed
                progressed = True

            if consumed < len(available):
                pending[source] = _PagePosition(
                    cursor=position.cursor,
                    offset=position.offset + consumed,
                )
                continue

            # the position is serialized into the token, only plain strings carry over
            token: PaginationToken | None = page.pagination.token
            next_cursor: str | None = None if token is None else str(token)
            if next_cursor is None or next_cursor == position.cursor:
                del pending[source]  # listed to its end, or not advancing any further

            else:
                pending[source] = _PagePosition(cursor=next_cursor, offset=0)
                progressed = True

        if not progressed:
            break

    return Paginated[ResourceReference](
        tuple(references[: pagination.limit]),
        pagination=pagination.with_token(
            _page_token(_AggregatePosition(pending=pending)) if pending else None
        ),
    )


async def _concurrently[Result](
    coroutines: Iterable[Coroutine[Any, Any, Result]],
    /,
    *,
    tasks: list[Task[Result]] | None = None,
) -> Sequence[Result]:
    # structured fan-out: the first failure cancels the others and propagates, as `gather`
    # raised it, only once every one ended; `tasks` receives the tasks in coroutine order
    started: list[Task[Result]] = [] if tasks is None else tasks
    failure: Exception | None = None
    try:
        async with TaskGroup() as group:
            started.extend(group.create_task(coroutine) for coroutine in coroutines)

    except ExceptionGroup as failed:
        failure = failed.exceptions[0]  # the first one to fail

    if failure is not None:
        current: Task[Any] | None = current_task()
        if current is not None and current.cancelling():
            # the caller was cancelled while the others were being cancelled: the
            # cancellation wins, as it would have without the failure
            raise CancelledError() from failure

        raise failure  # out of the handler, keeping its own context

    return tuple(task.result() for task in started)
