import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Annotated, Any, Final, Literal, NamedTuple, Self, final

from haiway import Alias, BasicValue, Default, Missing, State, ValidationError

__all__ = (
    "MCP_DEFAULT_MESSAGE_LIMIT",
    "MCP_META_CLIENT_CAPABILITIES",
    "MCP_META_CLIENT_INFO",
    "MCP_META_PROTOCOL_VERSION",
    "MCP_META_SERVER_INFO",
    "MCP_META_SUBSCRIPTION_ID",
    "MCP_MRTR_RETRY_LIMIT",
    "MCP_PROTOCOL_VERSION",
    "MCP_RESOURCE_PAGE_CACHE_LIMIT",
    "MCP_SCHEMA_DEPTH_LIMIT",
    "MCP_SCHEMA_SUBSCHEMA_LIMIT",
    "MCP_SCHEMA_VALUE_LIMIT",
    "MCPAudioContent",
    "MCPAuthenticationChallenge",
    "MCPAuthenticationError",
    "MCPAuthenticationRequest",
    "MCPBlobResourceContents",
    "MCPCallToolResult",
    "MCPCancelledNotification",
    "MCPClientAuthentication",
    "MCPClientCapabilities",
    "MCPConnectionError",
    "MCPContentBlock",
    "MCPEmbeddedResource",
    "MCPError",
    "MCPErrorMessage",
    "MCPException",
    "MCPHTTPError",
    "MCPImageContent",
    "MCPImplementation",
    "MCPIncompatiblePeer",
    "MCPInputRequiredResult",
    "MCPInvalidMessage",
    "MCPListResourceTemplatesResult",
    "MCPListResourcesResult",
    "MCPListToolsResult",
    "MCPMessage",
    "MCPMessages",
    "MCPNotificationMessage",
    "MCPProgressNotification",
    "MCPPromptsListChangedNotification",
    "MCPProtocolError",
    "MCPReadResourceResult",
    "MCPRequestMessage",
    "MCPResource",
    "MCPResourceContents",
    "MCPResourceLink",
    "MCPResourceTemplate",
    "MCPResourceUpdatedNotification",
    "MCPResourcesListChangedNotification",
    "MCPResultMessage",
    "MCPServerAuthorization",
    "MCPServerCapabilities",
    "MCPServerDescription",
    "MCPServerNotification",
    "MCPSubscriptionFilter",
    "MCPSubscriptionsAcknowledgedNotification",
    "MCPTextContent",
    "MCPTextResourceContents",
    "MCPTimeout",
    "MCPTool",
    "MCPToolAnnotations",
    "MCPToolsListChangedNotification",
    "MCPUnaddressedErrorMessage",
    "MCPUnknownNotification",
)

MCP_PROTOCOL_VERSION: Final[str] = "2026-07-28"
"""The one protocol revision draive speaks."""
MCP_MRTR_RETRY_LIMIT: Final[int] = 8
"""Retries of one call answered input-required with request state only (FR-28)."""
MCP_SCHEMA_DEPTH_LIMIT: Final[int] = 32
"""Nesting levels of the ``inputSchema`` of one remote tool (FR-75)."""
MCP_SCHEMA_SUBSCHEMA_LIMIT: Final[int] = 1024
"""Subschemas of the ``inputSchema`` of one remote tool (FR-75)."""
MCP_SCHEMA_VALUE_LIMIT: Final[int] = 65_536
"""Object members and array elements of the tool parameters translated from one ``inputSchema``,
values included, counted wherever inlined definitions repeat them; every 64 characters of a
text, key or value, count as one more (FR-75)."""
MCP_DEFAULT_MESSAGE_LIMIT: Final[int] = 16_777_216
"""Default ``message_limit`` of clients and servers, in bytes (16 MiB)."""
MCP_RESOURCE_PAGE_CACHE_LIMIT: Final[int] = 8
"""``resources/list`` results one client keeps for reuse at most, the latest stored (FR-17)."""
MCP_META_PROTOCOL_VERSION: Final[str] = "io.modelcontextprotocol/protocolVersion"
"""Request ``_meta`` key of the protocol version (FR-6)."""
MCP_META_CLIENT_CAPABILITIES: Final[str] = "io.modelcontextprotocol/clientCapabilities"
"""Request ``_meta`` key of the client capabilities (FR-6)."""
MCP_META_CLIENT_INFO: Final[str] = "io.modelcontextprotocol/clientInfo"
"""Request ``_meta`` key of the client implementation (FR-6)."""
MCP_META_SERVER_INFO: Final[str] = "io.modelcontextprotocol/serverInfo"
"""Result ``_meta`` key of the server implementation (FR-10)."""
MCP_META_SUBSCRIPTION_ID: Final[str] = "io.modelcontextprotocol/subscriptionId"
"""``_meta`` key tagging the messages of a subscription with its request ID (FR-25)."""

# --- facts shared by the modules of draive.mcp, private to it (not exported) ---

# JSON-RPC error codes (FR-2, FR-4, FR-5, FR-7, FR-8, FR-14, FR-15, FR-40)
PARSE_ERROR: Final[int] = -32700
INVALID_REQUEST: Final[int] = -32600
METHOD_NOT_FOUND: Final[int] = -32601
INVALID_PARAMS: Final[int] = -32602
INTERNAL_ERROR: Final[int] = -32603
RESOURCE_NOT_FOUND: Final[int] = -32002  # retired (FR-15), still read by clients (FR-143)
HEADER_MISMATCH: Final[int] = -32020
MISSING_CAPABILITY: Final[int] = -32021
UNSUPPORTED_PROTOCOL_VERSION: Final[int] = -32022
MESSAGE_LIMIT_MINIMUM: Final[int] = 1024
"""Smallest ``message_limit`` of clients and servers, in bytes."""
PARAMETER_HEADER_PREFIX: Final[str] = "Mcp-Param-"
"""Prefix of the header names of tool parameters (FR-38)."""
HTTP_TOKEN: Final[re.Pattern[str]] = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
"""A token of RFC 9110, section 5.6.2: a field name, or the name of an auth-param."""


class MCPException(Exception):
    """Base of every MCP failure; also raised for misuse, such as entering a client twice.

    No message carries a header value, a request body or a tool argument.

    Parameters
    ----------
    message
        Description of the failure.
    server
        Identifier of the client, or name of the server, the failure belongs to.
    """

    __slots__ = ("server",)

    def __init__(
        self,
        message: str,
        /,
        *,
        server: str,
    ) -> None:
        super().__init__(message)
        self.server: str = server


@final
class MCPConnectionError(MCPException):
    """The transport could not be opened or ended before a response."""

    __slots__ = ()


@final
class MCPTimeout(MCPException):
    """A request exceeded its timeout.

    Parameters
    ----------
    method
        Method of the request which timed out.
    timeout
        Timeout which passed, in seconds.
    server
        Identifier of the client the request belongs to.
    """

    __slots__ = ("method", "timeout")

    def __init__(
        self,
        *,
        method: str,
        timeout: float,
        server: str,
    ) -> None:
        super().__init__(
            f"MCP request {method} exceeded its timeout of {timeout}s",
            server=server,
        )
        self.method: str = method
        self.timeout: float = timeout


@final
class MCPProtocolError(MCPException):
    """A JSON-RPC error answered by the peer, or reported by a server handler.

    Parameters
    ----------
    code
        JSON-RPC error code.
    message
        Error message, the text of the exception; ``data`` is not part of it.
    data
        Error data, ``None`` when there is none.
    server
        Identifier of the client, or name of the server, the error belongs to. Server
        handlers may leave it empty: the server dispatching the request fills in its name.
    """

    __slots__ = ("code", "data")

    def __init__(
        self,
        code: int,
        message: str,
        data: BasicValue | None = None,
        *,
        server: str = "",
    ) -> None:
        super().__init__(message, server=server)
        self.code: int = code
        self.data: BasicValue | None = data


@final
class MCPIncompatiblePeer(MCPException):
    """The peer is a legacy peer or shares no protocol version (FR-9, FR-89).

    Parameters
    ----------
    message
        Description of the incompatibility.
    supported
        Protocol versions the peer supports, empty when unknown.
    server
        Identifier of the client.
    """

    __slots__ = ("supported",)

    def __init__(
        self,
        message: str,
        /,
        *,
        supported: Sequence[str],
        server: str,
    ) -> None:
        super().__init__(message, server=server)
        self.supported: Sequence[str] = tuple(supported)


@final
class MCPInvalidMessage(MCPException):
    """The peer sent a message breaking the protocol (FR-11, FR-29)."""

    __slots__ = ()


@final
class MCPHTTPError(MCPException):
    """An HTTP status the client does not process as a response (FR-89, FR-123, FR-140).

    Parameters
    ----------
    message
        Description of the failure.
    status
        HTTP status of the response.
    server
        Identifier of the client.
    """

    __slots__ = ("status",)

    def __init__(
        self,
        message: str,
        /,
        *,
        status: int,
        server: str,
    ) -> None:
        super().__init__(message, server=server)
        self.status: int = status


@final
class MCPAuthenticationError(MCPException):
    """A request was rejected and the authentication hook did not get it accepted (FR-123).

    Parameters
    ----------
    message
        Description of the failure.
    status
        HTTP status of the last rejection.
    server
        Identifier of the client.
    """

    __slots__ = ("status",)

    def __init__(
        self,
        message: str,
        /,
        *,
        status: Literal[401, 403],
        server: str,
    ) -> None:
        super().__init__(message, server=server)
        self.status: Literal[401, 403] = status


@final
class MCPError(State):
    """The ``error`` member of a JSON-RPC error message."""

    code: int
    message: str
    data: BasicValue | Missing = Missing


@final
class MCPRequestMessage(State):
    """A JSON-RPC request; absent ``params`` decode as empty."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int
    method: str
    params: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])


@final
class MCPNotificationMessage(State):
    """A JSON-RPC notification; ``params`` is ``Missing`` to omit them."""

    jsonrpc: Literal["2.0"] = "2.0"
    method: str
    params: Mapping[str, BasicValue] | Missing = Missing

    def server_notification(self) -> MCPServerNotification:
        """Decode the notification as a server notification.

        Returns
        -------
        MCPServerNotification
            The variant of the method, ``MCPUnknownNotification`` for any other method.

        Raises
        ------
        ValueError
            When the parameters do not match the variant of a known method.
        """
        params: Mapping[str, BasicValue] = {} if self.params is Missing else self.params
        match self.method:
            case "notifications/tools/list_changed":
                variant = MCPToolsListChangedNotification

            case "notifications/resources/list_changed":
                variant = MCPResourcesListChangedNotification

            case "notifications/prompts/list_changed":
                variant = MCPPromptsListChangedNotification

            case "notifications/resources/updated":
                variant = MCPResourceUpdatedNotification

            case "notifications/subscriptions/acknowledged":
                variant = MCPSubscriptionsAcknowledgedNotification

            case "notifications/progress":
                variant = MCPProgressNotification

            case "notifications/cancelled":
                variant = MCPCancelledNotification

            case method:
                return MCPUnknownNotification(method=method, params=params)

        try:
            return variant.from_mapping({**params, "method": self.method}, ignore_extra=True)

        except (TypeError, ValueError, ValidationError) as exc:
            raise ValueError(f"Malformed parameters of {self.method}") from exc


@final
class MCPResultMessage(State):
    """A JSON-RPC result."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int
    result: Mapping[str, BasicValue]

    @staticmethod
    def result_type(
        result: Mapping[str, BasicValue],
        /,
    ) -> str:
        """Read the ``resultType`` of a result object (FR-11).

        Parameters
        ----------
        result
            The result object.

        Returns
        -------
        str
            The ``resultType``, ``"complete"`` when it is absent.

        Raises
        ------
        ValueError
            When ``resultType`` is not a string.
        """
        match result.get("resultType", "complete"):
            case str() as result_type:
                return result_type

            case _:
                raise ValueError("The resultType of a result is not a string")


@final
class MCPErrorMessage(State):
    """A JSON-RPC error answering a request."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int
    error: MCPError


@final
class MCPUnaddressedErrorMessage(State):
    """A JSON-RPC error for a message whose ID could not be read."""

    jsonrpc: Literal["2.0"] = "2.0"
    error: MCPError


type MCPMessage = (
    MCPRequestMessage
    | MCPNotificationMessage
    | MCPResultMessage
    | MCPErrorMessage
    | MCPUnaddressedErrorMessage
)


# --- wire forms, private to draive.mcp (not exported) ---
# The messages as the transports read and write them: the members of the envelope are checked,
# the values it carries (params, result, error data) are kept as json.loads made them, valid JSON
# already, instead of being validated again, deeply, as the members of the messages above are.


class WireRequest(NamedTuple):
    id: str | int
    method: str
    params: Mapping[str, BasicValue]


class WireNotification(NamedTuple):
    method: str
    params: Mapping[str, BasicValue] | Missing


class WireResult(NamedTuple):
    id: str | int
    result: Mapping[str, BasicValue]


class WireError(NamedTuple):
    id: str | int | Missing  # Missing for an error whose request ID could not be read
    code: int
    message: str
    data: BasicValue | Missing


type WireMessage = WireRequest | WireNotification | WireResult | WireError


def wire_message(
    value: BasicValue,
    /,
) -> WireMessage:
    """Classify a parsed JSON value by its keys, as ``MCPMessages.decoded`` documents."""
    if not isinstance(value, Mapping) or value.get("jsonrpc") != "2.0":
        raise ValueError("Malformed JSON-RPC message")

    request_id: str | int | Missing = _wire_id(value)
    match value:
        case {"method": method}:
            params: BasicValue | Missing = value.get("params", Missing)
            if not isinstance(method, str) or not (
                params is Missing or isinstance(params, Mapping)
            ):
                raise ValueError("Malformed JSON-RPC message")

            if request_id is Missing:
                return WireNotification(method=method, params=params)

            return WireRequest(
                id=request_id,
                method=method,
                params={} if params is Missing else params,
            )

        case {"result": {**result}} if request_id is not Missing:
            return WireResult(id=request_id, result=result)

        case {"result": _} if request_id is not Missing:
            raise ValueError("Malformed JSON-RPC message")

        case {"error": {"code": int() as code, "message": str() as message, **error}} if (
            not isinstance(code, bool)
        ):
            return WireError(
                id=request_id,
                code=code,
                message=message,
                data=error.get("data", Missing),
            )

        case _:
            raise ValueError("Malformed JSON-RPC message")


def _wire_id(
    value: Mapping[str, BasicValue],
    /,
) -> str | int | Missing:
    if "id" not in value:
        return Missing

    match value["id"]:
        case bool():  # a bool is an int to python, not to json
            raise ValueError("Malformed JSON-RPC message ID")

        case str() | int() as request_id:
            return request_id

        case _:
            raise ValueError("Malformed JSON-RPC message ID")


@final
class MCPMessages:
    """Classification of received JSON values into ``MCPMessage`` variants."""

    __slots__ = ()

    @staticmethod
    def decoded(
        value: BasicValue,
        /,
    ) -> MCPMessage:
        """Classify a parsed JSON value by its keys and decode it, ignoring unknown members.

        ``method`` with ``id`` is a request, ``method`` without ``id`` a notification,
        ``result`` with ``id`` a result, ``error`` with ``id`` an error and ``error`` without
        ``id`` an unaddressed error (FR-2).

        Parameters
        ----------
        value
            The parsed JSON value.

        Returns
        -------
        MCPMessage
            The decoded message.

        Raises
        ------
        ValueError
            When the value is no message form: not an object, ``jsonrpc`` other than
            ``"2.0"``, an ``id`` that is neither a string nor an integer (``null`` included),
            none of the keys above, or members of the wrong type. The message never echoes
            the value.
        """
        message: WireMessage = wire_message(value)
        try:
            match message:
                case WireRequest(id=request_id, method=method, params=params):
                    return MCPRequestMessage(id=request_id, method=method, params=params)

                case WireNotification(method=method, params=params):
                    return MCPNotificationMessage(method=method, params=params)

                case WireResult(id=request_id, result=result):
                    return MCPResultMessage(id=request_id, result=result)

                case WireError(id=request_id, code=code, message=text, data=data):
                    error = MCPError(code=code, message=text, data=data)
                    if request_id is Missing:
                        return MCPUnaddressedErrorMessage(error=error)

                    return MCPErrorMessage(id=request_id, error=error)

        except (TypeError, ValueError, ValidationError) as exc:
            raise ValueError("Malformed JSON-RPC message") from exc


@final
class MCPImplementation(State):
    """``Implementation`` of the schema, without ``icons``."""

    name: str
    version: str
    title: str | Missing = Missing
    description: str | Missing = Missing
    website_url: Annotated[str | Missing, Alias("websiteUrl")] = Missing


@final
class MCPClientCapabilities(State):
    """``ClientCapabilities`` of the schema; draive sends only ``extensions`` (FR-78)."""

    elicitation: Mapping[str, BasicValue] | Missing = Missing
    experimental: Mapping[str, Mapping[str, BasicValue]] | Missing = Missing
    extensions: Mapping[str, Mapping[str, BasicValue]] | Missing = Missing
    roots: Mapping[str, BasicValue] | Missing = Missing
    sampling: Mapping[str, BasicValue] | Missing = Missing


@final
class MCPServerCapabilities(State):
    """``ServerCapabilities`` of the schema; draive sends ``tools``, ``resources`` and
    ``extensions`` (FR-57)."""

    completions: Mapping[str, BasicValue] | Missing = Missing
    experimental: Mapping[str, Mapping[str, BasicValue]] | Missing = Missing
    extensions: Mapping[str, Mapping[str, BasicValue]] | Missing = Missing
    logging: Mapping[str, BasicValue] | Missing = Missing
    prompts: Mapping[str, BasicValue] | Missing = Missing
    resources: Mapping[str, BasicValue] | Missing = Missing
    tools: Mapping[str, BasicValue] | Missing = Missing


@final
class MCPServerDescription(State):
    """``DiscoverResult`` of the schema, with the ``serverInfo`` of its ``_meta``.

    ``server_info`` is read from ``_meta`` by ``from_result``; a server leaves it ``Missing``
    and adds ``serverInfo`` to every result itself (FR-10).
    """

    supported_versions: Annotated[Sequence[str], Alias("supportedVersions")]
    capabilities: MCPServerCapabilities
    instructions: str | Missing = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing
    server_info: MCPImplementation | Missing = Missing

    @classmethod
    def from_result(
        cls,
        result: Mapping[str, BasicValue],
        /,
    ) -> Self:
        """Decode a ``server/discover`` result object, ignoring unknown members.

        Parameters
        ----------
        result
            The result object.

        Returns
        -------
        Self
            The description, ``server_info`` taken from ``_meta`` when present.

        Raises
        ------
        ValueError
            When the result is not a valid ``DiscoverResult``.
        """
        server_info: BasicValue | Missing = Missing
        meta: BasicValue = result.get("_meta")
        if isinstance(meta, Mapping) and MCP_META_SERVER_INFO in meta:
            server_info = meta[MCP_META_SERVER_INFO]

        try:
            return cls.from_mapping(
                {**result, "server_info": server_info},
                ignore_extra=True,
            )

        except (TypeError, ValueError, ValidationError) as exc:
            raise ValueError("Malformed server/discover result") from exc


@final
class MCPToolAnnotations(State):
    """``ToolAnnotations`` of the schema, never trusted (FR-59)."""

    title: str | Missing = Missing
    read_only_hint: Annotated[bool | Missing, Alias("readOnlyHint")] = Missing
    destructive_hint: Annotated[bool | Missing, Alias("destructiveHint")] = Missing
    idempotent_hint: Annotated[bool | Missing, Alias("idempotentHint")] = Missing
    open_world_hint: Annotated[bool | Missing, Alias("openWorldHint")] = Missing


@final
class MCPTool(State):
    """``Tool`` of the schema, with the schemas kept raw."""

    name: str
    title: str | Missing = Missing
    description: str | Missing = Missing
    input_schema: Annotated[Mapping[str, BasicValue], Alias("inputSchema")]
    output_schema: Annotated[Mapping[str, BasicValue] | Missing, Alias("outputSchema")] = Missing
    annotations: MCPToolAnnotations | Missing = Missing


@final
class MCPTextResourceContents(State):
    """``TextResourceContents`` of the schema."""

    uri: str
    mime_type: Annotated[str | Missing, Alias("mimeType")] = Missing
    text: str


@final
class MCPBlobResourceContents(State):
    """``BlobResourceContents`` of the schema, ``blob`` in base64."""

    uri: str
    mime_type: Annotated[str | Missing, Alias("mimeType")] = Missing
    blob: str


type MCPResourceContents = MCPTextResourceContents | MCPBlobResourceContents


@final
class MCPTextContent(State):
    """Text block of ``ContentBlock``."""

    type: Literal["text"]
    text: str


@final
class MCPImageContent(State):
    """Image block of ``ContentBlock``, ``data`` in base64."""

    type: Literal["image"]
    data: str
    mime_type: Annotated[str, Alias("mimeType")]


@final
class MCPAudioContent(State):
    """Audio block of ``ContentBlock``, ``data`` in base64."""

    type: Literal["audio"]
    data: str
    mime_type: Annotated[str, Alias("mimeType")]


@final
class MCPResourceLink(State):
    """Resource link block of ``ContentBlock``."""

    type: Literal["resource_link"]
    uri: str
    name: str
    title: str | Missing = Missing
    description: str | Missing = Missing
    mime_type: Annotated[str | Missing, Alias("mimeType")] = Missing
    size: int | Missing = Missing


@final
class MCPEmbeddedResource(State):
    """Embedded resource block of ``ContentBlock``."""

    type: Literal["resource"]
    resource: MCPResourceContents


type MCPContentBlock = (
    MCPTextContent | MCPImageContent | MCPAudioContent | MCPResourceLink | MCPEmbeddedResource
)


@final
class MCPCallToolResult(State):
    """``CallToolResult`` of the schema."""

    content: Sequence[MCPContentBlock]
    structured_content: Annotated[BasicValue | Missing, Alias("structuredContent")] = Missing
    is_error: Annotated[bool, Alias("isError")] = False


@final
class MCPResource(State):
    """``Resource`` of the schema, without ``icons``."""

    uri: str
    name: str
    title: str | Missing = Missing
    description: str | Missing = Missing
    mime_type: Annotated[str | Missing, Alias("mimeType")] = Missing
    size: int | Missing = Missing


@final
class MCPResourceTemplate(State):
    """``ResourceTemplate`` of the schema, without ``icons``."""

    uri_template: Annotated[str, Alias("uriTemplate")]
    name: str
    title: str | Missing = Missing
    description: str | Missing = Missing
    mime_type: Annotated[str | Missing, Alias("mimeType")] = Missing


@final
class MCPListToolsResult(State):
    """``ListToolsResult`` of the schema; the cache fields may be absent (FR-17)."""

    tools: Sequence[MCPTool]
    next_cursor: Annotated[str | Missing, Alias("nextCursor")] = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPListResourcesResult(State):
    """``ListResourcesResult`` of the schema; the cache fields may be absent (FR-17)."""

    resources: Sequence[MCPResource]
    next_cursor: Annotated[str | Missing, Alias("nextCursor")] = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPListResourceTemplatesResult(State):
    """``ListResourceTemplatesResult`` of the schema; the cache fields may be absent."""

    resource_templates: Annotated[Sequence[MCPResourceTemplate], Alias("resourceTemplates")]
    next_cursor: Annotated[str | Missing, Alias("nextCursor")] = Missing
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPReadResourceResult(State):
    """``ReadResourceResult`` of the schema; the cache fields may be absent."""

    contents: Sequence[MCPResourceContents]
    ttl_ms: Annotated[int | Missing, Alias("ttlMs")] = Missing
    cache_scope: Annotated[Literal["private", "public"] | Missing, Alias("cacheScope")] = Missing


@final
class MCPSubscriptionFilter(State):
    """``SubscriptionFilter`` of the schema, the ``notifications`` of a subscription."""

    tools_list_changed: Annotated[bool | Missing, Alias("toolsListChanged")] = Missing
    prompts_list_changed: Annotated[bool | Missing, Alias("promptsListChanged")] = Missing
    resources_list_changed: Annotated[bool | Missing, Alias("resourcesListChanged")] = Missing
    resource_subscriptions: Annotated[
        Sequence[str] | Missing,
        Alias("resourceSubscriptions"),
    ] = Missing


@final
class MCPToolsListChangedNotification(State):
    """``notifications/tools/list_changed``."""

    method: Literal["notifications/tools/list_changed"]


@final
class MCPResourcesListChangedNotification(State):
    """``notifications/resources/list_changed``."""

    method: Literal["notifications/resources/list_changed"]


@final
class MCPPromptsListChangedNotification(State):
    """``notifications/prompts/list_changed``."""

    method: Literal["notifications/prompts/list_changed"]


@final
class MCPResourceUpdatedNotification(State):
    """``notifications/resources/updated``."""

    method: Literal["notifications/resources/updated"]
    uri: str


@final
class MCPSubscriptionsAcknowledgedNotification(State):
    """``notifications/subscriptions/acknowledged``, the notification types agreed to."""

    method: Literal["notifications/subscriptions/acknowledged"]
    notifications: MCPSubscriptionFilter


@final
class MCPProgressNotification(State):
    """``notifications/progress``."""

    method: Literal["notifications/progress"]
    progress_token: Annotated[str | int, Alias("progressToken")]
    progress: float
    total: float | Missing = Missing
    message: str | Missing = Missing


@final
class MCPCancelledNotification(State):
    """``notifications/cancelled``."""

    method: Literal["notifications/cancelled"]
    request_id: Annotated[str | int, Alias("requestId")]
    reason: str | Missing = Missing


@final
class MCPUnknownNotification(State):
    """A notification of any method without a variant of its own, kept as received."""

    method: str
    params: Mapping[str, BasicValue]


type MCPServerNotification = (
    MCPToolsListChangedNotification
    | MCPResourcesListChangedNotification
    | MCPPromptsListChangedNotification
    | MCPResourceUpdatedNotification
    | MCPSubscriptionsAcknowledgedNotification
    | MCPProgressNotification
    | MCPCancelledNotification
    | MCPUnknownNotification
)


@final
class MCPInputRequiredResult(State):
    """``InputRequiredResult`` of the schema, holding at least one of its members (FR-28).

    Decoding takes ``inputRequests`` and ``requestState`` and ignores every other member.

    Raises
    ------
    ValueError
        When constructed or decoded with neither member.
    """

    input_requests: Annotated[
        Mapping[str, Mapping[str, BasicValue]] | Missing,
        Alias("inputRequests"),
    ] = Missing
    request_state: Annotated[str | Missing, Alias("requestState")] = Missing

    def __init__(
        self,
        *,
        input_requests: Mapping[str, Mapping[str, BasicValue]] | Missing = Missing,
        request_state: str | Missing = Missing,
    ) -> None:
        if input_requests is Missing and request_state is Missing:
            raise ValueError(
                "An input-required result holds neither inputRequests nor requestState"
            )

        super().__init__(
            input_requests=input_requests,
            request_state=request_state,
        )

    @classmethod
    def validate(
        cls,
        value: Any,
        /,
    ) -> MCPInputRequiredResult:
        match value:
            case MCPInputRequiredResult():
                return value

            case {**members}:
                return MCPInputRequiredResult(
                    input_requests=members.get("inputRequests", Missing),
                    request_state=members.get("requestState", Missing),
                )

            case _:
                raise TypeError(f"Expected a mapping for {cls.__name__}")


@final
class MCPServerAuthorization(State):
    """Authorization of the requests of an ``MCPServer`` endpoint (FR-111).

    Attributes
    ----------
    authorizing
        Receives the bearer token without the ``Bearer`` prefix and returns the principal
        bound for the request, ``None`` to reject the token. Called once per POST.
    principal
        The class of every principal ``authorizing`` returns; a principal of any other class,
        a subclass included, fails the request as ``authorizing`` raising does.
    challenge
        Auth parameters appended to the ``Bearer`` challenge of a 401.
    """

    authorizing: Callable[[str], Awaitable[State | None]]
    principal: type[State]
    challenge: Mapping[str, str] = Default(factory=dict[str, str])


@final
class MCPAuthenticationRequest(State):
    """The request ``MCPClientAuthentication.authorizing`` supplies headers for.

    Attributes
    ----------
    endpoint
        The MCP endpoint URL of the client.
    method
        The MCP method of the request about to be sent.
    """

    endpoint: str
    method: str


@final
class MCPAuthenticationChallenge(State):
    """A 401 or 403 answer passed to ``MCPClientAuthentication.rejected``.

    Attributes
    ----------
    endpoint
        The MCP endpoint URL of the client.
    method
        The MCP method of the rejected request.
    status
        HTTP status of the rejection.
    challenges
        Every ``WWW-Authenticate`` value of the response, in order.
    """

    endpoint: str
    method: str
    status: Literal[401, 403]
    challenges: Sequence[str]


@final
class MCPClientAuthentication(State):
    """Authentication hook of an ``MCPClient`` (FR-122, FR-123), owned by the application.

    Both functions may run concurrently for concurrent requests of one client. The returned
    header values are secrets the client never logs or serializes.

    Attributes
    ----------
    authorizing
        Returns the headers to add to the POST of a request, resends included.
    rejected
        Decides whether a rejected request is sent again, ``True`` to retry.
    """

    authorizing: Callable[[MCPAuthenticationRequest], Awaitable[Mapping[str, str]]]
    rejected: Callable[[MCPAuthenticationChallenge], Awaitable[bool]]
