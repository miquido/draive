import base64
import binascii
import json
import re
from asyncio import FIRST_COMPLETED, wait
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence
from ipaddress import IPv6Address
from logging import Logger
from math import isfinite
from typing import Any, Final, Literal, cast, final
from uuid import UUID

import httpx2
from haiway import (
    BasicValue,
    HTTPClient,
    HTTPClientError,
    HTTPHeaders,
    HTTPRequesting,
    HTTPResponse,
    HTTPTimeoutError,
    LoggerObservability,
    Map,
    Missing,
    Observability,
    State,
    ValidationError,
    ctx,
)
from haiway.starlette import ObservabilityPreparing, request_trace_context
from starlette.types import Message, Receive, Scope, Send

from draive.mcp.extensions import MCPRequest, MCPServing
from draive.mcp.types import (
    HEADER_MISMATCH,
    HTTP_TOKEN,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_CLIENT_INFO,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SERVER_INFO,
    MCP_PROTOCOL_VERSION,
    MESSAGE_LIMIT_MINIMUM,
    METHOD_NOT_FOUND,
    MISSING_CAPABILITY,
    PARAMETER_HEADER_PREFIX,
    PARSE_ERROR,
    UNSUPPORTED_PROTOCOL_VERSION,
    MCPAuthenticationChallenge,
    MCPAuthenticationError,
    MCPAuthenticationRequest,
    MCPClientAuthentication,
    MCPClientCapabilities,
    MCPConnectionError,
    MCPHTTPError,
    MCPImplementation,
    MCPIncompatiblePeer,
    MCPInvalidMessage,
    MCPNotificationMessage,
    MCPProtocolError,
    MCPServerAuthorization,
    MCPTimeout,
    WireError,
    WireMessage,
    WireNotification,
    WireRequest,
    WireResult,
    wire_message,
)

__all__ = (
    "MCPEndpoint",
    "MCPEndpointDispatch",
    "MCPEndpointEvent",
    "MCPEndpointReply",
    "MCPHTTPTransport",
    "MCPNotified",
)

# --- endpoint (server side): private to draive.mcp, used by MCPServer ---

type MCPEndpointEvent = MCPNotificationMessage | Mapping[str, BasicValue]
"""One message of a streamed reply: a notification, or the result object of the request."""

type MCPEndpointReply = Mapping[str, BasicValue] | AsyncGenerator[MCPEndpointEvent]
"""What a dispatch answers with: the result object, sent as one JSON body, or the messages of
an SSE stream (FR-41)."""

type MCPEndpointDispatch = Callable[
    [MCPRequest, str | int, MCPServing], Awaitable[MCPEndpointReply]
]
"""Routes and handles a request which passed the checks of FR-138, given the request, its
JSON-RPC ID and the serving state of the server.

It raises ``MCPProtocolError`` for every JSON-RPC error it answers with, ``-32601`` for a method
it does not serve (FR-5, FR-87). A result object is sent without ``_meta`` serverInfo, which the
endpoint adds, and gets ``resultType`` ``"complete"`` when it has none (FR-10). A streamed reply
yields its notifications and the result object in sending order; ``MCPProtocolError`` raised by
the stream is sent as the error of the request and ends it. Any other exception is answered with
``-32603`` and logged by its type only (FR-147, FR-72)."""

# HTTP status of a JSON-RPC error by its code (FR-2, FR-4, FR-5, FR-7, FR-8, FR-14, FR-40); an
# error of any other code, -32603 included, is sent with 200
_ERROR_STATUS: Final[Mapping[int, int]] = {
    PARSE_ERROR: 400,
    INVALID_REQUEST: 400,
    INVALID_PARAMS: 400,
    HEADER_MISMATCH: 400,
    MISSING_CAPABILITY: 400,
    UNSUPPORTED_PROTOCOL_VERSION: 400,
    METHOD_NOT_FOUND: 404,
}
# Methods whose Mcp-Name header carries a parameter, by the name of that parameter: the core
# methods (FR-40) and those of the tasks extension (its Streamable HTTP routing headers)
_NAMED_PARAMETERS: Final[Mapping[str, str]] = {
    "tools/call": "name",
    "resources/read": "uri",
    "prompts/get": "name",
    "tasks/get": "taskId",
    "tasks/update": "taskId",
    "tasks/cancel": "taskId",
}
# The visible ASCII a quoted string holds without escaping, no `"` and no `\` (FR-111)
_QUOTABLE: Final[re.Pattern[str]] = re.compile(r"[\t\x20\x21\x23-\x5b\x5d-\x7e]*")
# A header value encoded by its sender (FR-37)
_BASE64_VALUE: Final[re.Pattern[str]] = re.compile(r"=\?base64\?(?P<payload>.*)\?=")
# A Host value, uri-host [ ":" port ] (RFC 9110): an IPv6 literal in brackets, or a name of
# RFC 3986 unreserved characters, which leaves out wildcards and sub-delimiters on purpose
_HOST: Final[re.Pattern[str]] = re.compile(
    r"(?:\[(?P<address>[0-9A-Fa-f:.]+)\]|(?P<name>[A-Za-z0-9._~-]+))(?::(?P<port>[0-9]{1,5}))?"
)
_PORTS: Final[range] = range(65536)


@final
class _Response(State):
    status: int
    headers: Sequence[tuple[str, str]] = ()
    body: str | Missing = Missing  # a JSON-RPC message

    async def send(
        self,
        send: Send,
        /,
    ) -> None:
        headers: list[tuple[bytes, bytes]] = [
            (name.encode("latin-1"), value.encode("latin-1")) for name, value in self.headers
        ]
        body: bytes = b"" if self.body is Missing else self.body.encode()
        if self.body is not Missing:
            headers.append((b"content-type", b"application/json"))

        headers.append((b"content-length", str(len(body)).encode()))
        await send(
            {
                "type": "http.response.start",
                "status": self.status,
                "headers": headers,
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body,
            }
        )


@final
class _Authorization(State):
    authorizing: Callable[[str], Awaitable[State | None]]
    principal: type[State]  # the exact class of every principal (MCPServing.bound_principal)
    challenge: str  # the WWW-Authenticate value of a 401


@final
class _Request(State):
    id: str | int
    request: MCPRequest


@final
class _Notification(State):
    pass


@final
class _Admitted(State):  # a request which passed steps 1 to 10 of FR-138
    id: str | int
    request: MCPRequest
    principal: State | None
    serving: MCPServing


@final
class MCPEndpoint:
    """The ASGI endpoint of an ``MCPServer`` (FR-134, FR-138), private to ``draive.mcp``.

    A callable object rather than a function or a method, so that a Starlette ``Route`` passes
    it every HTTP method (FR-134). It answers every path it receives, checks each POST in the
    order of FR-138 within its host context, and hands the requests which pass to ``dispatch``
    inside a ``draive.mcp.request`` scope (FR-137), cancelling the handling when the client
    disconnects (FR-22).

    Parameters
    ----------
    server_info
        The implementation of the server, sent in the ``_meta`` of every result (FR-10); its
        name names the server in logs (FR-72).
    identity
        Identity token of the server, the one of the serving state it serves with (FR-114).
    dispatch
        Routing and handling of the requests which pass the checks.
    authorization
        Authorization of the requests (FR-111), ``None`` to ignore ``Authorization``.
    allowed_hosts
        The ``Host`` values accepted, each a host with an optional port: one without a port
        accepts its host on any port, one with a port that port only. Hosts compare without
        regard to case, IPv6 addresses in brackets (``[::1]``) by their address. A request
        whose ``Host`` is missing, repeated or not accepted is answered with 421 before any
        other check, against DNS rebinding.
    allowed_origins
        The ``Origin`` values accepted; a request without ``Origin`` is accepted (FR-40).
    message_limit
        Largest accepted request body, in bytes, at least 1024 (FR-40).
    observability
        Observability of the ``draive.mcp.endpoint`` scope every request is processed in
        (FR-174), ``None`` to enter no such scope.

    Raises
    ------
    ValueError
        When ``message_limit`` is below 1024, an ``allowed_hosts`` entry is no host with an
        optional port (a port from 0 to 65535), or a ``challenge`` parameter of
        ``authorization`` has a name which is no HTTP token or a value which is no quoted
        string without escapes (FR-111).
    """

    __slots__ = (
        "_allowed_hosts",
        "_allowed_origins",
        "_authorization",
        "_dispatch",
        "_identity",
        "_message_limit",
        "_observability",
        "_server_info",
        "_server_name",
    )

    def __init__(
        self,
        *,
        server_info: MCPImplementation,
        identity: UUID,
        dispatch: MCPEndpointDispatch,
        authorization: MCPServerAuthorization | None,
        allowed_hosts: Collection[str],
        allowed_origins: Collection[str],
        message_limit: int,
        observability: Observability | Logger | ObservabilityPreparing | None,
    ) -> None:
        if message_limit < MESSAGE_LIMIT_MINIMUM:
            raise ValueError(f"message_limit has to be at least {MESSAGE_LIMIT_MINIMUM}")

        hosts: set[tuple[str, int | None]] = set()
        for entry in allowed_hosts:
            match _host(entry):
                case None:
                    raise ValueError(f"allowed_hosts holds {entry!r}, which is no host")

                case host:
                    hosts.add(host)

        self._server_name: str = server_info.name
        self._server_info: Mapping[str, BasicValue] = server_info.to_mapping()
        self._identity: UUID = identity
        self._dispatch: MCPEndpointDispatch = dispatch
        self._authorization: _Authorization | None = (
            None
            if authorization is None
            else _Authorization(
                authorizing=authorization.authorizing,
                principal=authorization.principal,
                challenge=_challenge(authorization.challenge),
            )
        )
        self._allowed_hosts: frozenset[tuple[str, int | None]] = frozenset(hosts)
        self._allowed_origins: frozenset[str] = frozenset(allowed_origins)
        self._message_limit: int = message_limit
        self._observability: Observability | Logger | ObservabilityPreparing | None = observability

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            raise RuntimeError("The MCP endpoint serves HTTP requests only")

        if self._observability is None:
            await self._handle(scope, receive, send)

        else:
            async with ctx.scope(
                "draive.mcp.endpoint",
                observability=_request_observability(self._observability, scope),
                kind="server",
            ):
                await self._handle(scope, receive, send)

    async def _handle(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        match await self._admitted(scope, receive):
            case "disconnected":
                pass  # nobody to answer

            case _Response() as response:
                await response.send(send)

            case _Notification():
                await _Response(status=202).send(send)

            case _Admitted() as admitted:
                await self._serve(admitted, receive, send)

    async def _admitted(
        self,
        scope: Scope,
        receive: Receive,
    ) -> _Response | _Notification | _Admitted | Literal["disconnected"]:
        headers: Mapping[str, Sequence[str]] = _headers(scope)
        if (refused := self._refused(scope["method"], headers)) is not None:
            return refused

        # before the body, so that a client without the token makes the endpoint read nothing
        match await self._principal(headers.get("authorization", ())):
            case _Response() as response:
                return response

            case principal:
                pass

        match await _body(receive, limit=self._message_limit):
            case "disconnected":
                return "disconnected"

            case "oversized":
                return _unaddressed(413, INVALID_REQUEST, "Request body exceeds the message limit")

            case body:
                return self._checked(headers, body, principal)

    def _checked(
        self,
        headers: Mapping[str, Sequence[str]],
        body: bytearray,
        principal: State | None,
    ) -> _Response | _Notification | _Admitted:
        match _message(body):
            case _Response() as response:
                return response

            case message:
                pass

        match _incoming(message, headers):
            case _Response() as response:
                return response

            case incoming:
                pass

        # the serving state of the host context, which has to be the one of this server
        if not ctx.contains_state(MCPServing) or (
            (serving := ctx.state(MCPServing)).identity != self._identity
        ):
            ctx.log_error("MCP server %s is not serving in its host context", self._server_name)
            return _Response(status=503)

        match incoming:
            case _Notification():
                return incoming

            case _Request():
                return _Admitted(
                    id=incoming.id,
                    request=incoming.request,
                    principal=principal,
                    serving=serving,
                )

    def _refused(
        self,
        method: str,
        headers: Mapping[str, Sequence[str]],
    ) -> _Response | None:
        # the Host first, so that a request under a name not served learns nothing else
        if not self._host_allowed(headers.get("host", ())):
            return _Response(status=421)

        if any(origin not in self._allowed_origins for origin in headers.get("origin", ())):
            return _Response(status=403)

        if method != "POST":
            return _Response(status=405, headers=(("allow", "POST"),))

        return None

    def _host_allowed(
        self,
        values: Sequence[str],
        /,
    ) -> bool:
        match [_host(value) for value in values]:
            case [(name, port)]:
                return (name, port) in self._allowed_hosts or (name, None) in self._allowed_hosts

            case _:  # none, repeated or malformed
                return False

    async def _principal(
        self,
        values: Sequence[str],
        /,
    ) -> State | _Response | None:
        if self._authorization is None:
            return None  # Authorization is ignored

        unauthorized = _Response(
            status=401,
            headers=(("www-authenticate", self._authorization.challenge),),
        )
        scheme: str = ""
        token: str = ""
        match values:
            case [value]:
                scheme, _, token = value.strip().partition(" ")
                token = token.strip()

            case _:
                pass  # none, or ambiguous

        if scheme.lower() != "bearer" or not token:
            return unauthorized

        try:
            principal: State | None = await self._authorization.authorizing(token)

        except Exception as exc:
            # the exception says nothing about the token, and its message may hold anything
            return self._authorization_failure(type(exc).__name__)

        if principal is None:
            return unauthorized

        # a principal of another class, a subclass included, would be bound where the
        # server's extensions do not find it (FR-162): refused as authorizing failing
        if type(principal) is not self._authorization.principal:
            return self._authorization_failure(type(principal).__name__)

        return principal

    def _authorization_failure(
        self,
        kind: str,
        /,
    ) -> _Response:
        # by type only, never the token nor the principal's contents (FR-111)
        ctx.log_error("MCP server %s authorization failed: %s", self._server_name, kind)
        return _Response(status=500)

    async def _serve(
        self,
        admitted: _Admitted,
        receive: Receive,
        send: Send,
    ) -> None:
        async with ctx.scope("draive.mcp.request", admitted.principal, admitted.request):
            # the handling is cancelled when the client leaves (FR-22); the scope joins both
            responding = ctx.spawn(self._respond, admitted, send)
            disconnecting = ctx.spawn(_disconnected, receive)
            try:
                await wait((responding, disconnecting), return_when=FIRST_COMPLETED)

            finally:
                responding.cancel()
                disconnecting.cancel()

    async def _respond(
        self,
        admitted: _Admitted,
        send: Send,
    ) -> None:
        response: _Response | AsyncGenerator[MCPEndpointEvent]
        try:
            reply: MCPEndpointReply = await self._dispatch(
                admitted.request,
                admitted.id,
                admitted.serving,
            )
            response = (
                _Response(status=200, body=self._result(admitted.id, reply))
                if isinstance(reply, Mapping)
                else reply
            )

        except MCPProtocolError as exc:
            response = _addressed(admitted.id, exc.code, str(exc), exc.data)

        except Exception as exc:
            self._log_failure(admitted.request.method, exc)
            response = _addressed(admitted.id, INTERNAL_ERROR, "Internal error")

        # outside of the handling above: a failure to send is no failure of the handler
        match response:
            case _Response():
                await response.send(send)

            case stream:
                await self._stream(admitted, stream, send)

    async def _stream(
        self,
        admitted: _Admitted,
        stream: AsyncGenerator[MCPEndpointEvent],
        send: Send,
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"text/event-stream"),
                    (b"cache-control", b"no-cache"),
                    (b"x-accel-buffering", b"no"),
                ],
            }
        )
        try:
            while True:
                message: str
                try:
                    match await anext(stream):
                        case MCPNotificationMessage() as notification:
                            message = notification.to_json()

                        case result:
                            message = self._result(admitted.id, result)

                except StopAsyncIteration:
                    break

                except MCPProtocolError as exc:
                    await send(_event(_error(admitted.id, exc.code, str(exc), exc.data)))
                    break

                except Exception as exc:
                    self._log_failure(admitted.request.method, exc)
                    await send(_event(_error(admitted.id, INTERNAL_ERROR, "Internal error")))
                    break

                await send(_event(message))

        finally:
            await stream.aclose()

        await send(
            {
                "type": "http.response.body",
                "body": b"",
            }
        )

    def _result(
        self,
        request_id: str | int,
        result: Mapping[str, BasicValue],
        /,
    ) -> str:
        meta: BasicValue = result.get("_meta")
        return _json(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "resultType": "complete",
                    **result,
                    "_meta": {
                        **(meta if isinstance(meta, Mapping) else {}),
                        MCP_META_SERVER_INFO: self._server_info,
                    },
                },
            }
        )

    def _log_failure(
        self,
        method: str,
        exc: Exception,
        /,
    ) -> None:
        # by type only: the message of an arbitrary exception may hold anything (FR-72, FR-147)
        ctx.log_error(
            "MCP server %s failed %s: %s",
            self._server_name,
            method,
            type(exc).__name__,
        )


def _challenge(
    parameters: Mapping[str, str],
    /,
) -> str:
    for name, value in parameters.items():
        if HTTP_TOKEN.fullmatch(name) is None:
            raise ValueError("A challenge parameter name has to be an HTTP token")

        if _QUOTABLE.fullmatch(value) is None:
            raise ValueError(
                "A challenge parameter value has to be visible ASCII without '\"' and '\\'"
            )

    if not parameters:
        return "Bearer"

    return "Bearer " + ", ".join(f'{name}="{value}"' for name, value in parameters.items())


def _request_observability(
    observability: Observability | Logger | ObservabilityPreparing,
    scope: Scope,
    /,
) -> Observability:
    if isinstance(observability, Observability):
        return observability

    if isinstance(observability, Logger):
        return LoggerObservability(observability)

    trace_context: Mapping[str, str] = request_trace_context(scope)
    return observability(
        traceparent=trace_context.get("traceparent"),
        tracestate=trace_context.get("tracestate"),
    )


def _headers(
    scope: Scope,
    /,
) -> Mapping[str, Sequence[str]]:
    headers: dict[str, list[str]] = {}
    for name, value in scope["headers"]:
        headers.setdefault(name.decode("latin-1").lower(), []).append(value.decode("latin-1"))

    return headers


def _host(
    value: str,
    /,
) -> tuple[str, int | None] | None:
    # the normalized host and port of a Host value or an allowed_hosts entry, None when malformed
    parsed: re.Match[str] | None = _HOST.fullmatch(value)
    if parsed is None:
        return None

    port: int | None = None if parsed["port"] is None else int(parsed["port"])
    if port is not None and port not in _PORTS:
        return None

    if parsed["name"] is not None:
        return parsed["name"].lower(), port

    try:
        return f"[{IPv6Address(parsed['address']).compressed}]", port

    except ValueError:
        return None


async def _body(
    receive: Receive,
    /,
    *,
    limit: int,
) -> bytearray | Literal["oversized", "disconnected"]:
    body = bytearray()
    while True:
        message: Mapping[str, Any] = await receive()
        match message["type"]:
            case "http.request":
                body += message.get("body", b"")
                if len(body) > limit:
                    return "oversized"  # the rest is left unread

                if not message.get("more_body", False):
                    return body

            case "http.disconnect":
                return "disconnected"

            case _:
                pass  # no other message is defined for an HTTP request


async def _disconnected(
    receive: Receive,
    /,
) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


def _message(
    body: bytearray,
    /,
) -> WireRequest | WireNotification | _Response:
    try:
        value: BasicValue = _parsed(body)

    # a nesting too deep for the parser, whose bound is the C stack left, raises RecursionError
    except ValueError, RecursionError:
        return _unaddressed(400, PARSE_ERROR, "Parse error")

    if isinstance(value, tuple):  # a batch, removed from MCP (FR-4)
        return _unaddressed(400, INVALID_REQUEST, "Invalid request")

    try:
        message: WireMessage = wire_message(value)

    except ValueError:
        return _unaddressed(400, INVALID_REQUEST, "Invalid request")

    match message:
        case WireRequest() | WireNotification():
            return message

        case WireResult() | WireError():  # a client sends no responses (D-63)
            return _unaddressed(400, INVALID_REQUEST, "Invalid request")


def _incoming(
    message: WireRequest | WireNotification,
    headers: Mapping[str, Sequence[str]],
    /,
) -> _Request | _Notification | _Response:
    match message:
        case WireRequest(method="initialize"):  # a legacy client (FR-88)
            requested: BasicValue = message.params.get("protocolVersion")
            return _addressed(
                message.id,
                UNSUPPORTED_PROTOCOL_VERSION,
                "Unsupported protocol version",
                {
                    "supported": [MCP_PROTOCOL_VERSION],
                    "requested": requested if isinstance(requested, str) else None,
                },
            )

        case WireRequest() if not _headers_match(headers, message):
            return _addressed(message.id, HEADER_MISMATCH, "Header mismatch")

        case WireRequest():
            try:
                return _Request(id=message.id, request=_mcp_request(message))

            except MCPProtocolError as exc:
                return _addressed(message.id, exc.code, str(exc), exc.data)

        case WireNotification() if not _headers_match(headers, message):
            return _unaddressed(400, HEADER_MISMATCH, "Header mismatch")

        case WireNotification():
            return _Notification()


def _mcp_request(
    message: WireRequest,
    /,
) -> MCPRequest:
    # the request metadata of FR-138 step 9: its presence first (-32602, FR-7), then the
    # protocol version (-32022, FR-8), and the shape of the capabilities and the client
    # implementation last (-32602), so a client speaking another version learns the supported
    # one whatever its capabilities look like; no message echoes a received value
    meta: BasicValue = message.params.get("_meta")
    if not isinstance(meta, Mapping):
        raise MCPProtocolError(INVALID_PARAMS, "Missing request metadata")

    protocol_version: BasicValue = meta.get(MCP_META_PROTOCOL_VERSION)
    if not isinstance(protocol_version, str) or MCP_META_CLIENT_CAPABILITIES not in meta:
        raise MCPProtocolError(INVALID_PARAMS, "Missing request metadata")

    if protocol_version != MCP_PROTOCOL_VERSION:
        raise MCPProtocolError(
            UNSUPPORTED_PROTOCOL_VERSION,
            "Unsupported protocol version",
            {"supported": [MCP_PROTOCOL_VERSION], "requested": protocol_version},
        )

    capabilities: BasicValue = meta[MCP_META_CLIENT_CAPABILITIES]
    client_info: BasicValue | Missing = meta.get(MCP_META_CLIENT_INFO, Missing)
    if not isinstance(capabilities, Mapping) or not (
        client_info is Missing or isinstance(client_info, Mapping)
    ):
        raise MCPProtocolError(INVALID_PARAMS, "Malformed request metadata")

    try:
        client_capabilities = MCPClientCapabilities.from_mapping(capabilities, ignore_extra=True)
        implementation: MCPImplementation | Missing = (
            Missing
            if client_info is Missing
            else MCPImplementation.from_mapping(client_info, ignore_extra=True)
        )

    except (TypeError, ValueError, ValidationError) as exc:
        raise MCPProtocolError(INVALID_PARAMS, "Malformed request metadata") from exc

    try:
        return MCPRequest(
            method=message.method,
            params={key: value for key, value in message.params.items() if key != "_meta"},
            meta=meta,
            protocol_version=protocol_version,
            client_capabilities=client_capabilities,
            client_info=implementation,
        )

    # parsed JSON fails haiway's validation only by a nesting deeper than it validates, the
    # answer the request got when that failed decoding it (FR-138 step 6)
    except (TypeError, ValueError, ValidationError, RecursionError) as exc:
        raise MCPProtocolError(INVALID_REQUEST, "Invalid request") from exc


def _parsed(
    data: bytes | bytearray,
    /,
) -> BasicValue:
    # objects and arrays immutable, as haiway's validation makes them, at the parser's cost:
    # the values a message carries are taken as parsed, never validated again
    return json.loads(
        data,
        parse_constant=_no_constant,
        parse_float=_finite_float,
        object_hook=Map,
        array_hook=tuple,
    )


def _no_constant(
    constant: str,
    /,
) -> Any:
    raise ValueError(f"{constant} is no JSON value")


def _finite_float(
    literal: str,
    /,
) -> float:
    # a number literal too large for a float parses to infinity, which no JSON encodes
    value: float = float(literal)
    if not isfinite(value):
        raise ValueError("Number out of range")

    return value


def _headers_match(
    headers: Mapping[str, Sequence[str]],
    message: WireRequest | WireNotification,
    /,
) -> bool:
    protocol_version: str | None = _header(headers, "mcp-protocol-version")
    method: str | None = _header(headers, "mcp-method")
    if protocol_version is None or method != message.method:
        return False

    params: Mapping[str, BasicValue] = {} if message.params is Missing else message.params
    meta: BasicValue = params.get("_meta")
    if (
        isinstance(meta, Mapping)
        and MCP_META_PROTOCOL_VERSION in meta
        and meta[MCP_META_PROTOCOL_VERSION] != protocol_version
    ):
        return False

    parameter: str | None = _NAMED_PARAMETERS.get(message.method)
    if parameter is None or params.get(parameter) is None:
        return True  # a missing parameter is the method's own check

    return _header(headers, "mcp-name") == params[parameter]


def _header(
    headers: Mapping[str, Sequence[str]],
    name: str,
    /,
) -> str | None:
    # None when absent, repeated or wrongly encoded: no value to compare
    match headers.get(name, ()):
        case [value]:
            pass

        case _:
            return None

    encoded: re.Match[str] | None = _BASE64_VALUE.fullmatch(value)
    if encoded is None:
        return value

    payload: str = encoded["payload"]
    try:
        decoded: bytes = base64.b64decode(payload, validate=True)
        # only the canonical form its sender writes
        if base64.b64encode(decoded).decode("ascii") != payload:
            return None

        return decoded.decode("utf-8")

    except binascii.Error, UnicodeDecodeError:
        return None


def _error(
    request_id: str | int,
    code: int,
    message: str,
    data: BasicValue | None = None,
    /,
) -> str:
    error: dict[str, BasicValue] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data

    return _json({"jsonrpc": "2.0", "id": request_id, "error": error})


def _addressed(
    request_id: str | int,
    code: int,
    message: str,
    data: BasicValue | None = None,
    /,
) -> _Response:
    return _Response(
        status=_ERROR_STATUS.get(code, 200),
        body=_error(request_id, code, message, data),
    )


def _unaddressed(
    status: int,
    code: int,
    message: str,
    /,
) -> _Response:
    return _Response(
        status=status,
        body=_json({"jsonrpc": "2.0", "error": {"code": code, "message": message}}),
    )


def _event(
    message: str,
    /,
) -> Message:
    return {
        "type": "http.response.body",
        "body": f"event: message\ndata: {message}\n\n".encode(),
        "more_body": True,
    }


# --- client transport: private to draive.mcp, used by MCPPeer ---

type MCPNotified = Callable[[MCPNotificationMessage], Awaitable[None]]
"""Receives each notification the response of a request carries, in receiving order; the
response is not read further until it returns."""

# Header names the transport owns (FR-37, FR-122), lower case
_TRANSPORT_HEADERS: Final[frozenset[str]] = frozenset(
    {"content-type", "accept", "mcp-protocol-version", "mcp-method", "mcp-name"}
)
# Codes of a server/discover rejection which come from a modern server (FR-89)
_MODERN_REJECTIONS: Final[frozenset[int]] = frozenset(
    {UNSUPPORTED_PROTOCOL_VERSION, HEADER_MISMATCH, MISSING_CAPABILITY, INVALID_PARAMS}
)
# What a response holds besides the messages of its request, skipped with a warning (FR-72)
type _Skipped = Literal["a response to an unknown ID", "a request of the server"]
# A header value sent as it is: visible ASCII and space (FR-37)
_PLAIN_VALUE: Final[re.Pattern[str]] = re.compile(r"[\x20-\x7e]*")
_LINE_END: Final[re.Pattern[bytes]] = re.compile(rb"\r\n|\r|\n")
_SUCCESSFUL: Final[range] = range(200, 300)
_REDIRECTION: Final[range] = range(300, 400)
_CLIENT_ERROR: Final[range] = range(400, 500)


@final
class MCPHTTPTransport:
    """The HTTP transport of an MCP client, private to ``draive.mcp``.

    Sends each request as its own POST (FR-37) through ``requesting``, with redirects disabled
    (FR-140) and the given per-phase timeout (FR-139), calls the authentication hook for every
    POST and on rejections (FR-122, FR-123), reads JSON and SSE responses within
    ``message_limit`` (FR-76) and translates statuses and transport failures into the
    exceptions of the client (FR-89). It keeps no state between requests.

    Parameters
    ----------
    server
        Identifier of the client, naming it in logs and exceptions.
    url
        The MCP endpoint.
    headers
        Headers sent with every request, except those of a name the transport owns (FR-37);
        their values are never logged (FR-124).
    authentication
        The authentication hook, ``None`` to send no hook headers.
    authentication_retry_limit
        Resends of one request after rejections the hook asked to retry.
    message_limit
        Largest JSON body or SSE event accepted, in bytes.
    requesting
        The HTTP client the requests go through; neither entered nor closed here.
    """

    __slots__ = (
        "_authentication",
        "_authentication_retry_limit",
        "_headers",
        "_http",
        "_message_limit",
        "_server",
        "_url",
    )

    def __init__(
        self,
        *,
        server: str,
        url: str,
        headers: Mapping[str, str],
        authentication: MCPClientAuthentication | None,
        authentication_retry_limit: int,
        message_limit: int,
        requesting: HTTPRequesting,
    ) -> None:
        self._server: str = server
        self._url: str = url
        # a header of the transport is sent once, with the transport's value
        self._headers: Mapping[str, str] = {
            name: value for name, value in headers.items() if not transport_owned(name)
        }
        self._authentication: MCPClientAuthentication | None = authentication
        self._authentication_retry_limit: int = authentication_retry_limit
        self._message_limit: int = message_limit
        self._http: HTTPClient = HTTPClient(requesting=requesting)

    async def exchange(
        self,
        request: WireRequest,
        /,
        *,
        timeout: float,
        headers: Mapping[str, str],
        notified: MCPNotified,
    ) -> Mapping[str, BasicValue]:
        """POST a request and read its response until the response to the request.

        The response is released before this returns or raises, and when the awaiting task is
        cancelled, which cancels the request on the server (FR-21, FR-39). Responses to other
        IDs and requests of the server are skipped with a warning, once per response (FR-72).

        Parameters
        ----------
        request
            The request, sent unchanged by every resend (FR-3, FR-123).
        timeout
            Timeout of each phase of the HTTP exchange, each read included, in seconds
            (FR-139, FR-141).
        headers
            Additional headers of this request, encoded per FR-37.
        notified
            Receives the notifications of an SSE response.

        Returns
        -------
        Mapping[str, BasicValue]
            The result object of the response.

        Raises
        ------
        ValueError
            When the hook returns a header the client owns (FR-122), or the parameters hold a
            number JSON has no form of; nothing is sent.
        TypeError
            When the parameters hold a value which is no JSON value; nothing is sent.
        MCPProtocolError
            When the request is answered with a JSON-RPC error.
        MCPTimeout
            When a phase of the exchange exceeds ``timeout``.
        MCPConnectionError
            When the exchange fails, a message exceeds the message limit (FR-76) or the
            response ends before the response to the request.
        MCPHTTPError
            For a 3xx (FR-140), a 413 or 429 (FR-89), a 401 or 403 without the hook (FR-123),
            or another status outside 2xx without a JSON-RPC error of the request.
        MCPAuthenticationError
            When a rejection is not retried (FR-123).
        MCPIncompatiblePeer
            When ``server/discover`` is answered as by a legacy server (FR-89).
        MCPInvalidMessage
            When the response is malformed, of another content type, or a JSON body without
            the response to the request.
        """
        body: bytes = _json(
            {
                "jsonrpc": "2.0",
                "id": request.id,
                "method": request.method,
                "params": request.params,
            }
        ).encode()
        request_headers: Mapping[str, str] = self._request_headers(request, headers)
        resends: int = 0
        while True:
            # the hook runs outside of the translation below: its exceptions pass unchanged
            sent: Mapping[str, str] = await self._authorized(request.method, request_headers)
            answer: Mapping[str, BasicValue] | MCPAuthenticationChallenge
            try:
                response: HTTPResponse = await self._http.request(
                    "POST",
                    url=self._url,
                    headers=sent,
                    body=body,
                    timeout=timeout,
                    follow_redirects=False,  # hook headers never cross origins (FR-140)
                    stream=True,
                )
                stream: AsyncGenerator[bytes] = response.stream_body()
                try:
                    answer = await self._answer(request, response, stream, notified)

                finally:
                    await stream.aclose()

            except HTTPTimeoutError as exc:
                raise MCPTimeout(
                    method=request.method,
                    timeout=timeout,
                    server=self._server,
                ) from exc

            except HTTPClientError as exc:
                raise MCPConnectionError(
                    f"MCP request {request.method} failed: {type(exc).__name__}",
                    server=self._server,
                ) from exc

            match answer:
                case MCPAuthenticationChallenge() as challenge:
                    pass

                case result:
                    return result

            if self._authentication is None:
                raise MCPHTTPError(
                    f"MCP request {request.method} was answered with {challenge.status}",
                    status=challenge.status,
                    server=self._server,
                )

            if (
                await self._authentication.rejected(challenge)
                and resends < self._authentication_retry_limit
            ):
                resends += 1
                continue  # the same message, with the same ID (FR-3)

            raise MCPAuthenticationError(
                f"MCP request {request.method} was rejected with {challenge.status}",
                status=challenge.status,
                server=self._server,
            )

    def _request_headers(
        self,
        request: WireRequest,
        headers: Mapping[str, str],
        /,
    ) -> Mapping[str, str]:
        request_headers: dict[str, str] = {
            **self._headers,
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
            "Mcp-Method": _header_value(request.method),
        }
        parameter: str | None = _NAMED_PARAMETERS.get(request.method)
        if parameter is not None:
            match request.params.get(parameter):
                case str() as name:
                    request_headers["Mcp-Name"] = _header_value(name)

                case _:
                    pass  # nothing to name; the server reports the missing parameter

        for name, value in headers.items():
            request_headers[name] = _header_value(value)

        return request_headers

    async def _authorized(
        self,
        method: str,
        headers: Mapping[str, str],
        /,
    ) -> Mapping[str, str]:
        if self._authentication is None:
            return headers

        added: Mapping[str, str] = await self._authentication.authorizing(
            MCPAuthenticationRequest(endpoint=self._url, method=method)
        )
        # one owner per header name (FR-122); the value is a secret, the name is not
        configured: frozenset[str] = frozenset(name.lower() for name in self._headers)
        for name in added:
            if name.lower() in configured or transport_owned(name):
                raise ValueError(f"The authentication header {name} is a header of the client")

        return {**headers, **added}

    async def _answer(
        self,
        request: WireRequest,
        response: HTTPResponse,
        stream: AsyncGenerator[bytes],
        notified: MCPNotified,
        /,
    ) -> Mapping[str, BasicValue] | MCPAuthenticationChallenge:
        match response.status_code:
            case 401 | 403 as status:
                return MCPAuthenticationChallenge(
                    endpoint=self._url,
                    method=request.method,
                    status=status,
                    challenges=_header_values(response.headers, "www-authenticate"),
                )

            case status if status in _SUCCESSFUL:
                match _media_type(response.headers):
                    case "application/json":
                        match self._response(request, await self._body(stream)):
                            case MCPNotificationMessage():
                                raise MCPInvalidMessage(
                                    f"MCP server answered {request.method} without its response",
                                    server=self._server,
                                )

                            case "a response to an unknown ID" | "a request of the server" as kind:
                                self._log_skipped(kind)
                                raise MCPInvalidMessage(
                                    f"MCP server answered {request.method} without its response",
                                    server=self._server,
                                )

                            case result:
                                return result

                    case "text/event-stream":
                        return await self._streamed(request, stream, notified)

                    case _:
                        raise MCPInvalidMessage(
                            f"MCP server answered {request.method} with an unexpected content type",
                            server=self._server,
                        )

            case status if status in _REDIRECTION or status in (413, 429):
                raise MCPHTTPError(
                    f"MCP request {request.method} was answered with {status}",
                    status=status,
                    server=self._server,
                )

            case status:
                raise self._rejection(request, status, await self._body(stream))

    async def _body(
        self,
        stream: AsyncGenerator[bytes],
        /,
    ) -> bytes:
        body = bytearray()
        async for chunk in stream:
            body += chunk
            if len(body) > self._message_limit:
                raise MCPConnectionError(
                    "MCP response exceeds the message limit",
                    server=self._server,
                )

        return bytes(body)

    async def _streamed(
        self,
        request: WireRequest,
        stream: AsyncGenerator[bytes],
        notified: MCPNotified,
        /,
    ) -> Mapping[str, BasicValue]:
        events = _ServerSentEvents()
        # each kind is logged once per response: a response may repeat it for every event
        skipped: set[_Skipped] = set()
        async for chunk in stream:
            for data in events.feed(chunk):
                if len(data) > self._message_limit:
                    raise MCPConnectionError(
                        "MCP response event exceeds the message limit",
                        server=self._server,
                    )

                match self._response(request, data):
                    case MCPNotificationMessage() as notification:
                        await notified(notification)

                    case "a response to an unknown ID" | "a request of the server" as kind:
                        if kind not in skipped:
                            skipped.add(kind)
                            self._log_skipped(kind)

                    case result:
                        return result

            # the event read so far, bounded before the rest of it arrives
            if events.pending > self._message_limit:
                raise MCPConnectionError(
                    "MCP response event exceeds the message limit",
                    server=self._server,
                )

        raise MCPConnectionError(
            f"MCP response to {request.method} ended before its result",
            server=self._server,
        )

    def _response(
        self,
        request: WireRequest,
        data: bytes,
        /,
    ) -> Mapping[str, BasicValue] | MCPNotificationMessage | _Skipped:
        match _decoded(data, server=self._server):
            case WireResult(id=request_id, result=result) if request_id == request.id:
                return result

            # one without an ID answers the POST it came with
            case WireError(id=request_id) as error if request_id in (request.id, Missing):
                raise _protocol_error(error, server=self._server)

            case WireNotification(method=method, params=params):
                try:  # the members a notification is read by are typed (FR-27)
                    return MCPNotificationMessage(method=method, params=params)

                # not chained: the exception may quote the received data
                except TypeError, ValueError, ValidationError, RecursionError:
                    raise MCPInvalidMessage(
                        "MCP server sent a malformed message",
                        server=self._server,
                    ) from None

            case WireResult() | WireError():
                return "a response to an unknown ID"

            case WireRequest():
                return "a request of the server"

    def _log_skipped(
        self,
        kind: _Skipped,
        /,
    ) -> None:
        ctx.log_warning("MCP client %s skipped %s", self._server, kind)

    def _rejection(
        self,
        request: WireRequest,
        status: int,
        body: bytes,
        /,
    ) -> MCPProtocolError | MCPIncompatiblePeer | MCPHTTPError:
        error: WireError | None = None
        try:
            match _decoded(body, server=self._server):
                case WireError(id=request_id) as decoded if request_id in (request.id, Missing):
                    error = decoded

                case _:
                    pass  # no error of this request

        except MCPInvalidMessage:
            pass  # no JSON-RPC message, such as a page of a proxy

        if (
            request.method == "server/discover"
            and status in _CLIENT_ERROR
            and (error is None or error.code not in _MODERN_REJECTIONS)
        ):
            return MCPIncompatiblePeer(
                f"MCP server answered server/discover with {status} as a legacy server",
                supported=(),
                server=self._server,
            )

        if error is None:
            return MCPHTTPError(
                f"MCP request {request.method} was answered with {status}",
                status=status,
                server=self._server,
            )

        return _protocol_error(error, server=self._server)


@final
class _ServerSentEvents:
    """Incremental parser of an SSE stream, returning the data of each ``message`` event."""

    __slots__ = ("_data", "_event", "_line", "_scanned")

    def __init__(self) -> None:
        self._line: bytearray = bytearray()  # input after the last line end read
        self._scanned: int = 0  # bytes of _line known to hold no line end
        self._data: bytearray = bytearray()  # data lines of the current event, each ending LF
        self._event: bytes = b""  # type of the current event, empty when not given

    @property
    def pending(self) -> int:
        """Bytes of the event being read: its data lines and the line not ended yet."""
        return len(self._data) + len(self._line)

    def feed(
        self,
        chunk: bytes,
        /,
    ) -> Sequence[bytes]:
        self._line += chunk
        events: list[bytes] = []
        start: int = 0
        while (line_end := _LINE_END.search(self._line, self._scanned)) is not None:
            if line_end.group() == b"\r" and line_end.end() == len(self._line):
                break  # possibly the first half of a CRLF

            data: bytes | None = self._ended(bytes(self._line[start : line_end.start()]))
            start = self._scanned = line_end.end()
            if data is not None:
                events.append(data)

        del self._line[:start]
        # a CR left at the end is resolved by the next chunk; nothing before it ends a line
        self._scanned = len(self._line) - 1 if self._line.endswith(b"\r") else len(self._line)
        return events

    def _ended(
        self,
        line: bytes,
        /,
    ) -> bytes | None:
        if not line:  # the end of an event
            data: bytes = bytes(self._data[:-1])  # without the LF of its last line
            event: bytes = self._event
            self._data.clear()
            self._event = b""
            if data and event in (b"", b"message"):
                return data

            return None  # no message: data-less, empty (a keep-alive) or of another type

        if line.startswith(b":"):
            return None  # a comment, such as a keep-alive

        name, _, value = line.partition(b":")
        match name:
            case b"data":
                self._data += value.removeprefix(b" ") + b"\n"

            case b"event":
                self._event = value.removeprefix(b" ")

            case _:
                pass  # id and retry mean nothing to the response of a POST

        return None


def transport_owned(
    name: str,
    /,
) -> bool:
    """Whether the transport sets the header ``name`` itself; private to ``draive.mcp``."""
    lowered: str = name.lower()
    return lowered in _TRANSPORT_HEADERS or lowered.startswith(PARAMETER_HEADER_PREFIX.lower())


def _decoded(
    data: bytes,
    /,
    *,
    server: str,
) -> WireMessage:
    try:
        return wire_message(_parsed(data))

    # not chained: the exception may quote the received data
    except ValueError, RecursionError:
        raise MCPInvalidMessage("MCP server sent a malformed message", server=server) from None


def _protocol_error(
    error: WireError,
    /,
    *,
    server: str,
) -> MCPProtocolError:
    return MCPProtocolError(
        error.code,
        error.message,
        None if error.data is Missing else error.data,
        server=server,
    )


def _header_value(
    value: str,
    /,
) -> str:
    if (
        _PLAIN_VALUE.fullmatch(value) is not None
        and value == value.strip(" ")
        and _BASE64_VALUE.fullmatch(value) is None
    ):
        return value

    return f"=?base64?{base64.b64encode(value.encode()).decode('ascii')}?="


def _header_values(
    headers: HTTPHeaders,
    name: str,
    /,
) -> Sequence[str]:
    # the mapping view of httpx2 joins repeated headers, which breaks challenges holding commas
    if isinstance(headers, httpx2.Headers):
        return tuple(headers.get_list(name))

    return tuple(value for key, value in headers.items() if key.lower() == name)


def _media_type(
    headers: HTTPHeaders,
    /,
) -> str | None:
    match _header_values(headers, "content-type"):
        case [content_type]:
            return media_type(content_type)

        case _:
            return None


def media_type(
    content_type: str,
    /,
) -> str:
    """The media type of a ``Content-Type`` value or a MIME type, in lower case without its
    parameters; private to ``draive.mcp``."""
    return content_type.partition(";")[0].strip().lower()


def _json(
    message: Mapping[str, BasicValue],
    /,
) -> str:
    # a message as plain JSON: its values are not validated by haiway again, only encoded
    return json.dumps(message, separators=(",", ":"), allow_nan=False, default=_json_default)


def _json_default(
    value: Any,
    /,
) -> BasicValue:
    # a mapping or a sequence of a type json does not encode itself, as every BasicValue holds
    match value:
        case Mapping():
            return dict(cast(Mapping[str, BasicValue], value))

        case Sequence() if not isinstance(value, bytes | bytearray):
            return list(cast(Sequence[BasicValue], value))

        case _:
            raise TypeError(f"{type(value).__name__} is no JSON value")
