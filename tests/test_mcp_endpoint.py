import asyncio
import inspect
import json
import logging
import sys
import time
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from types import MappingProxyType
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import (
    BasicValue,
    ContextPresets,
    Jobs,
    JobsMissing,
    Missing,
    Observability,
    ObservabilityLevel,
    State,
    ctx,
)
from haiway.starlette import ServerContext, application
from starlette.routing import Route

from draive.mcp.extensions import MCPRequest, MCPServing
from draive.mcp.http import (
    MCPEndpoint,
    MCPEndpointEvent,
    MCPEndpointReply,
    _decoded,
    _mcp_request,
    _message,
)
from draive.mcp.http import _error as _error_body
from draive.mcp.server import MCPServer
from draive.mcp.skills.types import MCPServedSkills
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_CLIENT_INFO,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SERVER_INFO,
    MCP_META_SUBSCRIPTION_ID,
    MCP_PROTOCOL_VERSION,
    MCPImplementation,
    MCPMessages,
    MCPNotificationMessage,
    MCPProtocolError,
    MCPServerAuthorization,
    WireError,
    WireRequest,
)
from tests._mcp_http import (
    ASGIApp,
    HTTPResult,
    Receive,
    Scope,
    Send,
    request,
    send_and_disconnect,
    serve,
    stream_events,
)

SERVER = "endpoint-test"
_LEGACY = "2025-11-25"
TOKEN = "tok-3f9c-very-secret"


class Principal(State):
    user: str


class OtherPrincipal(State):
    user: str


class HostState(State):
    value: str


class PresetState(State):
    value: str


class Dispatcher:
    """Stub of the dispatch MCPServer provides, recording what reaches it."""

    def __init__(self) -> None:
        self.requests: list[MCPRequest] = []
        self.ids: list[str | int] = []
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.cancelled_at: float | None = None
        self.released = asyncio.Event()

    async def __call__(
        self,
        mcp: MCPRequest,
        request_id: str | int,
        serving: MCPServing,
    ) -> MCPEndpointReply:
        self.requests.append(mcp)
        self.ids.append(request_id)
        match mcp.method:
            case "subscriptions/listen":
                return self._listen(request_id, fail=False)

            case "listen-fail":
                return self._listen(request_id, fail=True)

            case "listen-hang":
                return self._hang()

            case "sleep":
                return await self._sleep()

            case _:
                return self._result(mcp, serving)

    def _result(self, mcp: MCPRequest, serving: MCPServing) -> Mapping[str, BasicValue]:
        match mcp.method:
            case (
                "server/discover"
                | "tools/list"
                | "resources/read"
                | "prompts/get"
                | "tasks/get"
                | "tasks/update"
                | "tasks/cancel"
            ):
                return {"method": mcp.method}

            case "tools/call":
                return self._tool_call(mcp)

            case "context":
                return {
                    "method": ctx.state(MCPRequest).method,
                    "principal": _value(Principal, "user"),
                    "host": _value(HostState, "value"),
                    "preset": _value(PresetState, "value"),
                    "serving": str(serving.identity),
                    "jobs": _jobs_bound(),
                }

            case "log":
                ctx.log_info("tool log record")
                return {}

            case "fail":
                raise RuntimeError(f"secret-value {TOKEN}")

            case "invalid":
                raise MCPProtocolError(-32602, "Invalid cursor", {"cursor": "x"}, server=SERVER)

            case "custom":
                raise MCPProtocolError(-32000, "Custom error", server=SERVER)

            case _:
                raise MCPProtocolError(-32601, "Method not found", server=SERVER)

    def _tool_call(self, mcp: MCPRequest) -> Mapping[str, BasicValue]:
        match mcp.params.get("name"):
            case "typed":
                return {"resultType": "custom", "_meta": {"x": 1}}

            case "unserializable":
                value: Any = object()
                return {"value": value}

            case "proxied":  # mappings of types json does not encode itself
                return {"value": MappingProxyType({"a": MappingProxyType({"b": (1, 2)})})}

            case _:
                return {"content": []}

    async def _sleep(self) -> Mapping[str, BasicValue]:
        self.started.set()
        try:
            await asyncio.sleep(10)

        except asyncio.CancelledError:
            self.cancelled_at = asyncio.get_running_loop().time()
            self.cancelled.set()
            raise

        return {}

    async def _listen(
        self, request_id: str | int, *, fail: bool
    ) -> AsyncGenerator[MCPEndpointEvent]:
        tag: Mapping[str, BasicValue] = {MCP_META_SUBSCRIPTION_ID: request_id}
        yield MCPNotificationMessage(
            method="notifications/subscriptions/acknowledged",
            params={"notifications": {}, "_meta": tag},
        )
        if fail:
            raise RuntimeError(f"secret-value {TOKEN}")

        yield {"_meta": tag}
        yield MCPNotificationMessage(
            method="notifications/cancelled",
            params={"requestId": request_id, "_meta": tag},
        )

    async def _hang(self) -> AsyncGenerator[MCPEndpointEvent]:
        try:
            yield MCPNotificationMessage(method="notifications/x", params={})
            self.started.set()
            await asyncio.sleep(10)

        except asyncio.CancelledError:
            self.cancelled_at = asyncio.get_running_loop().time()
            self.cancelled.set()
            raise

        finally:
            self.released.set()


def _value(state: type[State], attribute: str) -> BasicValue:
    if not ctx.contains_state(state):
        return None

    return getattr(ctx.state(state), attribute)


def _jobs_bound() -> bool:
    try:
        Jobs.binding()

    except JobsMissing:
        return False

    return True


async def _authorizing(token: str) -> State | None:
    match token:
        case "t1":
            return Principal(user="a")

        case "raise":
            raise RuntimeError(f"x {TOKEN}")

        case "other":
            return OtherPrincipal(user=TOKEN)

        case _:
            return None


async def _no_tools_call(mcp: MCPRequest) -> Mapping[str, BasicValue]:
    raise NotImplementedError


def _serving(identity: UUID) -> MCPServing:
    return MCPServing(
        server=SERVER,
        identity=identity,
        principal=None,
        skills=MCPServedSkills(entries=(), directories={}),
        tool=lambda name: None,
        tools_call=_no_tools_call,
    )


def _endpoint(
    dispatcher: Dispatcher,
    *,
    identity: UUID,
    authorization: MCPServerAuthorization | None = None,
    allowed_hosts: Sequence[str] = ("127.0.0.1",),
    allowed_origins: Sequence[str] = (),
    message_limit: int = 67_108_864,
    observability: Any = None,
) -> MCPEndpoint:
    return MCPEndpoint(
        server_info=MCPImplementation(name=SERVER, version="1"),
        identity=identity,
        dispatch=dispatcher,
        authorization=authorization,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        message_limit=message_limit,
        observability=observability,
    )


def _authorization(**challenge: str) -> MCPServerAuthorization:
    return MCPServerAuthorization(
        authorizing=_authorizing,
        principal=Principal,
        challenge=challenge,
    )


def _hosted(endpoint: MCPEndpoint, *states: State) -> ASGIApp:
    # the endpoint in a host context of its own, without Starlette, as the tools bridge runs it
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        async with ctx.scope("host", *states):
            await endpoint(scope, receive, send)

    return app


@asynccontextmanager
async def _mounted(
    endpoint: MCPEndpoint,
    *states: State,
    path: str = "/mcp",
    observability: Observability | None = None,
    presets: Sequence[ContextPresets] = (),
) -> AsyncGenerator[str]:
    context = (
        ServerContext(*states, presets=presets)
        if observability is None
        else ServerContext(*states, presets=presets, observability=observability)
    )
    async with serve(
        application(context, routes=[Route(path, endpoint=endpoint)]),
        lifespan="on",
    ) as url:
        yield url + path


@asynccontextmanager
async def _served(
    dispatcher: Dispatcher,
    *,
    authorization: MCPServerAuthorization | None = None,
    allowed_hosts: Sequence[str] = ("127.0.0.1",),
    allowed_origins: Sequence[str] = (),
    message_limit: int = 67_108_864,
) -> AsyncGenerator[str]:
    identity = uuid4()
    endpoint = _endpoint(
        dispatcher,
        identity=identity,
        authorization=authorization,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
        message_limit=message_limit,
    )
    async with _mounted(endpoint, _serving(identity)) as url:
        yield url


def _meta(version: str = MCP_PROTOCOL_VERSION) -> dict[str, BasicValue]:
    return {MCP_META_PROTOCOL_VERSION: version, MCP_META_CLIENT_CAPABILITIES: {}}


def _body(
    method: str,
    params: Mapping[str, BasicValue] | None = None,
    *,
    request_id: str | int | None = 1,
    meta: Mapping[str, BasicValue] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "jsonrpc": "2.0",
        "method": method,
        "params": {**(params or {}), "_meta": _meta() if meta is None else meta},
    }
    if request_id is not None:
        body["id"] = request_id

    return body


def _headers(
    method: str | None,
    *,
    version: str | None = MCP_PROTOCOL_VERSION,
    name: str | None = None,
    extra: Sequence[tuple[str, str]] = (),
) -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = [("Content-Type", "application/json")]
    if version is not None:
        headers.append(("MCP-Protocol-Version", version))

    if method is not None:
        headers.append(("Mcp-Method", method))

    if name is not None:
        headers.append(("Mcp-Name", name))

    return [*headers, *extra]


async def _post(
    url: str,
    method: str,
    params: Mapping[str, BasicValue] | None = None,
    *,
    name: str | None = None,
    extra: Sequence[tuple[str, str]] = (),
    request_id: str | int | None = 1,
) -> HTTPResult:
    return await request(
        "POST",
        url,
        headers=_headers(method, name=name, extra=extra),
        body=_body(method, params, request_id=request_id),
    )


def _error(result: HTTPResult) -> Mapping[str, Any]:
    assert isinstance(result.json, Mapping)
    error: Any = result.json["error"]
    assert isinstance(error, Mapping)
    return error


def _unaddressed(result: HTTPResult, *, status: int, code: int) -> None:
    assert result.status == status
    assert isinstance(result.json, Mapping)
    assert "id" not in result.json
    assert result.json["jsonrpc"] == "2.0"
    assert _error(result)["code"] == code


def _addressed(result: HTTPResult, *, status: int, code: int, request_id: str | int = 1) -> None:
    assert result.status == status
    assert isinstance(result.json, Mapping)
    assert result.json["id"] == request_id
    assert _error(result)["code"] == code


class Recorder:
    """A test observability recording log lines and the scopes entered and exited."""

    def __init__(self) -> None:
        self.logs: list[tuple[ObservabilityLevel, str]] = []
        self.scopes: list[tuple[str, str, str]] = []  # (event, name, kind)

    def observability(self) -> Observability:
        def log_recording(
            scope: Any,
            level: ObservabilityLevel,
            message: str,
            *args: Any,
            exception: BaseException | None,
        ) -> None:
            self.logs.append((level, message % args if args else message))
            if exception is not None:
                self.logs.append((level, repr(exception)))

        def scope_entering(scope: Any, /, *, links: Any) -> str:
            self.scopes.append(("enter", scope.name, scope.kind))
            return scope.path[0].hex

        def scope_exiting(scope: Any, /, *, exception: BaseException | None) -> None:
            self.scopes.append(("exit", scope.name, scope.kind))

        def ignored(*args: Any, **kwargs: Any) -> None:
            pass

        return Observability(
            trace_identifying=lambda scope: scope.path[0].hex,
            log_recording=log_recording,
            metric_recording=ignored,
            event_recording=ignored,
            attributes_recording=ignored,
            scope_entering=scope_entering,
            scope_exiting=scope_exiting,
        )

    def text(self) -> str:
        return "\n".join(message for _, message in self.logs)


# --- FR-2, FR-4: malformed input ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b'{"jsonrpc": "2.0", "id": 1,',
        b"\xff\xfe",
        b'{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"a": NaN}}',
        b'{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"a": 1e999}}',
        b"",
    ],
    ids=["truncated", "not-utf8", "nan", "overflowing-number", "empty"],
)
async def test_body_which_is_not_json_is_parse_error(body: bytes) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request("POST", url, headers=_headers("tools/list"), body=body)

    _unaddressed(result, status=400, code=-32700)
    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"[" * 100_000 + b"]" * 100_000,
        b'{"jsonrpc": "2.0", "id": 1, "method": "m", "params": '
        + b'{"a":' * 100_000
        + b"1"
        + b"}" * 100_001,
    ],
    ids=["deep-array", "deep-object"],
)
async def test_body_nested_too_deep_is_rejected(body: bytes) -> None:
    # the parser fails on the C stack it has left (-32700, unaddressed), or it parses and the
    # request, which carries no metadata, is answered -32602 (FR-7): either way no 500 and no
    # handler, whichever stack the parser has
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request("POST", url, headers=_headers("m"), body=body)

    assert result.status == 400
    assert isinstance(result.json, Mapping)
    match _error(result)["code"]:
        case -32700 | -32600:
            assert "id" not in result.json

        case -32602:
            assert result.json["id"] == 1

        case other:
            pytest.fail(f"unexpected error code {other}")

    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0", "id": 1, "result": {}},
        {"jsonrpc": "2.0", "id": 1, "error": {"code": 1, "message": "m"}},
        {"jsonrpc": "2.0", "error": {"code": 1, "message": "m"}},
        {"jsonrpc": "1.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": None, "method": "tools/list"},
        "text",
        [{"jsonrpc": "2.0", "id": 1, "method": "server/discover"}],
        [],
    ],
    ids=[
        "no-form",
        "result",
        "error",
        "unaddressed-error",
        "jsonrpc-1",
        "null-id",
        "string",
        "batch",
        "empty-batch",
    ],
)
async def test_value_which_is_no_request_is_invalid_request(body: object) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request("POST", url, headers=_headers("server/discover"), body=body)

    _unaddressed(result, status=400, code=-32600)
    assert dispatcher.requests == []


# --- FR-88: initialize from legacy clients ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "params", "requested"),
    [
        (
            _headers("initialize", version="2025-11-25"),
            {"protocolVersion": "2025-11-25"},
            "2025-11-25",
        ),
        (_headers(None, version="2025-11-25"), {"protocolVersion": "2025-11-25"}, "2025-11-25"),
        ([], {}, None),
        ([], {"protocolVersion": 7}, None),
    ],
    ids=["headers", "no-mcp-method", "no-version", "version-no-string"],
)
async def test_initialize_is_answered_with_supported_versions(
    headers: list[tuple[str, str]],
    params: Mapping[str, BasicValue],
    requested: str | None,
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher, authorization=_authorization()) as url:
        result = await request(
            "POST",
            url,
            headers=[*headers, ("Authorization", "Bearer t1")],
            body={"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": params},
        )

    _addressed(result, status=400, code=-32022, request_id=3)
    assert _error(result)["data"] == {"supported": [MCP_PROTOCOL_VERSION], "requested": requested}
    assert dispatcher.requests == []


# --- FR-40, FR-138 step 8: request headers ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        _headers(None),
        _headers("tools/list", version=None),
        _headers("tools/call"),
        _headers("tools/list", version="2025-11-25"),
        _headers("tools/list", extra=[("Mcp-Method", "tools/list")]),
    ],
    ids=["no-method", "no-version", "other-method", "other-version", "repeated-method"],
)
async def test_missing_or_mismatching_headers_are_header_mismatch(
    headers: list[tuple[str, str]],
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request("POST", url, headers=headers, body=_body("tools/list"))

    _addressed(result, status=400, code=-32020)
    assert dispatcher.requests == []


@pytest.mark.asyncio
async def test_notification_with_mismatching_headers_is_unaddressed_header_mismatch() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request(
            "POST",
            url,
            headers=_headers("notifications/other"),
            body=_body("notifications/cancelled", request_id=None),
        )

    _unaddressed(result, status=400, code=-32020)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "name", "status"),
    [
        ("tools/call", {"name": "b"}, "a", 400),
        ("tools/call", {"name": "b"}, None, 400),
        ("tools/call", {"name": "b"}, "=?base64?Yg==?=", 200),
        ("tools/call", {"name": "Grüße"}, "=?base64?R3LDvMOfZQ==?=", 200),
        ("tools/call", {"name": "b"}, "=?base64?Yg=?=", 400),
        ("tools/call", {"name": "b"}, "=?base64?Yh==?=", 400),
        ("tools/call", {"name": "b"}, "b", 200),
        ("resources/read", {"uri": "a://x"}, "a://x", 200),
        ("resources/read", {"uri": "a://x"}, "a://y", 400),
        ("prompts/get", {"name": "p"}, "p", 200),
        ("prompts/get", {"name": "p"}, "q", 400),
        ("prompts/get", {"name": "p"}, None, 400),
        ("tasks/get", {"taskId": "t-1"}, "t-1", 200),
        ("tasks/get", {"taskId": "t-1"}, "t-2", 400),
        ("tasks/get", {"taskId": "t-1"}, None, 400),
        ("tasks/get", {"taskId": "zadanie-ł"}, "=?base64?emFkYW5pZS3Fgg==?=", 200),
        ("tasks/update", {"taskId": "t-1"}, "t-1", 200),
        ("tasks/update", {"taskId": "t-1"}, "t-2", 400),
        ("tasks/update", {"taskId": "t-1"}, None, 400),
        ("tasks/cancel", {"taskId": "t-1"}, "t-1", 200),
        ("tasks/cancel", {"taskId": "t-1"}, "t-2", 400),
        ("tasks/cancel", {"taskId": "t-1"}, None, 400),
        ("tools/list", {}, "anything", 200),
    ],
    ids=[
        "other-name",
        "no-name",
        "encoded",
        "encoded-utf8",
        "bad-base64",
        "non-canonical-base64",
        "plain",
        "uri",
        "other-uri",
        "prompt",
        "other-prompt",
        "no-prompt-name",
        "task-get",
        "task-get-other-id",
        "task-get-no-name",
        "task-get-encoded",
        "task-update",
        "task-update-other-id",
        "task-update-no-name",
        "task-cancel",
        "task-cancel-other-id",
        "task-cancel-no-name",
        "unnamed-method",
    ],
)
async def test_mcp_name_matches_the_named_parameter(
    method: str,
    params: Mapping[str, BasicValue],
    name: str | None,
    status: int,
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, method, params, name=name)

    assert result.status == status
    if status == 400:
        _addressed(result, status=400, code=-32020)
        assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version_header", "method_header"),
    [("mcp-protocol-version", "mcp-method"), ("MCP-PROTOCOL-VERSION", "MCP-METHOD")],
)
async def test_header_names_match_without_regard_to_case(
    version_header: str,
    method_header: str,
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request(
            "POST",
            url,
            headers=[(version_header, MCP_PROTOCOL_VERSION), (method_header, "server/discover")],
            body=_body("server/discover"),
        )

    assert result.status == 200


# --- FR-7, FR-8: request metadata ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta",
    [
        {MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION},
        {MCP_META_CLIENT_CAPABILITIES: {}},
        {**_meta(), MCP_META_CLIENT_CAPABILITIES: "all"},
        {**_meta(), MCP_META_CLIENT_CAPABILITIES: {"extensions": 1}},
        {**_meta(), MCP_META_CLIENT_INFO: {"name": "c"}},
        {**_meta(), MCP_META_CLIENT_INFO: "c"},
        "meta",
    ],
    ids=[
        "no-capabilities",
        "no-version",
        "capabilities-no-object",
        "malformed-capabilities",
        "client-info-no-version",
        "client-info-no-object",
        "meta-no-object",
    ],
)
async def test_missing_or_malformed_request_metadata_is_invalid_params(meta: object) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        # the version header is left out of the check by sending the body's own
        result = await request(
            "POST",
            url,
            headers=_headers("tools/list"),
            body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": meta}},
        )

    _addressed(result, status=400, code=-32602)
    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-11-25", "2027-01-01"])
async def test_unsupported_protocol_version_names_the_supported_one(version: str) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request(
            "POST",
            url,
            headers=_headers("server/discover", version=version),
            body=_body("server/discover", meta=_meta(version)),
        )

    _addressed(result, status=400, code=-32022)
    assert _error(result)["data"] == {"supported": [MCP_PROTOCOL_VERSION], "requested": version}
    assert dispatcher.requests == []


@pytest.mark.asyncio
async def test_the_version_is_checked_before_the_shape_of_the_metadata() -> None:
    # a client speaking another version learns the supported one, whatever its capabilities
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request(
            "POST",
            url,
            headers=_headers("server/discover", version="2025-11-25"),
            body=_body(
                "server/discover",
                meta={**_meta("2025-11-25"), MCP_META_CLIENT_CAPABILITIES: "all"},
            ),
        )

    _addressed(result, status=400, code=-32022)
    assert dispatcher.requests == []


@pytest.mark.asyncio
async def test_nested_params_are_not_validated_before_the_request_metadata() -> None:
    # parsed, a nesting this deep took haiway's validation seconds before it failed (-32600)
    depth = 20_000
    body = (
        b'{"jsonrpc": "2.0", "id": 1, "method": "m", "params": {"a": '
        + b'{"a":' * depth
        + b"1"
        + b"}" * (depth + 2)
    )
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        started = time.perf_counter()
        result = await request("POST", url, headers=_headers("m"), body=body)
        elapsed = time.perf_counter() - started

    _addressed(result, status=400, code=-32602)
    assert dispatcher.requests == []
    assert elapsed < 2.0


def test_large_bodies_cost_their_parsing_not_a_validation() -> None:
    # about 4 MB of JSON: the server's decoding, an encoding and the client's decoding take
    # less together than one validation of it by haiway, which each of them made before
    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "m", "params": {"items": list(range(500_000))}}
    ).encode()
    started = time.perf_counter()
    validated = MCPMessages.decoded(json.loads(body))
    validation = time.perf_counter() - started

    started = time.perf_counter()
    received = _message(bytearray(body))
    assert isinstance(received, WireRequest)
    answered = _decoded(_error_body(1, -32000, "m", received.params).encode(), server=SERVER)
    elapsed = time.perf_counter() - started

    assert isinstance(answered, WireError)
    assert answered.data == validated.params
    assert elapsed < validation


def test_mcp_request_takes_the_request_metadata() -> None:
    info = {"name": "c", "version": "2", "extra": True}
    meta: dict[str, BasicValue] = {
        **_meta(),
        MCP_META_CLIENT_CAPABILITIES: {"extensions": {"x.example/e": {}}, "other": 1},
        MCP_META_CLIENT_INFO: info,
        "custom": "kept",
    }
    built = _mcp_request(
        WireRequest(id=1, method="tools/call", params={"name": "t", "_meta": meta}),
    )

    assert built.method == "tools/call"
    assert built.params == {"name": "t"}
    assert built.meta == meta
    assert built.protocol_version == MCP_PROTOCOL_VERSION
    assert built.client_capabilities.extensions == {"x.example/e": {}}
    assert built.client_info == MCPImplementation(name="c", version="2")
    assert MCPRequest.from_json(built.to_json()) == built


def test_mcp_request_without_client_info() -> None:
    built = _mcp_request(
        WireRequest(id=1, method="tools/list", params={"_meta": _meta()}),
    )

    assert built.client_info is Missing
    assert built.params == {}


def test_mcp_request_rejects_a_version_which_is_no_string() -> None:
    meta: dict[str, BasicValue] = {MCP_META_PROTOCOL_VERSION: 7, MCP_META_CLIENT_CAPABILITIES: {}}
    with pytest.raises(MCPProtocolError) as raised:
        _mcp_request(
            WireRequest(id=1, method="tools/list", params={"_meta": meta}),
        )

    assert raised.value.code == -32602


def test_mcp_request_checks_the_version_before_the_shape() -> None:
    meta: dict[str, BasicValue] = {**_meta("2027-01-01"), MCP_META_CLIENT_CAPABILITIES: "all"}
    with pytest.raises(MCPProtocolError) as raised:
        _mcp_request(
            WireRequest(id=1, method="tools/list", params={"_meta": meta}),
        )

    assert raised.value.code == -32022


# --- FR-40, FR-138 steps 1, 2 and 4: origin, method, body limit ---


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "PUT", "PATCH", "OPTIONS", "DELETE", "HEAD"])
async def test_methods_other_than_post_are_not_allowed(method: str) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request(method, url, headers=_headers("server/discover"))

    assert result.status == 405
    assert result.headers.get("allow") == "POST"
    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origins", "allowed", "status"),
    [
        (["https://evil.example"], (), 403),
        (["https://evil.example"], ("https://ok.example",), 403),
        (["https://ok.example"], ("https://ok.example",), 200),
        (["https://ok.example", "https://evil.example"], ("https://ok.example",), 403),
        ([], (), 200),
    ],
    ids=["not-allowed", "other-allowed", "allowed", "one-not-allowed", "absent"],
)
async def test_origin_outside_allowed_origins_is_forbidden(
    origins: list[str],
    allowed: tuple[str, ...],
    status: int,
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher, allowed_origins=allowed) as url:
        result = await _post(url, "server/discover", extra=[("Origin", o) for o in origins])

    assert result.status == status
    assert len(dispatcher.requests) == (1 if status == 200 else 0)


@pytest.mark.asyncio
async def test_origin_is_checked_before_method_and_authorization() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher, authorization=_authorization()) as url:
        post = await _post(url, "server/discover", extra=[("Origin", "https://evil.example")])
        get = await request("GET", url, headers=[("Origin", "https://evil.example")])

    assert post.status == 403
    assert get.status == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "hosts", "status"),
    [
        (("127.0.0.1",), ["127.0.0.1"], 200),
        (("127.0.0.1",), ["evil.example"], 421),
        (("127.0.0.1",), [], 421),
        (("127.0.0.1",), ["127.0.0.1", "127.0.0.1"], 421),
        (("localhost",), ["localhost:8000"], 200),
        (("localhost:8000",), ["localhost:8000"], 200),
        (("localhost:8000",), ["localhost:8001"], 421),
        (("localhost:8000",), ["localhost"], 421),
        (("LocalHost",), ["LOCALHOST:1"], 200),
        (("[::1]",), ["[::1]"], 200),
        (("[::1]",), ["[::1]:8000"], 200),
        (("[::1]:8000",), ["[::1]:8000"], 200),
        (("[::1]:8000",), ["[::1]:9000"], 421),
        (("[::1]",), ["[0:0:0:0:0:0:0:1]"], 200),
        (("[::1]",), ["::1"], 421),
        (("[::1]",), ["[::g]"], 421),
        (("localhost",), ["localhost."], 421),
        (("localhost",), ["localhost:"], 421),
        (("localhost",), ["localhost:99999"], 421),
        (("localhost",), ["user@localhost"], 421),
        (("evil.example",), ["evil.example, localhost"], 421),
    ],
    ids=[
        "allowed",
        "not-allowed",
        "missing",
        "repeated",
        "entry-without-port-any-port",
        "entry-with-port-same-port",
        "entry-with-port-other-port",
        "entry-with-port-no-port",
        "case-insensitive",
        "ipv6",
        "ipv6-entry-without-port-any-port",
        "ipv6-entry-with-port-same-port",
        "ipv6-entry-with-port-other-port",
        "ipv6-by-address",
        "ipv6-without-brackets",
        "ipv6-malformed",
        "trailing-dot",
        "empty-port",
        "port-out-of-range",
        "userinfo",
        "list",
    ],
)
async def test_host_outside_allowed_hosts_is_misdirected(
    allowed: tuple[str, ...],
    hosts: list[str],
    status: int,
) -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    endpoint = _endpoint(dispatcher, identity=identity, allowed_hosts=allowed)
    method = "server/discover"
    messages = [{"type": "http.request", "body": json.dumps(_body(method)).encode()}]
    sent: list[Mapping[str, Any]] = []

    async def receive() -> Mapping[str, Any]:
        if messages:
            return messages.pop()

        return await asyncio.get_running_loop().create_future()  # no disconnect

    async def send(message: Mapping[str, Any]) -> None:
        sent.append(message)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            *((b"host", host.encode()) for host in hosts),
            *((name.lower().encode(), value.encode()) for name, value in _headers(method)),
        ],
    }
    await _hosted(endpoint, _serving(identity))(scope, receive, send)

    assert sent[0]["status"] == status
    assert len(dispatcher.requests) == (1 if status == 200 else 0)


@pytest.mark.asyncio
async def test_host_is_checked_before_origin_method_and_authorization() -> None:
    dispatcher = Dispatcher()
    async with _served(
        dispatcher,
        authorization=_authorization(),
        allowed_hosts=("localhost",),  # the client sends 127.0.0.1:<port>
    ) as url:
        post = await _post(url, "server/discover", extra=[("Origin", "https://evil.example")])
        get = await request("GET", url, headers=[("Origin", "https://evil.example")])

    assert post.status == 421
    assert get.status == 421
    assert dispatcher.requests == []


@pytest.mark.parametrize(
    "entry",
    [
        "",
        "https://example.com",
        "example.com/",
        "*.example.com",
        "user@example.com",
        " localhost",
        "localhost:",
        "localhost:65536",
        "::1",
        "[::1",
        "[127.0.0.1]",
    ],
)
def test_malformed_allowed_host_is_rejected(entry: str) -> None:
    with pytest.raises(ValueError, match="allowed_hosts"):
        _endpoint(Dispatcher(), identity=uuid4(), allowed_hosts=("localhost", entry))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("127.0.0.1", 200),
        ("127.0.0.1:8000", 200),
        ("localhost", 200),
        ("localhost:8000", 200),
        ("[::1]", 200),
        ("[::1]:8000", 200),
        ("evil.example", 421),
        ("evil.example:8000", 421),
    ],
)
async def test_server_allows_loopback_hosts_by_default(host: str, status: int) -> None:
    server = MCPServer(name="s", version="1")
    async with serve(server.asgi(), lifespan="on") as url:
        result = await _post(url + "/mcp", "server/discover", extra=[("Host", host)])

    assert result.status == status


@pytest.mark.asyncio
async def test_body_over_default_message_limit_is_too_large() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await request(
            "POST",
            url,
            headers=_headers("tools/list"),
            body=b" " * 67_108_865,
            timeout=30.0,
        )

    _unaddressed(result, status=413, code=-32600)
    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("padding", "status"), [(0, 200), (1, 413)])
async def test_message_limit_is_inclusive(padding: int, status: int) -> None:
    dispatcher = Dispatcher()
    encoded = json.dumps(_body("tools/list")).encode()
    body = encoded + b" " * (1024 - len(encoded) + padding)
    async with _served(dispatcher, message_limit=1024) as url:
        result = await request("POST", url, headers=_headers("tools/list"), body=body)

    assert result.status == status


def test_message_limit_below_minimum_is_rejected() -> None:
    with pytest.raises(ValueError, match="message_limit"):
        _endpoint(Dispatcher(), identity=uuid4(), message_limit=1023)


@pytest.mark.asyncio
async def test_disconnect_while_reading_the_body_answers_nothing() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        received = await send_and_disconnect(
            url.removesuffix("/mcp"),
            path="/mcp",
            headers={"Content-Length": "100", **dict(_headers("tools/list"))},
            body=b'{"jsonrpc"',
        )
        await asyncio.sleep(0.1)

    assert received == b""
    assert dispatcher.requests == []


# --- FR-23, FR-40: notifications ---


@pytest.mark.asyncio
async def test_notification_is_accepted_without_body_and_leaves_handlers_running() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        pending = asyncio.create_task(_post(url, "sleep", request_id=7))
        await asyncio.wait_for(dispatcher.started.wait(), 5)
        accepted = await request(
            "POST",
            url,
            headers=_headers("notifications/cancelled"),
            body=_body("notifications/cancelled", {"requestId": 7}, request_id=None),
        )
        await asyncio.sleep(0.2)
        assert not dispatcher.cancelled.is_set()
        pending.cancel()

    assert accepted.status == 202
    assert accepted.body == b""
    assert dispatcher.ids == [7]  # the notification reached no handler


# --- FR-5, FR-10, FR-41, FR-147: dispatch and responses ---


@pytest.mark.asyncio
async def test_result_of_mapping_types_json_does_not_know_is_encoded() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, "tools/call", {"name": "proxied"}, name="proxied")

    assert result.status == 200
    assert isinstance(result.json, Mapping)
    assert result.json["result"]["value"] == {"a": {"b": [1, 2]}}


@pytest.mark.asyncio
async def test_result_carries_result_type_and_server_info() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        plain = await _post(url, "tools/call", {"name": "b"}, name="b")
        typed = await _post(url, "tools/call", {"name": "typed"}, name="typed", request_id="r")

    assert plain.status == 200
    assert plain.headers.get("content-type") == "application/json"
    assert plain.json == {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [],
            "resultType": "complete",
            "_meta": {MCP_META_SERVER_INFO: {"name": SERVER, "version": "1"}},
        },
    }
    assert typed.json == {
        "jsonrpc": "2.0",
        "id": "r",
        "result": {
            "resultType": "custom",
            "_meta": {"x": 1, MCP_META_SERVER_INFO: {"name": SERVER, "version": "1"}},
        },
    }


@pytest.mark.asyncio
async def test_dispatch_receives_the_request_without_meta() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        await _post(url, "tools/call", {"name": "b", "arguments": {"x": 1}}, name="b")

    [received] = dispatcher.requests
    assert received.params == {"name": "b", "arguments": {"x": 1}}
    assert received.protocol_version == MCP_PROTOCOL_VERSION


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["prompts/list", "ping", "completion/complete"])
async def test_unknown_method_is_not_found(method: str) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, method)

    _addressed(result, status=404, code=-32601)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "status", "code", "message", "data"),
    [
        ("invalid", 400, -32602, "Invalid cursor", {"cursor": "x"}),
        ("custom", 200, -32000, "Custom error", None),
    ],
)
async def test_protocol_error_of_the_handler_is_sent(
    method: str,
    status: int,
    code: int,
    message: str,
    data: object,
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, method)

    _addressed(result, status=status, code=code)
    error = _error(result)
    assert error["message"] == message
    assert error.get("data") == data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "name"),
    [("fail", {}, None), ("tools/call", {"name": "unserializable"}, "unserializable")],
    ids=["raises", "unserializable"],
)
async def test_other_handler_failure_is_internal_error_logged_by_type(
    method: str,
    params: Mapping[str, BasicValue],
    name: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, method, params, name=name)

    _addressed(result, status=200, code=-32603)
    assert _error(result)["message"] == "Internal error"
    assert "secret-value" not in result.body.decode()
    assert "secret-value" not in caplog.text
    assert any(
        record.levelno == logging.ERROR and SERVER in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_subscription_is_answered_with_an_event_stream() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, "subscriptions/listen", {"notifications": {}}, request_id=7)

    assert result.status == 200
    assert result.headers.get("content-type") == "text/event-stream"
    assert result.headers.get("x-accel-buffering") == "no"
    assert result.events is not Missing
    tag = {MCP_META_SUBSCRIPTION_ID: 7}
    assert [json.loads(event.data) for event in result.events] == [
        {
            "jsonrpc": "2.0",
            "method": "notifications/subscriptions/acknowledged",
            "params": {"notifications": {}, "_meta": tag},
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "result": {
                "resultType": "complete",
                "_meta": {**tag, MCP_META_SERVER_INFO: {"name": SERVER, "version": "1"}},
            },
        },
        {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 7, "_meta": tag},
        },
    ]


@pytest.mark.asyncio
async def test_failing_stream_ends_with_internal_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, "listen-fail", request_id=7)

    assert result.events is not Missing
    messages = [json.loads(event.data) for event in result.events]
    assert messages[0]["method"] == "notifications/subscriptions/acknowledged"
    assert messages[1] == {
        "jsonrpc": "2.0",
        "id": 7,
        "error": {"code": -32603, "message": "Internal error"},
    }
    assert len(messages) == 2
    assert "secret-value" not in caplog.text


@pytest.mark.asyncio
async def test_session_headers_are_ignored() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(
            url,
            "server/discover",
            extra=[("Mcp-Session-Id", "x"), ("Last-Event-ID", "5")],
        )

    assert result.status == 200
    assert result.headers.get("mcp-session-id") is None
    assert len(dispatcher.requests) == 1


# --- FR-111: authorization ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authorization",
    [
        [("Authorization", "Bearer t2")],
        [],
        [("Authorization", "Bearer")],
        [("Authorization", "Basic dDE=")],
        [("Authorization", "Bearer t1"), ("Authorization", "Bearer t1")],
    ],
    ids=["rejected", "absent", "bare", "other-scheme", "repeated"],
)
async def test_request_without_accepted_token_is_unauthorized(
    authorization: list[tuple[str, str]],
) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher, authorization=_authorization()) as url:
        result = await _post(url, "server/discover", extra=authorization)

    assert result.status == 401
    assert result.headers.get_all("www-authenticate") == ("Bearer",)
    assert result.body == b""
    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "body"),
    [
        (_headers("tools/list"), b"{}"),
        (_headers("tools/list"), b"not json"),
        (_headers(None), json.dumps({"jsonrpc": "2.0", "id": 3, "method": "initialize"}).encode()),
        (_headers("tools/list"), b" " * 1025),
    ],
    ids=["invalid-request", "not-json", "legacy-initialize", "oversized"],
)
async def test_authorization_comes_before_the_body_checks(
    headers: list[tuple[str, str]],
    body: bytes,
) -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    endpoint = _endpoint(
        dispatcher,
        identity=identity,
        authorization=_authorization(),
        message_limit=1024,
    )
    async with _mounted(endpoint, _serving(identity)) as url:
        result = await request(
            "POST", url, headers=[*headers, ("Authorization", "Bearer t2")], body=body
        )

    assert result.status == 401
    assert result.headers.get_all("www-authenticate") == ("Bearer",)
    assert dispatcher.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", [[], [(b"authorization", b"Bearer t2")]])
async def test_request_without_accepted_token_is_refused_without_reading_its_body(
    authorization: list[tuple[bytes, bytes]],
) -> None:
    identity = uuid4()
    endpoint = _endpoint(Dispatcher(), identity=identity, authorization=_authorization())
    received: list[Mapping[str, Any]] = []
    sent: list[Mapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        message: dict[str, Any] = {"type": "http.request", "body": b"{}", "more_body": True}
        received.append(message)
        return message

    async def send(message: Mapping[str, Any]) -> None:
        sent.append(message)

    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"host", b"127.0.0.1"),
            *((name.lower().encode(), value.encode()) for name, value in _headers("tools/list")),
            (b"content-length", b"8388608"),
            *authorization,
        ],
    }
    await _hosted(endpoint, _serving(identity))(scope, receive, send)

    assert received == []
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 401
    assert (b"www-authenticate", b"Bearer") in sent[0]["headers"]


@pytest.mark.asyncio
async def test_challenge_parameters_follow_the_bearer_scheme() -> None:
    dispatcher = Dispatcher()
    authorization = _authorization(resource_metadata="https://s.example/prm", scope="a b")
    async with _served(dispatcher, authorization=authorization) as url:
        result = await _post(url, "server/discover", extra=[("Authorization", "Bearer t2")])

    assert result.headers.get_all("www-authenticate") == (
        'Bearer resource_metadata="https://s.example/prm", scope="a b"',
    )


@pytest.mark.parametrize(
    "challenge",
    [{"a b": "x"}, {"realm": 'x"y'}, {"realm": "x\\y"}, {"realm": "x\ny"}, {"": "x"}],
)
def test_invalid_challenge_is_rejected(challenge: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="challenge"):
        _endpoint(Dispatcher(), identity=uuid4(), authorization=_authorization(**challenge))


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["Bearer t1", "bearer t1", "BEARER  t1"])
async def test_principal_of_accepted_token_is_bound_for_the_handler(value: str) -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher, authorization=_authorization()) as url:
        result = await _post(url, "context", extra=[("Authorization", value)])

    assert isinstance(result.json, Mapping)
    assert result.json["result"]["principal"] == "a"


@pytest.mark.asyncio
async def test_failing_authorizing_is_server_error_logged_by_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    dispatcher = Dispatcher()
    async with _served(dispatcher, authorization=_authorization()) as url:
        result = await _post(url, "server/discover", extra=[("Authorization", "Bearer raise")])

    assert result.status == 500
    assert result.body == b""
    assert TOKEN not in caplog.text
    assert any(
        record.levelno == logging.ERROR and "RuntimeError" in record.getMessage()
        for record in caplog.records
    )
    assert dispatcher.requests == []


@pytest.mark.asyncio
async def test_principal_of_another_class_is_server_error_logged_by_type(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # bound by its own class, MCPServing.bound_principal would not find it (FR-162)
    caplog.set_level(logging.DEBUG)
    dispatcher = Dispatcher()
    async with _served(dispatcher, authorization=_authorization()) as url:
        result = await _post(url, "server/discover", extra=[("Authorization", "Bearer other")])

    assert result.status == 500
    assert result.body == b""
    assert TOKEN not in caplog.text
    assert any(
        record.levelno == logging.ERROR and "OtherPrincipal" in record.getMessage()
        for record in caplog.records
    )
    assert dispatcher.requests == []


@pytest.mark.asyncio
async def test_authorization_header_is_ignored_without_authorization() -> None:
    dispatcher = Dispatcher()
    async with _served(dispatcher) as url:
        result = await _post(url, "context", extra=[("Authorization", "Bearer x")])

    assert isinstance(result.json, Mapping)
    assert result.json["result"]["principal"] is None


@pytest.mark.asyncio
async def test_token_never_reaches_logs_or_responses(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    dispatcher = Dispatcher()
    results: list[HTTPResult] = []
    async with _served(dispatcher, authorization=_authorization()) as url:
        for token in (TOKEN, "raise", "t1"):
            results.append(await _post(url, "fail", extra=[("Authorization", f"Bearer {token}")]))
            results.append(
                await _post(url, "listen-fail", extra=[("Authorization", f"Bearer {token}")])
            )

    assert [result.status for result in results] == [401, 401, 500, 500, 200, 200]
    for result in results:
        assert TOKEN not in result.body.decode()
        assert all(TOKEN not in value for _, value in result.headers.items)

    assert TOKEN not in caplog.text


# --- FR-114, FR-138 acceptance 5: serving check ---


@pytest.mark.asyncio
async def test_endpoint_without_serving_state_is_unavailable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    dispatcher = Dispatcher()
    async with _mounted(_endpoint(dispatcher, identity=uuid4())) as url:
        result = await _post(url, "server/discover")

    assert result.status == 503
    assert result.body == b""
    assert any(
        record.levelno == logging.ERROR and SERVER in record.getMessage()
        for record in caplog.records
    )
    assert dispatcher.requests == []


@pytest.mark.asyncio
async def test_shadowed_endpoint_is_unavailable_and_the_serving_one_serves(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    shadowed, serving = Dispatcher(), Dispatcher()
    serving_identity = uuid4()
    first = MCPEndpoint(
        server_info=MCPImplementation(name="a", version="1"),
        identity=uuid4(),
        dispatch=shadowed,
        authorization=None,
        allowed_hosts=("127.0.0.1",),
        allowed_origins=(),
        message_limit=1024,
        observability=None,
    )
    second = MCPEndpoint(
        server_info=MCPImplementation(name="b", version="1"),
        identity=serving_identity,
        dispatch=serving,
        authorization=None,
        allowed_hosts=("127.0.0.1",),
        allowed_origins=(),
        message_limit=1024,
        observability=None,
    )
    async with serve(
        application(
            ServerContext(_serving(serving_identity)),
            routes=[Route("/a", endpoint=first), Route("/b", endpoint=second)],
        ),
        lifespan="on",
    ) as url:
        a = await _post(url + "/a", "server/discover")
        b = await _post(url + "/b", "server/discover")

    assert a.status == 503
    assert b.status == 200
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("MCP server a " in message for message in errors)
    assert not any("MCP server b " in message for message in errors)


@pytest.mark.asyncio
async def test_authorization_comes_before_the_serving_check() -> None:
    dispatcher = Dispatcher()
    endpoint = _endpoint(dispatcher, identity=uuid4(), authorization=_authorization())
    async with _mounted(endpoint, _serving(uuid4())) as url:
        wrong = await _post(url, "server/discover", extra=[("Authorization", "Bearer t2")])
        right = await _post(url, "server/discover", extra=[("Authorization", "Bearer t1")])

    assert wrong.status == 401
    assert right.status == 503


# --- FR-134: path-independent endpoint ---


def test_endpoint_is_neither_function_nor_method() -> None:
    endpoint = _endpoint(Dispatcher(), identity=uuid4())

    assert not inspect.isfunction(endpoint)
    assert not inspect.ismethod(endpoint)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp", "/deep/path"])
async def test_routed_endpoint_answers_post_without_redirect(path: str) -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    endpoint = _endpoint(dispatcher, identity=identity)
    async with _mounted(endpoint, _serving(identity), path=path) as url:
        post = await _post(url, "server/discover")
        get = await request("GET", url)

    assert post.status == 200
    assert get.status == 405  # the endpoint's, with its allow header
    assert get.headers.get("allow") == "POST"


@pytest.mark.asyncio
async def test_endpoint_served_directly_answers_any_path() -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    app = _hosted(_endpoint(dispatcher, identity=identity), _serving(identity))
    async with serve(app) as url:
        result = await _post(url + "/anything/at/all", "server/discover")

    assert result.status == 200


@pytest.mark.asyncio
async def test_endpoint_serves_http_only() -> None:
    endpoint = _endpoint(Dispatcher(), identity=uuid4())

    async def receive() -> dict[str, Any]:
        return {"type": "lifespan.startup"}

    async def send(message: Any) -> None:
        raise AssertionError("nothing is sent")

    with pytest.raises(RuntimeError):
        await endpoint({"type": "lifespan"}, receive, send)


# --- FR-137: request scope ---


@pytest.mark.asyncio
async def test_handler_sees_the_request_host_state_and_preset() -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    async with _mounted(
        _endpoint(dispatcher, identity=identity),
        _serving(identity),
        HostState(value="host"),
        presets=(ContextPresets.of("draive.mcp.request", PresetState(value="preset")),),
    ) as url:
        result = await _post(url, "context")

    assert isinstance(result.json, Mapping)
    assert {key: value for key, value in result.json["result"].items() if key != "_meta"} == {
        "resultType": "complete",
        "method": "context",
        "principal": None,
        "host": "host",
        "preset": "preset",
        "serving": str(identity),
        "jobs": True,  # the jobs runtime of the host
    }


@pytest.mark.asyncio
async def test_handler_records_through_the_host_without_server_observability() -> None:
    host = Recorder()
    identity = uuid4()
    async with _mounted(
        _endpoint(Dispatcher(), identity=identity),
        _serving(identity),
        observability=host.observability(),
    ) as url:
        await _post(url, "log")

    assert "tool log record" in host.text()
    assert [name for event, name, _ in host.scopes if event == "enter"][1:] == [
        "draive.mcp.request"
    ]


# --- FR-174: observability scope ---


@pytest.mark.asyncio
async def test_server_observability_records_the_endpoint_scope() -> None:
    host, server = Recorder(), Recorder()
    identity = uuid4()
    endpoint = _endpoint(Dispatcher(), identity=identity, observability=server.observability())
    async with _mounted(
        endpoint,
        _serving(identity),
        HostState(value="host"),
        observability=host.observability(),
        presets=(ContextPresets.of("draive.mcp.endpoint", PresetState(value="preset")),),
    ) as url:
        logged = await _post(url, "log")
        context = await _post(url, "context")

    assert logged.status == 200
    assert "tool log record" in server.text()
    assert "tool log record" not in host.text()
    assert (
        host.scopes
        == [
            ("enter", "POST /mcp", "server"),
            ("exit", "POST /mcp", "server"),
        ]
        * 2
    )
    assert [scope for scope in server.scopes if scope[2] == "server"] == [
        ("enter", "draive.mcp.endpoint", "server"),
        ("exit", "draive.mcp.endpoint", "server"),
    ] * 2
    assert isinstance(context.json, Mapping)
    assert context.json["result"]["host"] == "host"
    assert context.json["result"]["preset"] == "preset"


@pytest.mark.asyncio
async def test_authorization_failure_records_through_the_server_observability() -> None:
    host, server = Recorder(), Recorder()
    identity = uuid4()
    endpoint = _endpoint(
        Dispatcher(),
        identity=identity,
        authorization=_authorization(),
        observability=server.observability(),
    )
    async with _mounted(endpoint, _serving(identity), observability=host.observability()) as url:
        result = await _post(url, "server/discover", extra=[("Authorization", "Bearer raise")])

    assert result.status == 500
    assert any(
        level == ObservabilityLevel.ERROR and "RuntimeError" in message
        for level, message in server.logs
    )
    assert "RuntimeError" not in host.text()
    assert TOKEN not in server.text() + host.text()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (
            [("traceparent", "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01")],
            ("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01", None),
        ),
        ([], (None, None)),
    ],
)
async def test_observability_preparing_gets_the_trace_context(
    headers: list[tuple[str, str]],
    expected: tuple[str | None, str | None],
) -> None:
    calls: list[tuple[str | None, str | None]] = []
    recorder = Recorder()

    def preparing(*, traceparent: str | None, tracestate: str | None) -> Observability:
        calls.append((traceparent, tracestate))
        return recorder.observability()

    identity = uuid4()
    endpoint = _endpoint(Dispatcher(), identity=identity, observability=preparing)
    async with _mounted(endpoint, _serving(identity)) as url:
        result = await _post(url, "log", extra=headers)

    assert result.status == 200
    assert calls == [expected]
    assert "tool log record" in recorder.text()


@contextmanager
def _logger_handler(name: str) -> Iterator[list[logging.LogRecord]]:
    records: list[logging.LogRecord] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger(name)
    handler = Handler(level=logging.DEBUG)
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield records

    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@pytest.mark.asyncio
async def test_logger_observability_receives_the_records() -> None:
    identity = uuid4()
    with _logger_handler("mcp-test") as records:
        endpoint = _endpoint(
            Dispatcher(),
            identity=identity,
            observability=logging.getLogger("mcp-test"),
        )
        async with _mounted(endpoint, _serving(identity)) as url:
            await _post(url, "log")

    assert any("tool log record" in record.getMessage() for record in records)


# --- FR-22: cancellation on disconnect ---


@pytest.mark.asyncio
@pytest.mark.parametrize("mounted", [False, True], ids=["direct", "context-middleware"])
@pytest.mark.parametrize("method", ["sleep", "listen-hang"])
async def test_disconnect_cancels_the_handler(mounted: bool, method: str) -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    endpoint = _endpoint(dispatcher, identity=identity)
    inner: ASGIApp = (
        application(
            ServerContext(_serving(identity)),
            routes=[Route("/mcp", endpoint=endpoint)],
        )
        if mounted
        else _hosted(endpoint, _serving(identity))
    )
    calls: list[asyncio.Task[Any]] = []

    async def tracked(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            current = asyncio.current_task()
            assert current is not None
            calls.append(current)

        await inner(scope, receive, send)

    loop = asyncio.get_running_loop()
    async with serve(tracked, lifespan="on" if mounted else "off") as url:
        client = asyncio.create_task(
            send_and_disconnect(
                url,
                path="/mcp",
                headers=dict(_headers(method)),
                body=json.dumps(_body(method)).encode(),
                read_at_least=1_000_000,  # never reached: the connection is dropped by cancelling
            )
        )
        await asyncio.wait_for(dispatcher.started.wait(), 5)
        client.cancel()  # aborts the connection
        with pytest.raises(asyncio.CancelledError):
            await client

        disconnected_at = loop.time()
        await asyncio.wait_for(dispatcher.cancelled.wait(), 5)
        assert dispatcher.cancelled_at is not None
        assert dispatcher.cancelled_at - disconnected_at < 0.5
        # the ASGI call returns once its tasks are joined
        [call] = calls
        await asyncio.wait_for(asyncio.shield(call), 2)

    if method == "listen-hang":
        assert dispatcher.released.is_set()


@pytest.mark.asyncio
async def test_completed_request_leaves_no_task() -> None:
    dispatcher = Dispatcher()
    identity = uuid4()
    before = asyncio.all_tasks()
    app = _hosted(_endpoint(dispatcher, identity=identity), _serving(identity))
    async with serve(app) as url:
        result = await _post(url, "server/discover")
        async with stream_events(
            "POST",
            url,
            headers=_headers("subscriptions/listen"),
            body=_body("subscriptions/listen"),
        ) as stream:
            events = [event async for event in stream.events]

        await asyncio.sleep(0.05)
        leftover = {
            task
            for task in asyncio.all_tasks() - before
            if "_respond" in repr(task) or "_disconnected" in repr(task)
        }

    assert result.status == 200
    assert len(events) == 3
    assert leftover == set()


# OpenTelemetry claims its providers once per process, so the check runs in a process of its own
_OPENTELEMETRY_SCRIPT = """
import asyncio, json
from uuid import uuid4
from haiway import Observability
from haiway.opentelemetry import OpenTelemetry
from haiway.starlette import ServerContext, application
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.routing import Route
from draive.mcp.extensions import MCPServing
from draive.mcp.http import MCPEndpoint
from draive.mcp.skills.types import MCPServedSkills
from draive.mcp.types import MCPImplementation

exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)
OpenTelemetry.configure(service="test", version="1", environment="test")

def ignored(*args, **kwargs):
    return None

host = Observability(
    trace_identifying=lambda scope: scope.path[0].hex,
    log_recording=ignored,
    metric_recording=ignored,
    event_recording=ignored,
    attributes_recording=ignored,
    scope_entering=lambda scope, /, *, links: scope.path[0].hex,
    scope_exiting=ignored,
)

async def dispatch(request, request_id, serving):
    return {}

async def tools_call(request):
    return {}

def _serving(identity):
    return MCPServing(
        server="s",
        identity=identity,
        principal=None,
        skills=MCPServedSkills(entries=(), directories={}),
        tool=lambda name: None,
        tools_call=tools_call,
    )

async def main():
    identity = uuid4()
    endpoint = MCPEndpoint(
        server_info=MCPImplementation(name="s", version="1"),
        identity=identity,
        dispatch=dispatch,
        authorization=None,
        allowed_hosts=("127.0.0.1",),
        allowed_origins=(),
        message_limit=1024,
        observability=OpenTelemetry.observability,
    )
    context = ServerContext(_serving(identity), observability=host)
    app = application(context, routes=[Route("/mcp", endpoint=endpoint)])
    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    body = {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": meta}}
    messages = [{"type": "http.request", "body": json.dumps(body).encode()}]

    async def receive():
        if messages:
            return messages.pop()
        await asyncio.Event().wait()

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"mcp-method", b"server/discover"),
            (b"traceparent", b"00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"),
        ],
    }
    async with context.lifespan():
        await app(scope, receive, send)

    spans = [
        {
            "name": span.name,
            "trace": format(span.context.trace_id, "032x"),
            "parent": span.parent is not None,
        }
        for span in exporter.get_finished_spans()
    ]
    print(json.dumps({"status": sent[0]["status"], "spans": spans}))

asyncio.run(main())
"""


@pytest.mark.asyncio
async def test_endpoint_scope_does_not_continue_the_remote_trace() -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        _OPENTELEMETRY_SCRIPT,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), 60)
    assert process.returncode == 0, stderr.decode()

    report = json.loads(stdout.decode().splitlines()[-1])
    assert report["status"] == 200
    [endpoint] = [span for span in report["spans"] if span["name"] == "draive.mcp.endpoint"]
    assert endpoint["parent"] is False
    assert endpoint["trace"] != "0af7651916cd43dd8448eb211c80319c"
