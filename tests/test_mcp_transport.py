import asyncio
import base64
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import pytest
from haiway import (
    BasicValue,
    HTTPBody,
    HTTPHeaders,
    HTTPQueryParams,
    HTTPRequesting,
    HTTPResponse,
    Missing,
    Observability,
    ObservabilityLevel,
    ctx,
)
from haiway.httpx import HTTPXClient

from draive.mcp.http import MCPHTTPTransport, _ServerSentEvents
from draive.mcp.peer import MCPPeer
from draive.mcp.types import (
    MCP_PROTOCOL_VERSION,
    MCPAuthenticationChallenge,
    MCPAuthenticationError,
    MCPAuthenticationRequest,
    MCPClientAuthentication,
    MCPConnectionError,
    MCPException,
    MCPHTTPError,
    MCPIncompatiblePeer,
    MCPInvalidMessage,
    MCPNotificationMessage,
    MCPProtocolError,
    MCPTimeout,
)
from tests._mcp_http import (
    Drop,
    FakeMCPServer,
    Hang,
    Receive,
    Respond,
    Scope,
    Send,
    Sse,
    SseFrame,
    Step,
    serve,
)

SERVER = "transport-test"

# --- helpers ---


def _result(
    request_id: int,
    result: Mapping[str, BasicValue] | None = None,
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {"resultType": "complete"} if result is None else result,
    }


def _error(
    request_id: int | None,
    code: int,
    data: BasicValue | Missing = Missing,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": f"error {code}"}
    if data is not Missing:
        error["data"] = data

    if request_id is None:
        return {"jsonrpc": "2.0", "error": error}

    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _notification(method: str, **params: Any) -> str:
    return json.dumps({"jsonrpc": "2.0", "method": method, "params": params})


_ACKNOWLEDGED: str = _notification(
    "notifications/subscriptions/acknowledged",
    notifications={"toolsListChanged": True},
)


class Recorder:
    """A test observability recording every log, metric and event as text and values."""

    def __init__(self) -> None:
        self.logs: list[tuple[ObservabilityLevel, str]] = []
        self.metrics: list[dict[str, Any]] = []
        self.events: list[str] = []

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

        def metric_recording(scope: Any, level: ObservabilityLevel, **metric: Any) -> None:
            self.metrics.append(metric)

        def event_recording(scope: Any, level: ObservabilityLevel, **event: Any) -> None:
            self.events.append(repr(event))

        def ignored(*args: Any, **kwargs: Any) -> None:
            pass

        return Observability(
            trace_identifying=lambda scope: scope.path[0].hex,
            log_recording=log_recording,
            metric_recording=metric_recording,
            event_recording=event_recording,
            attributes_recording=ignored,
            scope_entering=lambda scope, /, *, links: scope.path[0].hex,
            scope_exiting=ignored,
        )

    def mcp_metrics(self) -> list[dict[str, Any]]:
        return [metric for metric in self.metrics if metric["metric"].startswith("mcp.")]

    def text(self) -> str:
        return "\n".join(
            (
                *(message for _, message in self.logs),
                *(repr(metric) for metric in self.metrics),
                *self.events,
            )
        )


@dataclass(frozen=True, slots=True)
class Call:
    headers: Mapping[str, str]
    body: bytes
    timeout: float | None
    follow_redirects: bool | None


class CountedBody(AsyncGenerator[bytes]):
    """A streamed response body counted open until it is closed."""

    def __init__(self, body: AsyncGenerator[bytes], requesting: Requesting) -> None:
        self._body = body
        self._requesting = requesting
        self._closed = False

    def __aiter__(self) -> CountedBody:
        return self

    async def __anext__(self) -> bytes:
        return await self.asend(None)

    async def asend(self, value: None = None, /) -> bytes:
        return await self._body.asend(value)

    async def athrow(
        self,
        typ: Any,
        val: Any = None,
        tb: TracebackType | None = None,
        /,
    ) -> bytes:
        return await self._body.athrow(typ, val, tb)

    async def aclose(self) -> None:
        gate: asyncio.Event | None = self._requesting.release_gate
        if gate is not None and not self._closed:
            self._requesting.order.append("release start")
            self._requesting.releasing.set()
            await gate.wait()

        await self._body.aclose()
        if not self._closed:
            self._closed = True
            self._requesting.open -= 1
            if gate is not None:
                self._requesting.order.append("release end")


class Requesting:
    """An HTTPRequesting recording the arguments of each call and counting open responses.

    With a ``release_gate``, closing a response waits for the gate, recorded in ``order``.
    """

    def __init__(self, requesting: HTTPRequesting) -> None:
        self._requesting = requesting
        self.calls: list[Call] = []
        self.open: int = 0
        self.opened = asyncio.Event()
        self.release_gate: asyncio.Event | None = None
        self.releasing = asyncio.Event()
        self.order: list[str] = []

    async def __call__(
        self,
        method: str,
        /,
        *,
        url: str,
        query: HTTPQueryParams | None,
        headers: HTTPHeaders | None,
        body: HTTPBody | None,
        timeout: float | None,
        follow_redirects: bool | None,
        stream: bool,
    ) -> HTTPResponse:
        assert isinstance(body, bytes)
        self.calls.append(
            Call(
                headers=dict(headers or {}),
                body=body,
                timeout=timeout,
                follow_redirects=follow_redirects,
            )
        )
        response: HTTPResponse = await self._requesting(
            method,
            url=url,
            query=query,
            headers=headers,
            body=body,
            timeout=timeout,
            follow_redirects=follow_redirects,
            stream=stream,
        )
        if not stream:
            return response

        self.open += 1
        self.opened.set()
        return HTTPResponse(
            status_code=response.status_code,
            headers=response.headers,
            body=CountedBody(response.stream_body(), self),
        )


@dataclass(slots=True)
class Engine:
    peer: MCPPeer
    requesting: Requesting
    recorder: Recorder


@asynccontextmanager
async def engine(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    authentication: MCPClientAuthentication | None = None,
    authentication_retry_limit: int = 1,
    message_limit: int = 1_048_576,
    request_timeout: float = 5.0,
    keep_alive_interval: float = 15.0,
    http: HTTPXClient | None = None,
) -> AsyncIterator[Engine]:
    recorder = Recorder()
    async with (
        ctx.scope("test", observability=recorder.observability()),
        http or HTTPXClient() as client,
    ):
        requesting = Requesting(client.requesting)
        peer = MCPPeer(
            server=SERVER,
            transport=MCPHTTPTransport(
                server=SERVER,
                url=url,
                headers=headers or {},
                authentication=authentication,
                authentication_retry_limit=authentication_retry_limit,
                message_limit=message_limit,
                requesting=requesting,
            ),
            request_timeout=request_timeout,
            keep_alive_interval=keep_alive_interval,
        )
        try:
            yield Engine(peer=peer, requesting=requesting, recorder=recorder)

        finally:
            await peer.close()


@asynccontextmanager
async def served(
    *steps: tuple[str, Sequence[Step]],
    default: Sequence[Step] = (Respond(status=202),),
    **settings: Any,
) -> AsyncIterator[tuple[Engine, FakeMCPServer]]:
    server = FakeMCPServer(scripts=dict(steps), default=default)
    async with serve(server) as url, engine(f"{url}/mcp", **settings) as running:
        yield running, server


@dataclass(eq=False, slots=True)
class Echo:
    """Answers each request with its own ID after the delay of its params name."""

    delays: Mapping[str, float]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        body: bytes = b""
        while True:
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break

        request: dict[str, Any] = json.loads(body)
        await asyncio.sleep(self.delays.get(request["params"].get("name", ""), 0.0))
        payload: str = json.dumps(_result(request["id"], {"name": request["params"]["name"]}))
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": payload.encode()})


@dataclass(eq=False, slots=True)
class Trickling:
    """Answers with an SSE stream of comment lines, then the given raw frames."""

    interval: float
    duration: float | None  # None: comments until the client leaves
    then: Sequence[str] = ()
    disconnected: asyncio.Event = field(default_factory=asyncio.Event)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        while (await receive()).get("more_body", False):
            pass  # the request body is not needed

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )

        async def trickle() -> None:
            loop = asyncio.get_running_loop()
            ends: float | None = None if self.duration is None else loop.time() + self.duration
            while ends is None or loop.time() < ends:
                await send({"type": "http.response.body", "body": b": ping\n", "more_body": True})
                await asyncio.sleep(self.interval)

            for frame in self.then:
                await send(
                    {"type": "http.response.body", "body": frame.encode(), "more_body": True}
                )

            await send({"type": "http.response.body", "body": b""})

        trickling = asyncio.create_task(trickle())
        disconnecting = asyncio.create_task(receive())
        await asyncio.wait((trickling, disconnecting), return_when=asyncio.FIRST_COMPLETED)
        if disconnecting.done():
            self.disconnected.set()

        trickling.cancel()
        disconnecting.cancel()


def _decoded_header(value: str) -> str:
    if value.startswith("=?base64?") and value.endswith("?="):
        return base64.b64decode(value[9:-2]).decode()

    return value


# --- FR-37, FR-24: request headers and body ---


@pytest.mark.asyncio
async def test_request_carries_transport_headers_and_encoded_name() -> None:
    async with served(
        ("tools/call", (Respond(body=_result(1)),)),
        headers={"X-Static": "static", "accept": "text/plain", "MCP-Method": "forged"},
    ) as (running, server):
        await running.peer.request("tools/call", {"name": "Grüße", "arguments": {"a": 1}})

    [recorded] = server.requests
    headers = recorded.headers
    assert headers.get_all("mcp-name") == ("=?base64?R3LDvMOfZQ==?=",)
    assert headers.get_all("mcp-method") == ("tools/call",)
    assert headers.get_all("mcp-protocol-version") == (MCP_PROTOCOL_VERSION,)
    assert headers.get_all("content-type") == ("application/json",)
    assert headers.get_all("accept") == ("application/json, text/event-stream",)
    assert headers.get_all("x-static") == ("static",)
    # the request is sent as given: no progressToken (FR-24), no metadata of the engine
    assert recorded.json == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "Grüße", "arguments": {"a": 1}},
    }


@pytest.mark.asyncio
async def test_resource_read_is_named_by_uri() -> None:
    async with served(("resources/read", (Respond(body=_result(1)),))) as (running, server):
        await running.peer.request("resources/read", {"uri": "file:///a b"})

    assert server.requests[0].headers.get("mcp-name") == "file:///a b"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "name"),
    [
        ("prompts/get", {"name": "greeting"}, "greeting"),
        ("tasks/get", {"taskId": "task-1"}, "task-1"),
        ("tasks/update", {"taskId": "task-1", "inputResponses": {}}, "task-1"),
        ("tasks/cancel", {"taskId": "task-1"}, "task-1"),
        ("tasks/get", {"taskId": "zadanie-ł"}, "=?base64?emFkYW5pZS3Fgg==?="),
        # task IDs come from the server, a header is never built of them unencoded
        ("tasks/get", {"taskId": "a\r\nb"}, "=?base64?YQ0KYg==?="),
        ("tasks/get", {"taskId": " a"}, "=?base64?IGE=?="),
        ("tasks/get", {"taskId": "=?base64?YQ==?="}, "=?base64?PT9iYXNlNjQ/WVE9PT89?="),
    ],
    ids=[
        "prompt",
        "task-get",
        "task-update",
        "task-cancel",
        "task-encoded",
        "task-line-break",
        "task-edge-space",
        "task-encoded-shape",
    ],
)
async def test_prompt_and_task_requests_are_named(
    method: str,
    params: Mapping[str, BasicValue],
    name: str,
) -> None:
    async with served((method, (Respond(body=_result(1)),))) as (running, server):
        await running.peer.request(method, params)

    assert server.requests[0].headers.get_all("mcp-name") == (name,)


@pytest.mark.asyncio
async def test_request_without_named_parameter_has_no_name_header() -> None:
    async with served(("tools/list", (Respond(body=_result(1)),))) as (running, server):
        await running.peer.request("tools/list", {})

    assert server.requests[0].headers.get("mcp-name") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        ("plain value", False),
        ("", False),
        (" leading", True),
        ("trailing ", True),
        ("tab\there", True),
        ("zażółć", True),
        ("=?base64?abc?=", True),
        ("line\nbreak", True),
    ],
)
async def test_additional_header_values_are_encoded(value: str, encoded: bool) -> None:
    async with served(("tools/list", (Respond(body=_result(1)),))) as (running, server):
        await running.peer.request("tools/list", {}, headers={"Mcp-Param-Region": value})

    sent: str | None = server.requests[0].headers.get("mcp-param-region")
    assert sent is not None
    assert sent.startswith("=?base64?") is encoded
    assert _decoded_header(sent) == value


# --- FR-37: responses ---


@pytest.mark.asyncio
async def test_json_response_returns_its_result() -> None:
    async with served(("tools/list", (Respond(body=_result(1, {"tools": []})),))) as (running, _):
        result = await running.peer.request("tools/list", {})

    assert result == {"tools": ()}  # decoded JSON arrays are tuples


@pytest.mark.asyncio
async def test_sse_response_returns_its_result_skipping_the_rest() -> None:
    frames = (
        SseFrame(_notification("notifications/message", level="info", data="x")),
        SseFrame(json.dumps(_result(7, {"other": True}))),  # another ID: skipped
        SseFrame(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"})),  # a request
        SseFrame("", event="message"),  # empty data: no message
        SseFrame(json.dumps({"x": 1}), event="custom"),  # another event type
        SseFrame(json.dumps(_result(1, {"value": "a\nb"})), event="message"),
    )
    async with served(("tools/call", (Sse(frames=frames, stay_open=True),))) as (running, _):
        result = await running.peer.request("tools/call", {"name": "t"})
        assert running.requesting.open == 0

    assert result == {"value": "a\nb"}
    warnings = [message for level, message in running.recorder.logs if level.name == "WARNING"]
    assert warnings == [
        f"MCP client {SERVER} skipped a response to an unknown ID",
        f"MCP client {SERVER} skipped a request of the server",
    ]


@pytest.mark.asyncio
async def test_skipped_messages_are_logged_once_per_response() -> None:
    frames = (
        *(SseFrame(json.dumps(_result(7, {}))) for _ in range(5)),
        *(SseFrame(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"})) for _ in range(5)),
        SseFrame(json.dumps(_result(1, {}))),
    )
    async with served(("tools/call", (Sse(frames=frames),))) as (running, _):
        await running.peer.request("tools/call", {"name": "t"})

    warnings = [message for level, message in running.recorder.logs if level.name == "WARNING"]
    assert warnings == [
        f"MCP client {SERVER} skipped a response to an unknown ID",
        f"MCP client {SERVER} skipped a request of the server",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step",
    [
        Respond(body=_error(1, -32602, {"field": "x"})),
        Respond(body=_error(None, -32602, {"field": "x"})),
        Sse(frames=(SseFrame(json.dumps(_error(1, -32602, {"field": "x"}))),)),
        Respond(status=404, body=_error(1, -32602, {"field": "x"})),
        Respond(status=500, body=_error(1, -32602, {"field": "x"})),
    ],
    ids=["json", "unaddressed", "sse", "404", "500"],
)
async def test_jsonrpc_error_raises_protocol_error(step: Step) -> None:
    async with served(("tools/call", (step,))) as (running, _):
        with pytest.raises(MCPProtocolError) as raised:
            await running.peer.request("tools/call", {"name": "t"})

    assert raised.value.code == -32602
    assert raised.value.data == {"field": "x"}
    assert str(raised.value) == "error -32602"
    assert raised.value.server == SERVER


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "exception"),
    [
        (Respond(body=_result(2)), MCPInvalidMessage),
        (Respond(body=json.loads(_notification("notifications/message"))), MCPInvalidMessage),
        (
            Respond(body=b"{not json", headers=(("content-type", "application/json"),)),
            MCPInvalidMessage,
        ),
        (
            Respond(body=b'{"a": NaN}', headers=(("content-type", "application/json"),)),
            MCPInvalidMessage,
        ),
        (Respond(body=b"text", headers=(("content-type", "text/plain"),)), MCPInvalidMessage),
        (Respond(status=202), MCPInvalidMessage),
        (Sse(frames=(SseFrame("{broken"),)), MCPInvalidMessage),
        (Sse(frames=(SseFrame(_ACKNOWLEDGED),)), MCPConnectionError),
        (Drop(), MCPConnectionError),
        (Respond(status=500), MCPHTTPError),
        (Respond(status=404, body=b"<html>not found</html>"), MCPHTTPError),
        (Respond(status=400, body=_error(5, -32602)), MCPHTTPError),
    ],
    ids=[
        "json-other-id",
        "json-notification",
        "json-malformed",
        "json-nan",
        "content-type",
        "202",
        "sse-malformed",
        "sse-ended",
        "drop",
        "500",
        "404-page",
        "400-other-id",
    ],
)
async def test_broken_responses_fail_the_request(
    step: Step,
    exception: type[MCPException],
) -> None:
    async with served(("tools/call", (step,))) as (running, _):
        with pytest.raises(exception) as raised:
            await running.peer.request("tools/call", {"name": "t"})

        assert running.requesting.open == 0

    assert raised.type is exception
    assert raised.value.server == SERVER


@pytest.mark.asyncio
async def test_unreachable_server_raises_connection_error() -> None:
    async with serve(FakeMCPServer()) as url:
        pass  # nothing listens on the port anymore

    async with engine(f"{url}/mcp") as running:
        with pytest.raises(MCPConnectionError):
            await running.peer.request("server/discover", {})


# --- FR-76: message limit ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step",
    [
        Respond(body=_result(1, {"blob": "x" * 2048})),
        Sse(frames=(SseFrame(json.dumps(_result(1, {"blob": "x" * 2048}))),)),
        Respond(status=500, body=b"x" * 2048),
    ],
    ids=["json", "sse-event", "error-body"],
)
async def test_response_over_message_limit_raises_connection_error(step: Step) -> None:
    async with served(("tools/call", (step,)), message_limit=1024) as (running, _):
        with pytest.raises(MCPConnectionError, match="exceeds the message limit"):
            await running.peer.request("tools/call", {"name": "t"})

        assert running.requesting.open == 0


@pytest.mark.asyncio
async def test_unended_sse_event_over_message_limit_raises_connection_error() -> None:
    app = Trickling(interval=0.05, duration=0.0, then=("data: " + "x" * 2048,))
    async with serve(app) as url, engine(f"{url}/mcp", message_limit=1024) as running:
        with pytest.raises(MCPConnectionError, match="exceeds the message limit"):
            await running.peer.request("tools/call", {"name": "t"})


@pytest.mark.asyncio
async def test_message_limit_bounds_each_event_not_the_stream() -> None:
    # one send, so one chunk holding every event, far more than the limit
    events: str = "".join(
        (
            *(f"data: {_notification('notifications/message', data='x' * 200)}\n\n",) * 20,
            f"data: {json.dumps(_result(1))}\n\n",
        )
    )
    app = Trickling(interval=0.05, duration=0.0, then=(events,))
    async with serve(app) as url, engine(f"{url}/mcp", message_limit=1024) as running:
        assert await running.peer.request("tools/call", {"name": "t"}) == {"resultType": "complete"}


# --- FR-20, FR-21, FR-39: deadline and cancellation ---


@pytest.mark.asyncio
async def test_request_without_response_times_out_and_closes_its_response() -> None:
    async with served(("tools/call", (Hang(),)), request_timeout=0.1) as (running, server):
        loop = asyncio.get_running_loop()
        started: float = loop.time()
        with pytest.raises(MCPTimeout) as raised:
            await running.peer.request("tools/call", {"name": "t"})

        elapsed: float = loop.time() - started
        assert running.requesting.open == 0
        await asyncio.wait_for(server.disconnected.wait(), 1.0)

    assert 0.05 <= elapsed <= 0.15
    assert raised.value.method == "tools/call"
    assert raised.value.timeout == 0.1


@pytest.mark.asyncio
async def test_trickling_sse_response_times_out_on_the_total_deadline() -> None:
    app = Trickling(interval=0.05, duration=None)
    async with serve(app) as url, engine(f"{url}/mcp", request_timeout=0.2) as running:
        loop = asyncio.get_running_loop()
        started: float = loop.time()
        with pytest.raises(MCPTimeout):
            await running.peer.request("tools/call", {"name": "t"})

        elapsed: float = loop.time() - started
        await asyncio.wait_for(app.disconnected.wait(), 1.0)

    assert 0.15 <= elapsed <= 0.25


@pytest.mark.asyncio
async def test_per_call_timeout_overrides_the_default() -> None:
    async with served(("tools/call", (Hang(),)), request_timeout=5.0) as (running, _):
        with pytest.raises(MCPTimeout) as raised:
            await running.peer.request("tools/call", {"name": "t"}, timeout=0.1)

    assert raised.value.timeout == 0.1
    assert [call.timeout for call in running.requesting.calls] == [0.1]


@pytest.mark.asyncio
async def test_timeout_raised_by_the_hook_is_not_the_deadline() -> None:
    async def authorizing(request: MCPAuthenticationRequest) -> Mapping[str, str]:
        raise TimeoutError("hook")

    authentication = MCPClientAuthentication(authorizing=authorizing, rejected=_never)
    async with served(authentication=authentication) as (running, _):
        with pytest.raises(TimeoutError, match="hook"):
            await running.peer.request("tools/list", {})


@pytest.mark.asyncio
async def test_cancelled_caller_closes_the_response_and_sends_nothing() -> None:
    async with served(("tools/call", (Hang(),)), request_timeout=30.0) as (running, server):
        calling = asyncio.create_task(running.peer.request("tools/call", {"name": "t"}))
        await server.wait_for_requests(1)
        calling.cancel()
        with pytest.raises(asyncio.CancelledError):
            # at once, not at the deadline
            await asyncio.wait_for(asyncio.shield(calling), 1.0)

        # released before the cancellation reached the caller
        assert running.requesting.open == 0
        await asyncio.wait_for(server.disconnected.wait(), 1.0)
        assert len(running.requesting.calls) == 1

    assert len(server.requests) == 1


# a response whose stream stays open after its headers
_OPEN: Sse = Sse(frames=(SseFrame(_notification("notifications/message")),), stay_open=True)


async def _cycled() -> None:
    # loop iterations enough for a cancellation to propagate through a few awaits
    for _ in range(20):
        await asyncio.sleep(0)


def _ended(task: asyncio.Task[Any], order: list[str]) -> None:
    task.add_done_callback(lambda _: order.append("ended"))


@pytest.mark.asyncio
async def test_cancelled_again_caller_ends_after_its_response_is_released() -> None:
    async with served(("tools/call", (_OPEN,)), request_timeout=30.0) as (running, _):
        gate = running.requesting.release_gate = asyncio.Event()
        calling = asyncio.create_task(running.peer.request("tools/call", {"name": "t"}))
        _ended(calling, running.requesting.order)
        await asyncio.wait_for(running.requesting.opened.wait(), 5.0)
        calling.cancel()
        await asyncio.wait_for(running.requesting.releasing.wait(), 5.0)
        calling.cancel()  # again, while the response is released
        await _cycled()
        ended_before_release: bool = calling.done()
        gate.set()
        assert not ended_before_release
        with pytest.raises(asyncio.CancelledError):
            await calling

    assert running.requesting.order == ["release start", "release end", "ended"]


@pytest.mark.asyncio
async def test_cancelled_close_returns_after_the_responses_are_released() -> None:
    async with served(("tools/call", (_OPEN,)), request_timeout=30.0) as (running, _):
        gate = running.requesting.release_gate = asyncio.Event()
        calling = asyncio.create_task(running.peer.request("tools/call", {"name": "t"}))
        await asyncio.wait_for(running.requesting.opened.wait(), 5.0)
        closing = asyncio.create_task(running.peer.close())
        _ended(closing, running.requesting.order)
        await asyncio.wait_for(running.requesting.releasing.wait(), 5.0)
        closing.cancel()
        await _cycled()
        ended_before_release: bool = closing.done()
        gate.set()
        assert not ended_before_release
        with pytest.raises(asyncio.CancelledError):
            await closing

        with pytest.raises(MCPConnectionError):
            await calling

    assert running.requesting.order == ["release start", "release end", "ended"]


@pytest.mark.asyncio
async def test_cancelled_again_listener_leaves_after_its_stream_is_released() -> None:
    listen = Sse(frames=(SseFrame(_ACKNOWLEDGED),), stay_open=True)
    async with served(("subscriptions/listen", (listen,))) as (running, _):
        gate = running.requesting.release_gate = asyncio.Event()
        acknowledged = asyncio.Event()

        async def listening() -> None:
            async with running.peer.listen({}) as stream:
                await anext(stream)
                acknowledged.set()
                await asyncio.Event().wait()  # until cancelled

        listener = asyncio.create_task(listening())
        _ended(listener, running.requesting.order)
        await asyncio.wait_for(acknowledged.wait(), 5.0)
        listener.cancel()
        await asyncio.wait_for(running.requesting.releasing.wait(), 5.0)
        listener.cancel()  # again, while the stream is released
        await _cycled()
        ended_before_release: bool = listener.done()
        gate.set()
        assert not ended_before_release
        with pytest.raises(asyncio.CancelledError):
            await listener

    assert running.requesting.order == ["release start", "release end", "ended"]


# --- FR-140: redirects ---


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_redirects", [False, True])
async def test_redirect_is_not_followed(follow_redirects: bool) -> None:
    target = FakeMCPServer(default=(Respond(body=_result(1)),))
    async with serve(target) as target_url:
        async with served(
            (
                "server/discover",
                (Respond(status=307, headers=(("location", f"{target_url}/mcp"),)),),
            ),
            http=HTTPXClient(follow_redirects=follow_redirects),
        ) as (running, _):
            with pytest.raises(MCPHTTPError) as raised:
                await running.peer.request("server/discover", {})

        assert raised.value.status == 307
        assert [call.follow_redirects for call in running.requesting.calls] == [False]
        assert target.requests == ()


# --- FR-89: legacy detection on server/discover ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "exception", "status"),
    [
        (Respond(status=405), MCPIncompatiblePeer, None),
        (Respond(status=404, body=b"<html>not here</html>"), MCPIncompatiblePeer, None),
        (Respond(status=400, body=_error(1, -32601)), MCPIncompatiblePeer, None),
        (Respond(status=400, body=_error(None, -32600)), MCPIncompatiblePeer, None),
        (Respond(status=400, body=_error(2, -32022)), MCPIncompatiblePeer, None),
        (Respond(status=400, body=_error(1, -32022)), MCPProtocolError, None),
        (Respond(status=400, body=_error(1, -32020)), MCPProtocolError, None),
        (Respond(status=400, body=_error(1, -32021)), MCPProtocolError, None),
        (Respond(status=400, body=_error(None, -32602)), MCPProtocolError, None),
        (Respond(status=429, body=_error(1, -32022)), MCPHTTPError, 429),
        (Respond(status=413, body=_error(None, -32600)), MCPHTTPError, 413),
        (Respond(status=401), MCPHTTPError, 401),
        (Respond(status=403), MCPHTTPError, 403),
        (Respond(status=500), MCPHTTPError, 500),
        (Respond(status=503, body=_error(1, -32603)), MCPProtocolError, None),
    ],
    ids=[
        "405-empty",
        "404-page",
        "400-method-not-found",
        "400-unaddressed-invalid-request",
        "400-modern-code-other-id",
        "400-unsupported-version",
        "400-header-mismatch",
        "400-missing-capability",
        "400-invalid-params",
        "429-jsonrpc-body",
        "413-jsonrpc-body",
        "401-without-hook",
        "403-without-hook",
        "500-empty",
        "503-jsonrpc-body",
    ],
)
async def test_discovery_answers_are_classified(
    step: Step,
    exception: type[MCPException],
    status: int | None,
) -> None:
    async with served(("server/discover", (step,))) as (running, _):
        with pytest.raises(exception) as raised:
            await running.peer.request("server/discover", {})

    assert raised.type is exception
    match raised.value:
        case MCPIncompatiblePeer() as incompatible:
            assert incompatible.supported == ()

        case MCPHTTPError() as failed:
            assert failed.status == status

        case _:
            pass


@pytest.mark.asyncio
async def test_legacy_answer_to_another_method_is_no_incompatibility() -> None:
    async with served(("tools/list", (Respond(status=405),))) as (running, _):
        with pytest.raises(MCPHTTPError) as raised:
            await running.peer.request("tools/list", {})

    assert raised.value.status == 405


# --- FR-122, FR-123: authentication ---


@dataclass(eq=False, slots=True)
class Hook:
    retry: bool = True
    authorized: list[MCPAuthenticationRequest] = field(default_factory=list)
    challenges: list[MCPAuthenticationChallenge] = field(default_factory=list)

    async def authorizing(self, request: MCPAuthenticationRequest) -> Mapping[str, str]:
        self.authorized.append(request)
        return {"Authorization": f"Bearer t{len(self.authorized)}"}

    async def rejected(self, challenge: MCPAuthenticationChallenge) -> bool:
        self.challenges.append(challenge)
        return self.retry

    def authentication(self) -> MCPClientAuthentication:
        return MCPClientAuthentication(authorizing=self.authorizing, rejected=self.rejected)


async def _never(challenge: MCPAuthenticationChallenge) -> bool:
    return False


@dataclass(eq=False, slots=True)
class SlowHook:
    delay: float
    calls: int = 0

    async def authorizing(self, request: MCPAuthenticationRequest) -> Mapping[str, str]:
        self.calls += 1
        await asyncio.sleep(self.delay)
        return {"Authorization": "Bearer t"}

    async def rejected(self, challenge: MCPAuthenticationChallenge) -> bool:
        return True

    def authentication(self) -> MCPClientAuthentication:
        return MCPClientAuthentication(authorizing=self.authorizing, rejected=self.rejected)


@pytest.mark.asyncio
async def test_deadline_covers_a_slow_authentication_hook() -> None:
    # the request's clock starts before the hook, which may never hold a request past it (FR-20)
    hook = SlowHook(delay=1.0)
    async with served(authentication=hook.authentication(), request_timeout=0.1) as (
        running,
        server,
    ):
        loop = asyncio.get_running_loop()
        started: float = loop.time()
        with pytest.raises(MCPTimeout):
            await running.peer.request("tools/list", {})

        elapsed: float = loop.time() - started

    assert 0.05 <= elapsed <= 0.5
    assert not server.requests


@pytest.mark.asyncio
async def test_deadline_ends_resends_before_the_retry_limit() -> None:
    hook = SlowHook(delay=0.05)
    async with served(
        ("tools/list", (Respond(status=401),)),
        authentication=hook.authentication(),
        authentication_retry_limit=100,
        request_timeout=0.3,
    ) as (running, server):
        with pytest.raises(MCPTimeout):
            await running.peer.request("tools/list", {})

    assert 1 <= len(server.requests) < 100


@pytest.mark.asyncio
async def test_hook_headers_are_added_to_every_post() -> None:
    hook = Hook()
    async with served(
        ("server/discover", (Respond(body=_result(1)),)),
        ("tools/list", (Respond(body=_result(2)),)),
        authentication=hook.authentication(),
    ) as (running, server):
        await running.peer.request("server/discover", {})
        await running.peer.request("tools/list", {})

    assert [request.method for request in hook.authorized] == ["server/discover", "tools/list"]
    assert all(request.endpoint.endswith("/mcp") for request in hook.authorized)
    assert [recorded.headers.get_all("authorization") for recorded in server.requests] == [
        ("Bearer t1",),
        ("Bearer t2",),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_rejected_request_is_resent_with_the_same_id(status: int) -> None:
    hook = Hook()
    challenges = (
        ("www-authenticate", 'Bearer resource_metadata="u"'),
        ("www-authenticate", 'Basic realm="a, b"'),
    )
    async with served(
        ("tools/list", (Respond(status=status, headers=challenges), Respond(body=_result(1)))),
        ("tools/call", (Respond(body=_result(2)),)),
        authentication=hook.authentication(),
    ) as (running, server):
        assert await running.peer.request("tools/list", {}) == {"resultType": "complete"}
        await running.peer.request("tools/call", {"name": "t"})

    assert [recorded.json["id"] for recorded in server.requests] == [1, 1, 2]
    assert server.requests[0].body == server.requests[1].body
    assert [recorded.headers.get("authorization") for recorded in server.requests] == [
        "Bearer t1",
        "Bearer t2",
        "Bearer t3",
    ]
    [challenge] = hook.challenges
    assert challenge.status == status
    assert challenge.method == "tools/list"
    assert tuple(challenge.challenges) == ('Bearer resource_metadata="u"', 'Basic realm="a, b"')


@pytest.mark.asyncio
async def test_declined_rejection_raises_authentication_error() -> None:
    hook = Hook(retry=False)
    async with served(
        ("tools/list", (Respond(status=401),)),
        authentication=hook.authentication(),
    ) as (running, server):
        with pytest.raises(MCPAuthenticationError) as raised:
            await running.peer.request("tools/list", {})

    assert raised.value.status == 401
    assert len(server.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_limit", [0, 1, 3])
async def test_resends_are_bounded_by_the_retry_limit(retry_limit: int) -> None:
    hook = Hook()
    async with served(
        ("tools/list", (Respond(status=403),)),
        authentication=hook.authentication(),
        authentication_retry_limit=retry_limit,
    ) as (running, server):
        with pytest.raises(MCPAuthenticationError) as raised:
            await running.peer.request("tools/list", {})

    assert raised.value.status == 403
    assert len(server.requests) == 1 + retry_limit
    assert len(hook.challenges) == 1 + retry_limit
    assert {recorded.json["id"] for recorded in server.requests} == {1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "authorization",
        "X-STATIC",
        "Content-Type",
        "accept",
        "Mcp-Method",
        "mcp-name",
        "MCP-Protocol-Version",
        "Mcp-Param-Region",
    ],
)
async def test_hook_header_of_the_client_raises_value_error(name: str) -> None:
    async def authorizing(request: MCPAuthenticationRequest) -> Mapping[str, str]:
        return {name: "y"}

    async with served(
        headers={"Authorization": "x", "x-static": "s"},
        authentication=MCPClientAuthentication(authorizing=authorizing, rejected=_never),
    ) as (running, server):
        with pytest.raises(ValueError, match=name):
            await running.peer.request("tools/list", {})

    assert server.requests == ()


@pytest.mark.asyncio
async def test_hook_exception_propagates_unchanged() -> None:
    async def authorizing(request: MCPAuthenticationRequest) -> Mapping[str, str]:
        raise KeyError("k")

    async with served(
        authentication=MCPClientAuthentication(authorizing=authorizing, rejected=_never),
    ) as (running, server):
        with pytest.raises(KeyError, match="k"):
            await running.peer.request("tools/list", {})

    assert server.requests == ()


@pytest.mark.asyncio
async def test_secrets_stay_out_of_every_output(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def authorizing(request: MCPAuthenticationRequest) -> Mapping[str, str]:
        return {"Authorization": "Bearer s2-secret"}

    async with served(
        ("tools/list", (Respond(status=500),)),
        headers={"X-Key": "s1-secret"},
        authentication=MCPClientAuthentication(authorizing=authorizing, rejected=_never),
    ) as (running, server):
        with pytest.raises(MCPHTTPError) as raised:
            await running.peer.request("tools/list", {})

        outputs: str = "\n".join(
            (
                str(raised.value),
                repr(raised.value),
                repr(running.peer),
                running.recorder.text(),
                caplog.text,
            )
        )

    assert server.requests[0].headers.get("x-key") == "s1-secret"  # it was sent
    assert "s1-secret" not in outputs
    assert "s2-secret" not in outputs


# --- FR-3: request IDs ---


@pytest.mark.asyncio
async def test_ids_count_from_one_per_peer() -> None:
    steps = ("tools/list", tuple(Respond(body=_result(index)) for index in (1, 2, 3)))
    async with served(steps) as (first, server):
        for _ in range(3):
            await first.peer.request("tools/list", {})

    assert [recorded.json["id"] for recorded in server.requests] == [1, 2, 3]

    async with served(steps) as (second, server):
        await second.peer.request("tools/list", {})

    assert server.requests[0].json["id"] == 1


# --- NFR-5: independent responses ---


@pytest.mark.asyncio
async def test_fast_request_returns_before_a_slow_one() -> None:
    async with serve(Echo(delays={"slow": 0.5})) as url, engine(f"{url}/mcp") as running:
        returned: list[str] = []

        async def call(name: str) -> None:
            result = await running.peer.request("tools/call", {"name": name})
            returned.append(str(result["name"]))

        await asyncio.gather(call("slow"), call("fast"))

    assert returned == ["fast", "slow"]


# --- closing ---


@pytest.mark.asyncio
async def test_close_fails_requests_in_flight() -> None:
    async with served(("tools/call", (Hang(),))) as (running, server):
        calling = asyncio.gather(
            running.peer.request("tools/call", {"name": "a"}),
            running.peer.request("tools/call", {"name": "b"}),
            return_exceptions=True,
        )
        await server.wait_for_requests(2)
        await running.peer.close()
        assert running.requesting.open == 0  # released before close returned
        outcomes = await calling
        with pytest.raises(MCPConnectionError):
            await running.peer.request("tools/list", {})

        await asyncio.wait_for(server.disconnected.wait(), 1.0)

    assert [type(outcome) for outcome in outcomes] == [MCPConnectionError, MCPConnectionError]
    assert [metric["attributes"]["mcp.outcome"] for metric in running.recorder.mcp_metrics()] == [
        "failure"
    ] * 6


@pytest.mark.asyncio
async def test_close_of_a_closed_peer_does_nothing() -> None:
    async with served() as (running, _):
        await running.peer.close()
        await running.peer.close()


# --- FR-73: metrics ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("step", "outcome"),
    [
        (Respond(body=_result(1)), "complete"),
        (Respond(body=_error(1, -32602)), "error"),
        (Hang(), "timeout"),
        (Respond(status=500), "failure"),
    ],
)
async def test_requests_are_measured_by_outcome(step: Step, outcome: str) -> None:
    async with served(("tools/call", (step,)), request_timeout=0.1) as (running, _):
        try:
            await running.peer.request("tools/call", {"name": "t"})

        except MCPException:
            pass

    counter, duration = running.recorder.mcp_metrics()
    attributes = {"mcp.method": "tools/call", "mcp.server": SERVER, "mcp.outcome": outcome}
    assert counter == {
        "metric": "mcp.requests",
        "value": 1,
        "unit": "count",
        "kind": "counter",
        "attributes": attributes,
    }
    assert duration["metric"] == "mcp.request.duration"
    assert duration["unit"] == "ms"
    assert duration["kind"] == "histogram"
    assert duration["attributes"] == attributes
    assert duration["value"] > 0


@pytest.mark.asyncio
async def test_cancelled_request_is_measured_as_cancelled() -> None:
    async with served(("tools/call", (Hang(),))) as (running, server):
        calling = asyncio.create_task(running.peer.request("tools/call", {"name": "t"}))
        await server.wait_for_requests(1)
        calling.cancel()
        with pytest.raises(asyncio.CancelledError):
            await calling

    assert [metric["attributes"]["mcp.outcome"] for metric in running.recorder.mcp_metrics()] == [
        "cancelled",
        "cancelled",
    ]


# --- FR-139: HTTP client arguments ---


@pytest.mark.asyncio
async def test_every_post_passes_its_timeout_and_no_redirects() -> None:
    listen = Sse(frames=(SseFrame(_ACKNOWLEDGED), SseFrame(json.dumps(_result(3, {})))))
    async with served(
        ("server/discover", (Respond(body=_result(1)),)),
        ("tools/list", (Respond(body=_result(2)),)),
        ("subscriptions/listen", (listen,)),
        request_timeout=7.0,
        keep_alive_interval=0.1,
    ) as (running, _):
        await running.peer.request("server/discover", {})
        await running.peer.request("tools/list", {})
        async with running.peer.listen({}) as notifications:
            async for _ in notifications:
                pass

    assert [(call.timeout, call.follow_redirects) for call in running.requesting.calls] == [
        (7.0, False),
        (7.0, False),
        (pytest.approx(0.3), False),
    ]


# --- FR-141, FR-142, NFR-6: subscriptions ---


@pytest.mark.asyncio
async def test_listen_ends_with_its_result_without_the_trailing_cancellation() -> None:
    frames = (
        SseFrame(_ACKNOWLEDGED),
        SseFrame(_notification("notifications/tools/list_changed")),
        SseFrame(json.dumps(_result(1, {}))),
        SseFrame(_notification("notifications/cancelled", requestId=1)),
    )
    async with served(("subscriptions/listen", (Sse(frames=frames),))) as (running, server):
        received: list[MCPNotificationMessage] = []
        async with running.peer.listen({"notifications": {"toolsListChanged": True}}) as stream:
            async for notification in stream:
                received.append(notification)

        assert running.requesting.open == 0

    assert [notification.method for notification in received] == [
        "notifications/subscriptions/acknowledged",
        "notifications/tools/list_changed",
    ]
    assert server.requests[0].json == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "subscriptions/listen",
        "params": {"notifications": {"toolsListChanged": True}},
    }
    assert [metric["attributes"]["mcp.outcome"] for metric in running.recorder.mcp_metrics()] == [
        "complete",
        "complete",
    ]


@pytest.mark.asyncio
async def test_leaving_listen_closes_its_stream() -> None:
    listen = Sse(frames=(SseFrame(_ACKNOWLEDGED),), stay_open=True)
    async with served(("subscriptions/listen", (listen,))) as (running, server):
        async with running.peer.listen({}) as stream:
            await anext(stream)

        assert running.requesting.open == 0  # released before the context exited
        await asyncio.wait_for(server.disconnected.wait(), 1.0)

    assert [metric["attributes"]["mcp.outcome"] for metric in running.recorder.mcp_metrics()] == [
        "cancelled",
        "cancelled",
    ]


@pytest.mark.asyncio
async def test_silent_listen_stream_raises_connection_error_after_its_read_timeout() -> None:
    listen = Sse(frames=(SseFrame(_ACKNOWLEDGED),), stay_open=True)
    async with served(
        ("subscriptions/listen", (listen,)),
        keep_alive_interval=0.1,
    ) as (running, server):
        loop = asyncio.get_running_loop()
        async with running.peer.listen({}) as stream:
            await anext(stream)
            acknowledged: float = loop.time()
            with pytest.raises(MCPConnectionError, match="read timeout"):
                await anext(stream)

            elapsed: float = loop.time() - acknowledged

        assert running.requesting.open == 0
        await asyncio.wait_for(server.disconnected.wait(), 1.0)

    assert 0.3 <= elapsed <= 0.4


@pytest.mark.asyncio
async def test_keep_alive_comments_keep_listen_open() -> None:
    app = Trickling(
        interval=0.05,
        duration=1.0,
        then=(f"data: {_ACKNOWLEDGED}\n\n", f"data: {json.dumps(_result(1, {}))}\n\n"),
    )
    async with serve(app) as url, engine(f"{url}/mcp", keep_alive_interval=0.1) as running:
        loop = asyncio.get_running_loop()
        started: float = loop.time()
        async with running.peer.listen({}) as stream:
            received = [notification.method async for notification in stream]

    assert loop.time() - started >= 1.0
    assert received == ["notifications/subscriptions/acknowledged"]


@pytest.mark.asyncio
async def test_listen_error_response_raises_from_the_iteration() -> None:
    async with served(("subscriptions/listen", (Respond(body=_error(1, -32602)),))) as (running, _):
        async with running.peer.listen({}) as stream:
            with pytest.raises(MCPProtocolError):
                await anext(stream)

    assert [metric["attributes"]["mcp.outcome"] for metric in running.recorder.mcp_metrics()] == [
        "error",
        "error",
    ]


@pytest.mark.asyncio
async def test_close_fails_an_open_listen() -> None:
    listen = Sse(frames=(SseFrame(_ACKNOWLEDGED),), stay_open=True)
    async with served(("subscriptions/listen", (listen,))) as (running, server):
        async with running.peer.listen({}) as stream:
            await anext(stream)
            await running.peer.close()
            assert running.requesting.open == 0
            with pytest.raises(MCPConnectionError, match="closed"):
                await anext(stream)

        await asyncio.wait_for(server.disconnected.wait(), 1.0)
        with pytest.raises(MCPConnectionError):
            async with running.peer.listen({}):
                pass


@pytest.mark.asyncio
async def test_listen_delivers_notifications_in_order() -> None:
    frames = tuple(
        SseFrame(_notification("notifications/resources/updated", uri=f"r{index}"))
        for index in range(5)
    )
    async with served(("subscriptions/listen", (Sse(frames=frames, stay_open=True),))) as (
        running,
        _,
    ):
        async with running.peer.listen({}) as stream:
            received = [await anext(stream) for _ in range(5)]

    assert [notification.params for notification in received] == [
        {"uri": f"r{index}"} for index in range(5)
    ]


# --- the SSE parser ---


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 1_000_000])
@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\r"])
def test_sse_parser_reads_events_of_any_chunking(chunk_size: int, line_end: str) -> None:
    stream: bytes = line_end.join(
        (
            ": comment",
            "event: message",
            "data: first",
            "data:second",
            "id: 4",
            "",
            "data",
            "",
            "event: other",
            "data: skipped",
            "",
            "retry: 10",
            "data: last",
            "",
            "data: unfinished",
        )
    ).encode()
    parser = _ServerSentEvents()
    events: list[bytes] = []
    for start in range(0, len(stream), chunk_size):
        events.extend(parser.feed(stream[start : start + chunk_size]))

    assert events == [b"first\nsecond", b"last"]
    assert parser.pending == len(b"unfinished") + len(b"data: ")
