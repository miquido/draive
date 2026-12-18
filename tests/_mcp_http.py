import asyncio
import json
import socket
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

import haiway
import httpx2
import uvicorn
from haiway import Missing

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

Headers = Sequence[tuple[str, str]]

_STARTUP_TIMEOUT: float = 5.0
_SHUTDOWN_TIMEOUT: float = 5.0

# --- serving ---


class _LoopbackServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self._stopped = asyncio.Event()

    def stop(self) -> None:
        self.should_exit = True
        self._stopped.set()

    async def main_loop(self) -> None:
        # uvicorn polls should_exit every 100 ms, which would slow down every test
        await self._stopped.wait()

    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


@asynccontextmanager
async def serve(
    app: ASGIApp,
    *,
    lifespan: Literal["on", "off"] = "off",
) -> AsyncIterator[str]:
    """Serve an ASGI app with uvicorn on 127.0.0.1 and an OS-assigned port.

    Parameters
    ----------
    app
        ASGI application to serve.
    lifespan
        Whether uvicorn runs the ASGI lifespan protocol.

    Returns
    -------
    AsyncIterator[str]
        Yields the base URL, e.g. ``http://127.0.0.1:41234``.

    Raises
    ------
    RuntimeError
        When the server does not start.
    """
    sock: socket.socket = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        server = _LoopbackServer(
            uvicorn.Config(
                app,
                log_config=None,
                access_log=False,
                lifespan=lifespan,
                timeout_graceful_shutdown=0,
            )
        )
        task: asyncio.Task[None] = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT):
                while not server.started:
                    if task.done():
                        task.result()  # raises the startup failure
                        raise RuntimeError("Server stopped before it started")
                    await asyncio.sleep(0.001)

            yield f"http://127.0.0.1:{port}"

        finally:
            server.stop()
            try:
                await asyncio.wait_for(task, _SHUTDOWN_TIMEOUT)

            except TimeoutError:
                pass  # wait_for already cancelled the task

            except BaseException:
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                raise
    finally:
        sock.close()


# --- raw HTTP client ---


@dataclass(frozen=True, slots=True)
class HeaderValues:
    items: Headers

    def get_all(self, name: str) -> tuple[str, ...]:
        lowered: str = name.lower()
        return tuple(value for key, value in self.items if key.lower() == lowered)

    def get(self, name: str) -> str | None:
        values: tuple[str, ...] = self.get_all(name)
        return values[0] if values else None


@dataclass(frozen=True, slots=True)
class SSEEvent:
    event: str | None
    data: str
    id: str | None


class _SSEParser:
    def __init__(self) -> None:
        self._event: str | None = None
        self._id: str | None = None
        self._data: list[str] = []

    def feed(self, line: str) -> SSEEvent | None:
        if line == "":
            parsed: SSEEvent | None = (
                SSEEvent(event=self._event, data="\n".join(self._data), id=self._id)
                if self._data
                else None
            )
            self._event = None
            self._id = None
            self._data = []
            return parsed

        if line.startswith(":"):
            return None

        field_name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        match field_name:
            case "data":
                self._data.append(value)
            case "event":
                self._event = value
            case "id":
                self._id = value
            case _:
                pass
        return None


@dataclass(frozen=True, slots=True)
class HTTPResult:
    status: int
    headers: HeaderValues
    body: bytes
    json: object | Missing
    events: tuple[SSEEvent, ...] | Missing


@dataclass(frozen=True, slots=True)
class TimedSSEEvent:
    event: SSEEvent
    received_at: float  # loop.time() at arrival


@dataclass(frozen=True, slots=True)
class SSEStream:
    status: int
    headers: HeaderValues
    events: AsyncIterator[TimedSSEEvent]


def _build_request(
    client: httpx2.AsyncClient,
    method: str,
    url: str,
    headers: Headers,
    body: object | bytes | Missing,
) -> httpx2.Request:
    match body:
        case haiway.Missing:
            return client.build_request(method, url, headers=list(headers))
        case bytes() as content:
            return client.build_request(method, url, headers=list(headers), content=content)
        case payload:
            return client.build_request(method, url, headers=list(headers), json=payload)


async def request(
    method: str,
    url: str,
    *,
    headers: Headers = (),
    body: object | bytes | Missing = Missing,
    timeout: float = 5.0,
) -> HTTPResult:
    """Send one HTTP request without following redirects.

    Parameters
    ----------
    method
        HTTP method.
    url
        Full request URL.
    headers
        Header pairs sent as given (names and duplicates preserved).
    body
        Raw bytes, or any JSON-serializable value sent as JSON; ``Missing`` sends no body.
    timeout
        Overall read/connect timeout in seconds.

    Returns
    -------
    HTTPResult
        Status, headers, body, parsed JSON for application/json and parsed SSE events for
        text/event-stream responses.
    """
    async with httpx2.AsyncClient(follow_redirects=False, timeout=timeout) as client:
        response: httpx2.Response = await client.send(
            _build_request(client, method, url, headers, body)
        )
        response_headers = HeaderValues(tuple(response.headers.multi_items()))
        content_type: str = response_headers.get("content-type") or ""
        parsed_json: object | Missing = (
            response.json() if content_type.startswith("application/json") else Missing
        )
        events: tuple[SSEEvent, ...] | Missing = Missing
        if content_type.startswith("text/event-stream"):
            parser = _SSEParser()
            events = tuple(
                event
                for line in response.text.splitlines()
                if (event := parser.feed(line)) is not None
            )
        return HTTPResult(
            status=response.status_code,
            headers=response_headers,
            body=response.content,
            json=parsed_json,
            events=events,
        )


@asynccontextmanager
async def stream_events(
    method: str,
    url: str,
    *,
    headers: Headers = (),
    body: object | bytes | Missing = Missing,
    timeout: float = 5.0,
) -> AsyncIterator[SSEStream]:
    """Open a streaming request and expose SSE events as they arrive.

    Leaving the context closes the connection, which a test can use to disconnect.

    Parameters
    ----------
    method
        HTTP method.
    url
        Full request URL.
    headers
        Header pairs sent as given.
    body
        Raw bytes, or any JSON-serializable value sent as JSON; ``Missing`` sends no body.
    timeout
        Read/connect timeout in seconds.

    Returns
    -------
    AsyncIterator[SSEStream]
        Yields status, headers and an iterator of events with their arrival times.
    """
    async with httpx2.AsyncClient(follow_redirects=False, timeout=timeout) as client:
        response: httpx2.Response = await client.send(
            _build_request(client, method, url, headers, body),
            stream=True,
        )
        try:

            async def events() -> AsyncIterator[TimedSSEEvent]:
                parser = _SSEParser()
                loop = asyncio.get_running_loop()
                async for line in response.aiter_lines():
                    if (event := parser.feed(line)) is not None:
                        yield TimedSSEEvent(event=event, received_at=loop.time())

            yield SSEStream(
                status=response.status_code,
                headers=HeaderValues(tuple(response.headers.multi_items())),
                events=events(),
            )
        finally:
            await response.aclose()


async def send_and_disconnect(
    url: str,
    *,
    path: str = "/",
    headers: Mapping[str, str] = {},
    body: bytes = b"",
    read_at_least: int | None = None,
) -> bytes:
    """Send a raw HTTP/1.1 POST over TCP, then drop the connection abruptly.

    Parameters
    ----------
    url
        Base URL of the server (only host and port are used).
    path
        Request path.
    headers
        Extra request headers; ``Host`` and ``Content-Length`` are added.
    body
        Request body.
    read_at_least
        When set, read until at least this many response bytes arrived before disconnecting.

    Returns
    -------
    bytes
        Response bytes read before the disconnect (empty when ``read_at_least`` is not set).
    """
    parts = urlsplit(url)
    reader, writer = await asyncio.open_connection(parts.hostname, parts.port)
    received: bytes = b""
    try:
        head: str = "".join(
            f"{name}: {value}\r\n"
            for name, value in {
                "Host": f"{parts.hostname}:{parts.port}",
                "Content-Length": str(len(body)),
                **headers,
            }.items()
        )
        writer.write(f"POST {path} HTTP/1.1\r\n{head}\r\n".encode("latin-1") + body)
        await writer.drain()
        if read_at_least is not None:
            async with asyncio.timeout(5.0):
                while len(received) < read_at_least:
                    chunk: bytes = await reader.read(4096)
                    if not chunk:
                        break
                    received += chunk
        return received
    finally:
        writer.transport.abort()


# --- scriptable fake MCP server ---


@dataclass(frozen=True, slots=True)
class Respond:
    """Complete response; a mapping body is sent as JSON, bytes are sent as they are."""

    status: int = 200
    headers: Headers = ()
    body: Mapping[str, object] | bytes = b""


@dataclass(frozen=True, slots=True)
class SseFrame:
    data: str
    event: str | None = None
    id: str | None = None
    delay: float = 0.0  # seconds to wait before sending this frame


@dataclass(frozen=True, slots=True)
class Sse:
    """Event stream response; ``stay_open`` keeps it open until the client disconnects."""

    frames: Sequence[SseFrame]
    status: int = 200
    headers: Headers = ()
    stay_open: bool = False


@dataclass(frozen=True, slots=True)
class Delay:
    seconds: float
    then: Step


@dataclass(frozen=True, slots=True)
class Hang:
    """Never respond, until the client disconnects."""


@dataclass(frozen=True, slots=True)
class Drop:
    """Send headers promising more than the partial body, then break the connection."""

    partial: bytes = b'{"jsonrpc": "2.0", '


type Step = Respond | Sse | Delay | Hang | Drop


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    method: str
    path: str
    headers: HeaderValues
    body: bytes
    json: object | Missing


def _encode_frame(frame: SseFrame) -> bytes:
    lines: list[str] = []
    if frame.event is not None:
        lines.append(f"event: {frame.event}")
    if frame.id is not None:
        lines.append(f"id: {frame.id}")
    lines.extend(f"data: {line}" for line in frame.data.split("\n"))
    return ("\n".join(lines) + "\n\n").encode()


def _encode_headers(headers: Headers) -> list[tuple[bytes, bytes]]:
    return [(name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers]


@dataclass(eq=False, slots=True)
class FakeMCPServer:
    """ASGI app answering POSTs from scripts keyed by the JSON-RPC ``method`` of the body.

    Each script is a sequence of steps consumed one per request; the last step repeats once
    the sequence is exhausted.
    """

    scripts: Mapping[str, Sequence[Step]] = field(default_factory=dict[str, Sequence[Step]])
    default: Sequence[Step] = (Respond(status=202),)
    disconnected: asyncio.Event = field(default_factory=asyncio.Event)
    _requests: list[RecordedRequest] = field(default_factory=list[RecordedRequest])
    _arrived: asyncio.Condition = field(default_factory=asyncio.Condition)
    _served: dict[str, int] = field(default_factory=dict[str, int])

    @property
    def requests(self) -> tuple[RecordedRequest, ...]:
        return tuple(self._requests)

    async def wait_for_requests(self, count: int, *, timeout: float = 5.0) -> None:
        async with asyncio.timeout(timeout):
            async with self._arrived:
                await self._arrived.wait_for(lambda: len(self._requests) >= count)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        body: bytes = b""
        while True:
            message: Message = await receive()
            if message["type"] == "http.disconnect":
                self.disconnected.set()
                return
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break

        parsed: object | Missing
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = Missing

        async with self._arrived:
            self._requests.append(
                RecordedRequest(
                    method=scope["method"],
                    path=scope["path"],
                    headers=HeaderValues(
                        tuple(
                            (name.decode("latin-1"), value.decode("latin-1"))
                            for name, value in scope["headers"]
                        )
                    ),
                    body=body,
                    json=parsed,
                )
            )
            self._arrived.notify_all()

        rpc_method: str = ""
        match parsed:
            case {"method": str() as name}:
                rpc_method = name
            case _:
                pass
        await self._play(self._next_step(rpc_method), receive, send)

    def _next_step(self, rpc_method: str) -> Step:
        script: Sequence[Step] = self.scripts.get(rpc_method, self.default)
        index: int = self._served.get(rpc_method, 0)
        self._served[rpc_method] = index + 1
        return script[min(index, len(script) - 1)]

    async def _wait_for_disconnect(self, receive: Receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass
        self.disconnected.set()

    async def _play(self, step: Step, receive: Receive, send: Send) -> None:
        match step:
            case Respond(status=status, headers=headers, body=bytes() as raw):
                await send(
                    {
                        "type": "http.response.start",
                        "status": status,
                        "headers": _encode_headers((*headers, ("content-length", str(len(raw))))),
                    }
                )
                await send({"type": "http.response.body", "body": raw})

            case Respond(status=status, headers=headers, body=body):
                await self._play(
                    Respond(
                        status=status,
                        headers=(("content-type", "application/json"), *headers),
                        body=json.dumps(body).encode(),
                    ),
                    receive,
                    send,
                )

            case Sse(frames=frames, status=status, headers=headers, stay_open=stay_open):
                await send(
                    {
                        "type": "http.response.start",
                        "status": status,
                        "headers": _encode_headers(
                            (
                                ("content-type", "text/event-stream"),
                                ("cache-control", "no-cache"),
                                *headers,
                            )
                        ),
                    }
                )
                # flush the headers even when the first frame is delayed
                await send({"type": "http.response.body", "body": b": ok\n\n", "more_body": True})
                for frame in frames:
                    await asyncio.sleep(frame.delay)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": _encode_frame(frame),
                            "more_body": True,
                        }
                    )
                if stay_open:
                    await self._wait_for_disconnect(receive)
                else:
                    await send({"type": "http.response.body", "body": b""})

            case Delay(seconds=seconds, then=then):
                await asyncio.sleep(seconds)
                await self._play(then, receive, send)

            case Hang():
                await self._wait_for_disconnect(receive)

            case Drop(partial=partial):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": _encode_headers(
                            (
                                ("content-type", "application/json"),
                                ("content-length", str(len(partial) + 1000)),
                            )
                        ),
                    }
                )
                await send({"type": "http.response.body", "body": partial, "more_body": True})
                raise ConnectionAbortedError("scripted drop")
