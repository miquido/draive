import inspect
import logging
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from types import TracebackType
from typing import Any

import pytest
from haiway import (
    InMemoryJobsStore,
    JobsStore,
    Observability,
    ObservabilityLevel,
    State,
    ctx,
)
from haiway.starlette import ServerContext, application
from starlette.applications import Starlette
from starlette.routing import Route

from draive.mcp.server import MCPServer
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_PROTOCOL_VERSION,
    MCP_PROTOCOL_VERSION,
)
from draive.tools import tool
from tests._mcp_http import HTTPResult, request, serve


class HostState(State):
    value: str


class Providing:
    """A disposable of the host providing ``HostState``."""

    async def __aenter__(self) -> State:
        return HostState(value="host")

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        pass


@tool
async def reading_host() -> str:
    return ctx.state(HostState).value


@tool
async def logging_tool() -> str:
    ctx.log_info("tool log record")
    return "logged"


class Recorder:
    """A test observability recording log lines and the scopes entered."""

    def __init__(self) -> None:
        self.logs: list[str] = []
        self.entered: list[str] = []

    def observability(self) -> Observability:
        def log_recording(
            scope: Any,
            level: ObservabilityLevel,
            message: str,
            *args: Any,
            exception: BaseException | None,
        ) -> None:
            self.logs.append(message % args if args else message)

        def scope_entering(scope: Any, /, *, links: Any) -> str:
            self.entered.append(scope.name)
            return scope.path[0].hex

        def ignored(*args: Any, **kwargs: Any) -> None:
            pass

        return Observability(
            trace_identifying=lambda scope: scope.path[0].hex,
            log_recording=log_recording,
            metric_recording=ignored,
            event_recording=ignored,
            attributes_recording=ignored,
            scope_entering=scope_entering,
            scope_exiting=ignored,
        )


def _body(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": {
            **params,
            "_meta": {
                MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
                MCP_META_CLIENT_CAPABILITIES: {},
            },
        },
    }


def _headers(method: str, name: str | None = None) -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = [
        ("Content-Type", "application/json"),
        ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
        ("Mcp-Method", method),
    ]
    if name is not None:
        headers.append(("Mcp-Name", name))

    return headers


async def _discover(url: str, *, method: str = "POST") -> HTTPResult:
    return await request(
        method,
        url,
        headers=_headers("server/discover"),
        body=_body("server/discover", {}),
    )


async def _call(url: str, name: str) -> Mapping[str, Any]:
    response = await request(
        "POST",
        url,
        headers=_headers("tools/call", name),
        body=_body("tools/call", {"name": name, "arguments": {}}),
    )
    assert response.status == 200
    assert isinstance(response.json, Mapping)
    message: Mapping[str, Any] = response.json
    result: Mapping[str, Any] = message["result"]
    return result


def _text(result: Mapping[str, Any]) -> str:
    [block] = result["content"]
    text: str = block["text"]
    return text


@asynccontextmanager
async def _mounted(
    *servers: MCPServer,
    context: ServerContext,
    path: str = "/mcp",
) -> AsyncGenerator[str]:
    routes = [
        Route(f"/{index}{path}", endpoint=server.endpoint) for index, server in enumerate(servers)
    ]
    async with serve(application(context, routes=routes), lifespan="on") as url:
        yield url


# --- FR-133: convenience application ---


@pytest.mark.asyncio
async def test_application_enters_its_disposables() -> None:
    server = MCPServer(name="s", tools=[reading_host])
    async with serve(server.asgi(disposables=(Providing(),)), lifespan="on") as url:
        result = await _call(f"{url}/mcp", "reading_host")

    assert _text(result) == "host"


@pytest.mark.asyncio
async def test_application_records_through_the_server_observability() -> None:
    recorder = Recorder()
    server = MCPServer(name="s", tools=[logging_tool], observability=recorder.observability())
    async with serve(server.asgi(), lifespan="on") as url:
        await _call(f"{url}/mcp", "logging_tool")

    assert "tool log record" in recorder.logs


@pytest.mark.asyncio
async def test_application_without_observability_records_to_the_root_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    server = MCPServer(name="s", tools=[logging_tool])
    async with serve(server.asgi(), lifespan="on") as url:
        result = await _call(f"{url}/mcp", "logging_tool")

    assert _text(result) == "logged"
    assert any(
        record.name == "root" and "tool log record" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_application_keeps_its_jobs_on_the_given_store() -> None:
    opened: list[bool] = []
    inner: JobsStore = InMemoryJobsStore()

    @asynccontextmanager
    async def opening() -> AsyncGenerator[Any]:
        opened.append(True)
        async with inner.open() as session:
            yield session

    server = MCPServer(name="s")
    async with serve(server.asgi(jobs_store=JobsStore(opening=opening)), lifespan="on") as url:
        response = await _discover(f"{url}/mcp")

    assert response.status == 200
    assert opened == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/", "/anything", "/deep/path/mcp"])
async def test_application_serves_every_path(path: str) -> None:
    async with serve(MCPServer(name="s").asgi(), lifespan="on") as url:
        response = await _discover(f"{url}{path}")

    assert response.status == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "DELETE", "PATCH"])
async def test_application_answers_other_methods_405(method: str) -> None:
    async with serve(MCPServer(name="s").asgi(), lifespan="on") as url:
        response = await _discover(f"{url}/anything", method=method)

    assert response.status == 405


@pytest.mark.asyncio
async def test_application_enters_as_many_scopes_as_a_mounted_endpoint() -> None:
    own = Recorder()
    server = MCPServer(name="s", tools=[logging_tool], observability=own.observability())
    async with serve(server.asgi(), lifespan="on") as url:
        before = len(own.entered)
        await _call(f"{url}/mcp", "logging_tool")
        through_asgi = own.entered[before:]

    host = Recorder()
    mounted = MCPServer(name="s", tools=[logging_tool])
    context = ServerContext(disposables=(mounted,), observability=host.observability())
    async with _mounted(mounted, context=context) as url:
        before = len(host.entered)
        await _call(f"{url}/0/mcp", "logging_tool")
        through_route = host.entered[before:]

    assert len(through_asgi) == len(through_route)
    assert "draive.mcp.endpoint" not in through_asgi


# --- FR-131, FR-134, FR-137: mounted endpoint ---


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp", "/deep/path"])
async def test_mounted_endpoint_serves_its_route(path: str) -> None:
    server = MCPServer(name="s")
    async with _mounted(server, context=ServerContext(disposables=(server,)), path=path) as url:
        response = await _discover(f"{url}/0{path}")

    assert response.status == 200
    assert response.headers.get("location") is None


def test_endpoint_is_neither_a_function_nor_a_method() -> None:
    endpoint = MCPServer(name="s").endpoint

    assert not inspect.isfunction(endpoint)
    assert not inspect.ismethod(endpoint)


@pytest.mark.asyncio
async def test_mounted_endpoint_tools_read_host_disposables() -> None:
    server = MCPServer(name="s", tools=[reading_host])
    context = ServerContext(disposables=(Providing(), server))
    async with _mounted(server, context=context) as url:
        result = await _call(f"{url}/0/mcp", "reading_host")

    assert _text(result) == "host"


# --- FR-114: endpoint without its serving state ---


@pytest.mark.asyncio
async def test_endpoint_of_a_server_absent_from_its_host_answers_503(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    server = MCPServer(name="absent")
    async with _mounted(server, context=ServerContext()) as url:
        response = await _discover(f"{url}/0/mcp")

    assert response.status == 503
    assert response.body == b""
    assert any(
        record.levelno == logging.ERROR and "absent" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_shadowed_server_answers_503_and_the_later_one_serves(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    first = MCPServer(name="first")
    second = MCPServer(name="second")
    async with _mounted(
        first,
        second,
        context=ServerContext(disposables=(first, second)),
    ) as url:
        shadowed = await _discover(f"{url}/0/mcp")
        serving = await _discover(f"{url}/1/mcp")

    assert shadowed.status == 503
    assert serving.status == 200
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert any("first" in message for message in errors)
    assert not any("second" in message for message in errors)


def test_asgi_application_runs_without_debug() -> None:
    app = MCPServer(name="s").asgi()

    assert isinstance(app, Starlette)
    assert app.debug is False
