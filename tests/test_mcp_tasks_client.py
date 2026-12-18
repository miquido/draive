import asyncio
import inspect
import json
import logging
import math
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from haiway import InMemoryJobsStore, ctx
from haiway.starlette import ServerContext, application
from starlette.routing import Route

import draive
import draive.mcp
from draive.mcp import MCPTasksClient
from draive.mcp.client import MCPClient
from draive.mcp.extensions import MCPExtensionClient
from draive.mcp.tasks import client as client_module
from draive.mcp.tasks.server import _task_run  # pyright: ignore[reportPrivateUsage]
from draive.mcp.tasks.types import MCPTaskCreated, MCPWorkingTask
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_PROTOCOL_VERSION,
    MCPException,
    MCPHTTPError,
    MCPInvalidMessage,
    MCPProtocolError,
    MCPTimeout,
)
from draive.multimodal import MultimodalContent
from draive.tools import Tool, ToolError, tool
from tests._mcp_http import ASGIApp, Message, Receive, Scope, Send, serve
from tests.test_mcp_tasks_server import (
    echo_task,
    failing_task,
    inline_tool,
    job_of,
    ok_task,
    server_name,
    tasks_server,
)

TASKS = "io.modelcontextprotocol/tasks"
STAMP = "2026-12-16T00:00:00+00:00"

# --- recording any MCP app, and a scriptable server for misbehaving answers ---


@dataclass(frozen=True, slots=True)
class Sent:
    method: str
    params: Mapping[str, Any]  # without _meta
    meta: Mapping[str, Any]
    headers: Mapping[str, str]  # names lowercased


class Recorded:
    """Records every JSON-RPC POST before the app it wraps answers it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.requests: list[Sent] = []

    def sent(self, method: str) -> list[Mapping[str, Any]]:
        return [request.params for request in self.requests if request.method == method]

    def methods(self) -> list[str]:
        return [request.method for request in self.requests]

    def headers(self, method: str, name: str) -> list[str | None]:
        return [request.headers.get(name) for request in self.requests if request.method == method]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        body: bytes = b""
        while True:
            message: Message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break

        request: Mapping[str, Any] = json.loads(body)
        params: Mapping[str, Any] = request.get("params", {})
        self.requests.append(
            Sent(
                method=request["method"],
                params={key: value for key, value in params.items() if key != "_meta"},
                meta=params.get("_meta", {}),
                headers={key.decode(): value.decode() for key, value in scope["headers"]},
            )
        )
        replayed: bool = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()

            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)


@dataclass(frozen=True, slots=True)
class Fail:
    """A JSON-RPC error answer."""

    code: int


@dataclass(frozen=True, slots=True)
class Status:
    """An HTTP status without a JSON-RPC answer."""

    status: int


@dataclass(frozen=True, slots=True)
class Hang:
    """No answer, until the client disconnects."""


type Answer = Mapping[str, Any] | Fail | Status | Hang


class Fake:
    """Answers each method from its script, one answer per request, the last repeating; a
    result without ``resultType`` is sent as ``complete``. It declares the tasks extension
    unless ``declaring`` is false."""

    def __init__(
        self,
        scripts: Mapping[str, Sequence[Answer]],
        *,
        declaring: bool = True,
    ) -> None:
        self.scripts = scripts
        self.declaring = declaring
        self.served: dict[str, int] = {}

    def _answer(self, method: str) -> Answer:
        script: Sequence[Answer] = self.scripts.get(method, (Fail(-32601),))
        index: int = self.served.get(method, 0)
        self.served[method] = index + 1
        return script[min(index, len(script) - 1)]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        body: bytes = b""
        while True:
            message: Message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break

        request: Mapping[str, Any] = json.loads(body)
        method: str = request["method"]
        reply: Mapping[str, Any]
        if method == "server/discover":
            reply = {
                "result": {
                    "supportedVersions": [MCP_PROTOCOL_VERSION],
                    "capabilities": {
                        "tools": {},
                        "extensions": {TASKS: {}} if self.declaring else {},
                    },
                }
            }

        else:
            match self._answer(method):
                case Hang():
                    while (await receive())["type"] != "http.disconnect":
                        pass

                    return

                case Status(status=status):
                    await send({"type": "http.response.start", "status": status, "headers": []})
                    await send({"type": "http.response.body", "body": b""})
                    return

                case Fail(code=code):
                    reply = {"error": {"code": code, "message": "Failed"}}

                case result:
                    reply = {"result": {"resultType": "complete", **result}}

        encoded: bytes = json.dumps({"jsonrpc": "2.0", "id": request["id"], **reply}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(encoded)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": encoded})


def task(status: str, task_id: str = "T", **extra: Any) -> dict[str, Any]:
    return {
        "taskId": task_id,
        "status": status,
        "createdAt": STAMP,
        "lastUpdatedAt": STAMP,
        "ttlMs": None,
        **extra,
    }


def completed(text: str = "ok", **extra: Any) -> dict[str, Any]:
    return task(
        "completed",
        result={"content": [{"type": "text", "text": text}], "isError": False},
        **extra,
    )


def listed(
    *names: str,
    output_schema: Mapping[str, Any] | None = None,
    input_schema: Mapping[str, Any] | None = None,
    **extra: Any,
) -> Mapping[str, Any]:
    return {
        "tools": [
            {
                "name": name,
                "inputSchema": {"type": "object"} if input_schema is None else input_schema,
                **({} if output_schema is None else {"outputSchema": output_schema}),
            }
            for name in names
        ],
        **extra,
    }


@asynccontextmanager
async def faked(
    scripts: Mapping[str, Sequence[Answer]],
    *,
    declaring: bool = True,
) -> AsyncGenerator[tuple[str, Recorded]]:
    recorded = Recorded(Fake(scripts, declaring=declaring))
    async with serve(recorded) as url:
        yield f"{url}/mcp", recorded


@asynccontextmanager
async def hosting(
    *tools: Tool,
    poll_interval: float = 0.05,
) -> AsyncGenerator[tuple[str, Recorded, str]]:
    # a real MCPServer with tasks, its name unique to the test (TDS-003 FR-50)
    name: str = server_name()
    server = tasks_server(name, *tools, poll_interval=poll_interval)
    recorded = Recorded(
        application(
            ServerContext(disposables=(server,), jobs_store=InMemoryJobsStore()),
            routes=[Route("/mcp", endpoint=server.endpoint)],
        )
    )
    async with serve(recorded, lifespan="on") as url:
        yield f"{url}/mcp", recorded, name


@asynccontextmanager
async def entered(
    url: str,
    identifier: str = "srv",
    *,
    extensions: Collection[type[MCPExtensionClient]] = (MCPTasksClient,),
) -> AsyncGenerator[MCPClient]:
    client = MCPClient.streamable_http(
        identifier,
        url=url,
        extensions=extensions,
        request_timeout=5.0,
    )
    async with ctx.scope("test"), client:
        yield client


def blocked(release: asyncio.Event) -> Tool:
    @tool(name="blocked", execution="task")
    async def blocked_task() -> str:
        await release.wait()
        return "released"

    return blocked_task


async def failing_after_its_time_limit(
    tasks: MCPTasksClient,
    monkeypatch: pytest.MonkeyPatch,
) -> MCPTaskCreated:
    # the task of a blocked tool fails with -32603 once its try passes the time limit
    monkeypatch.setattr(_task_run, "_time_limit", 0.2)
    created = await tasks.start("blocked", {})
    assert isinstance(created, MCPTaskCreated)
    return created


def text(content: MultimodalContent | MCPTaskCreated) -> str:
    assert isinstance(content, MultimodalContent)
    return content.to_str()


async def called(remote: Tool, **arguments: Any) -> str:
    chunks: list[Any] = [chunk async for chunk in remote.call(**arguments)]
    return MultimodalContent.of(*chunks).to_str()


# --- FR-30: declaration ---


def test_extension_is_declared_with_empty_settings_and_falls_back_to_the_core() -> None:
    extension = MCPTasksClient.__MCP_CLIENT_EXTENSION__

    assert extension.identifier == TASKS
    assert extension.settings == {}
    assert extension.unsupported == "core"
    assert set(extension.result_types) == {"task"}


@pytest.mark.asyncio
async def test_client_with_the_wrapper_declares_the_extension_in_every_request() -> None:
    async with faked({"tasks/get": [task("working")]}) as (url, recorded):
        async with entered(url) as client:
            await MCPTasksClient(client).get("T")

    assert recorded.methods() == ["server/discover", "tasks/get"]
    for request in recorded.requests:
        assert request.meta[MCP_META_CLIENT_CAPABILITIES]["extensions"] == {TASKS: {}}


@pytest.mark.asyncio
async def test_client_stops_declaring_for_a_server_without_the_extension() -> None:
    async with faked({"tasks/get": [task("working")]}, declaring=False) as (url, recorded):
        async with entered(url) as client:
            await MCPTasksClient(client).get("T")

    assert recorded.methods() == ["server/discover", "tasks/get"]
    capabilities = recorded.requests[1].meta[MCP_META_CLIENT_CAPABILITIES]
    assert TASKS not in capabilities.get("extensions", {})


# --- FR-72: the wrapper over a client without the extension ---


@pytest.mark.asyncio
async def test_wrapper_over_a_client_without_the_extension_is_refused_sending_nothing() -> None:
    async with faked({}) as (url, recorded):
        with pytest.raises(ValueError):
            MCPTasksClient(MCPClient.streamable_http(url=url))

        async with entered(url, extensions=()) as client:
            with pytest.raises(ValueError):
                MCPTasksClient(client)

    assert recorded.methods() == ["server/discover"]


def test_wrapper_over_a_client_with_the_extension_is_built() -> None:
    client = MCPClient.streamable_http(url="http://127.0.0.1:9/mcp", extensions=(MCPTasksClient,))

    assert isinstance(MCPTasksClient(client), MCPTasksClient)


# --- FR-31: the handle of a task result ---


@pytest.mark.asyncio
async def test_remote_task_tool_returns_the_handle_without_reading_the_task() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("t")],
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            [remote] = await client.tools_fetch()
            output = await called(remote)

    assert output == (
        "Task T of tool t on MCP server srv is working. Call mcp_task_status with server"
        ' "srv", tool "t" and task_id "T" to read its status and result, or mcp_task_cancel'
        ' with server "srv" and task_id "T" to cancel it.'
    )
    assert recorded.sent("tasks/get") == []


@pytest.mark.asyncio
async def test_remote_task_tool_of_a_real_server_returns_the_handle_of_its_task() -> None:
    async with hosting(ok_task) as (url, recorded, name):
        async with entered(url) as client:
            [remote] = await client.tools_fetch()
            output = await called(remote)

    task_id: str = output.split(" ")[1]
    job_of(name, task_id)  # a task ID the server sealed
    assert output.startswith(f"Task {task_id} of tool ok_task on MCP server srv is working.")
    assert recorded.sent("tasks/get") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        {"resultType": "task", "taskId": "secret-task-id", "status": "working"},
        {**task("unknown", "secret-task-id"), "resultType": "task"},
    ],
    ids=["incomplete", "unknown-status"],
)
async def test_malformed_task_answer_of_a_remote_tool_is_invalid(
    answer: Mapping[str, Any],
) -> None:
    scripts: Mapping[str, Sequence[Answer]] = {"tools/list": [listed("t")], "tools/call": [answer]}
    async with faked(scripts) as (url, _):
        async with entered(url) as client:
            [remote] = await client.tools_fetch()
            with pytest.raises(MCPInvalidMessage) as raised:
                await called(remote)

    assert "secret-task-id" not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.asyncio
async def test_task_answer_to_another_method_is_invalid() -> None:
    async with faked({"x/y": [{**task("working"), "resultType": "task"}]}) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(MCPInvalidMessage):
                await client.request("x/y", {"name": "t"})

    assert recorded.methods() == ["server/discover", "x/y"]


# --- FR-73: start ---


@pytest.mark.asyncio
async def test_start_returns_the_created_task_without_reading_it() -> None:
    async with hosting(ok_task) as (url, recorded, name):
        async with entered(url) as client:
            created = await MCPTasksClient(client).start("ok_task", {})

    assert isinstance(created, MCPTaskCreated)
    assert created.status == "working"
    assert created.poll_interval_ms == 50
    job_of(name, created.task_id)
    assert recorded.methods() == ["server/discover", "tools/list", "tools/call"]


@pytest.mark.asyncio
async def test_start_returns_the_content_of_an_answer_given_at_once() -> None:
    @tool
    async def inline_failing() -> str:
        raise ToolError("bad")

    async with hosting(inline_tool, inline_failing) as (url, _, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            content = await tasks.start("inline_tool", {})
            with pytest.raises(ToolError) as raised:
                await tasks.start("inline_failing", {})

    assert text(content) == "inline"
    assert raised.value.message == "Remote tool inline_failing failed: bad"


@pytest.mark.asyncio
async def test_start_refuses_an_unrecognized_result_type() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("t")],
        "tools/call": [{"resultType": "other"}],
    }
    async with faked(scripts) as (url, _):
        async with entered(url) as client:
            with pytest.raises(MCPInvalidMessage):
                await MCPTasksClient(client).start("t", {})


_REGION: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "region": {"type": "string", "x-mcp-header": "Region"},
        "query": {"type": "string"},
    },
}


@pytest.mark.asyncio
async def test_start_sends_the_headers_of_the_listed_schema_listing_once() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("t", input_schema=_REGION, ttlMs=60_000)],
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            await tasks.start("t", {"region": "eu", "query": "q"})
            await tasks.start("t", {"query": "q"})

    assert recorded.headers("tools/call", "mcp-param-region") == ["eu", None]
    assert recorded.methods() == ["server/discover", "tools/list", "tools/call", "tools/call"]


@pytest.mark.asyncio
async def test_start_lists_again_once_the_listing_expires() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("t", input_schema=_REGION)],  # no ttlMs, never reused
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            await tasks.start("t", {"region": "eu"})
            await tasks.start("t", {"region": "us"})

    assert recorded.methods() == [
        "server/discover",
        "tools/list",
        "tools/call",
        "tools/list",
        "tools/call",
    ]
    assert recorded.headers("tools/call", "mcp-param-region") == ["eu", "us"]


@pytest.mark.asyncio
async def test_start_reuses_the_listing_of_tools_fetch() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("t", input_schema=_REGION, ttlMs=60_000)],
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            await client.tools_fetch()
            await MCPTasksClient(client).start("t", {"region": "eu"})

    assert recorded.methods() == ["server/discover", "tools/list", "tools/call"]
    assert recorded.headers("tools/call", "mcp-param-region") == ["eu"]


@pytest.mark.asyncio
async def test_start_calls_a_tool_not_listed_without_headers() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("t", input_schema=_REGION)],
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            created = await MCPTasksClient(client).start("other", {"region": "eu"})

    assert isinstance(created, MCPTaskCreated)
    assert recorded.methods() == ["server/discover", "tools/list", "tools/call"]
    assert recorded.sent("tools/call") == [{"name": "other", "arguments": {"region": "eu"}}]
    assert recorded.headers("tools/call", "mcp-param-region") == [None]


@pytest.mark.asyncio
async def test_start_calls_a_tool_skipped_by_the_client_without_headers() -> None:
    untranslatable: Mapping[str, Any] = {
        "type": "object",
        "properties": {
            "region": {"type": "string", "x-mcp-header": "Region"},
            "other": {"$ref": "https://example.com/s"},
        },
    }
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [listed("v", input_schema=untranslatable)],
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            created = await MCPTasksClient(client).start("v", {"region": "eu"})

    assert isinstance(created, MCPTaskCreated)
    assert recorded.methods() == ["server/discover", "tools/list", "tools/call"]
    assert recorded.sent("tools/call") == [{"name": "v", "arguments": {"region": "eu"}}]
    assert recorded.headers("tools/call", "mcp-param-region") == [None]


@pytest.mark.asyncio
async def test_start_sends_the_headers_of_the_last_tool_listed_under_a_name() -> None:
    # the last one is used, as the tools a toolbox of the client calls keep the last one
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [
            {
                "tools": [
                    {"name": "t", "inputSchema": _REGION},
                    {"name": "t", "inputSchema": {"type": "object"}},
                ]
            }
        ],
        "tools/call": [{**task("working"), "resultType": "task"}],
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            await MCPTasksClient(client).start("t", {"region": "eu"})

    assert recorded.headers("tools/call", "mcp-param-region") == [None]


@pytest.mark.asyncio
async def test_start_raises_a_listing_failure_calling_nothing() -> None:
    async with faked({"tools/list": [Fail(-32601)]}) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(MCPProtocolError):
                await MCPTasksClient(client).start("t", {})

    assert recorded.methods() == ["server/discover", "tools/list"]


@pytest.mark.asyncio
async def test_concurrent_starts_return_their_own_tasks() -> None:
    async with hosting(echo_task) as (url, _, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            first, second = await asyncio.gather(
                tasks.start("echo_task", {"text": "1"}),
                tasks.start("echo_task", {"text": "2"}),
            )
            assert isinstance(first, MCPTaskCreated)
            assert isinstance(second, MCPTaskCreated)
            outputs = (
                await tasks.wait(first.task_id, "echo_task", timeout=5),
                await tasks.wait(second.task_id, "echo_task", timeout=5),
            )

    assert first.task_id != second.task_id
    assert [output.to_str() for output in outputs] == ["1", "2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ["start", "get", "wait", "cancel"])
async def test_members_of_a_client_not_entered_raise_mcp_exception(member: str) -> None:
    tasks = MCPTasksClient(
        MCPClient.streamable_http(url="http://127.0.0.1:9/mcp", extensions=(MCPTasksClient,))
    )
    with pytest.raises(MCPException):
        async with ctx.scope("test"):
            match member:
                case "start":
                    await tasks.start("t", {})

                case "get":
                    await tasks.get("T")

                case "wait":
                    await tasks.wait("T", "t")

                case _:
                    await tasks.cancel("T")


# --- FR-40: the handle API ---


@pytest.mark.asyncio
async def test_task_is_read_through_a_new_client_of_the_server() -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, _, _):
        async with entered(url) as client:
            created = await MCPTasksClient(client).start("blocked", {})

        assert isinstance(created, MCPTaskCreated)
        async with entered(url, "other") as client:
            read = await MCPTasksClient(client).get(created.task_id)

        release.set()

    assert isinstance(read, MCPWorkingTask)
    assert read.task_id == created.task_id


@pytest.mark.asyncio
async def test_cancel_sends_one_tasks_cancel() -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, recorded, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            created = await tasks.start("blocked", {})
            assert isinstance(created, MCPTaskCreated)
            assert await tasks.cancel(created.task_id) is None
            read = await tasks.get(created.task_id)

        release.set()

    assert recorded.sent("tasks/cancel") == [{"taskId": created.task_id}]
    assert read.status == "cancelled"


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ["get", "cancel"])
async def test_unknown_task_raises_invalid_params(member: str) -> None:
    async with hosting(ok_task) as (url, _, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            with pytest.raises(MCPProtocolError) as raised:
                if member == "get":
                    await tasks.get("T" * 64)

                else:
                    await tasks.cancel("T" * 64)

    assert raised.value.code == -32602


# --- FR-35: input-required tasks ---


@pytest.mark.asyncio
async def test_get_of_an_input_required_task_is_invalid_sending_nothing_further() -> None:
    answer = task(
        "input_required",
        "secret-task-id",
        inputRequests={"r": {"method": "elicitation/create"}},
    )
    async with faked({"tasks/get": [answer]}) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(MCPInvalidMessage) as raised:
                await MCPTasksClient(client).get("secret-task-id")

    assert recorded.methods() == ["server/discover", "tasks/get"]
    assert "secret-task-id" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [task("unknown"), {"status": "working"}, task("completed")],
    ids=["unknown-status", "incomplete", "completed-without-result"],
)
async def test_get_of_a_malformed_task_is_invalid(answer: Mapping[str, Any]) -> None:
    async with faked({"tasks/get": [answer]}) as (url, _):
        async with entered(url) as client:
            with pytest.raises(MCPInvalidMessage):
                await MCPTasksClient(client).get("T")


@pytest.mark.asyncio
async def test_get_ignores_unknown_fields_of_a_task() -> None:
    async with faked({"tasks/get": [task("working", future={"x": 1})]}) as (url, _):
        async with entered(url) as client:
            read = await MCPTasksClient(client).get("T")

    assert isinstance(read, MCPWorkingTask)


# the poll delays the wait asked for, which then return at once


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(client_module, "sleep", record)
    return delays


# --- FR-37: wait bound ---


@pytest.mark.asyncio
async def test_wait_times_out_leaving_the_task_running() -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, recorded, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            created = await tasks.start("blocked", {})
            assert isinstance(created, MCPTaskCreated)
            started: float = asyncio.get_running_loop().time()
            with pytest.raises(MCPTimeout) as raised:
                await tasks.wait(created.task_id, "blocked", timeout=0.3)

            elapsed: float = asyncio.get_running_loop().time() - started
            still = await tasks.get(created.task_id)

        release.set()

    assert raised.value.method == "tasks/get"
    assert raised.value.timeout == 0.3
    # the deadline is a minimum wait; the upper bound only catches a wait that ignores it
    assert 0.3 <= elapsed < 5
    assert still.status == "working"
    assert recorded.sent("tasks/cancel") == []


@pytest.mark.asyncio
async def test_wait_deadline_ends_a_read_in_flight() -> None:
    async with faked({"tasks/get": [Hang()]}) as (url, _):
        async with entered(url) as client:
            # a deadline that leaves the read in flight hangs here, and fails at 5 s
            async with asyncio.timeout(5):
                with pytest.raises(MCPTimeout):
                    await MCPTasksClient(client).wait("T", "t", timeout=0.2)


@pytest.mark.asyncio
async def test_wait_with_an_interval_beyond_any_float_ends_at_the_deadline() -> None:
    async with faked({"tasks/get": [task("working", pollIntervalMs=10**400)]}) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(MCPTimeout):
                await MCPTasksClient(client).wait("T", "t", timeout=0.2)

    assert recorded.methods() == ["server/discover", "tasks/get"]


def test_wait_timeout_defaults_to_an_hour() -> None:
    assert inspect.signature(MCPTasksClient.wait).parameters["timeout"].default == 3600.0


@pytest.mark.asyncio
async def test_cancelling_a_wait_propagates_and_cancels_no_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeping = asyncio.Event()

    async def sleep_forever(delay: float) -> None:
        sleeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(client_module, "sleep", sleep_forever)
    async with faked({"tasks/get": [task("working", pollIntervalMs=10_000)]}) as (url, recorded):
        async with entered(url) as client:
            waiting = asyncio.create_task(MCPTasksClient(client).wait("T", "t"))
            await asyncio.wait_for(sleeping.wait(), 5)  # into the sleep after the first read
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting

    assert recorded.methods() == ["server/discover", "tasks/get"]


# --- FR-38: failed reads ---


@pytest.mark.asyncio
async def test_wait_ends_at_a_read_answered_with_an_http_error() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tasks/get": [task("working", pollIntervalMs=10), Status(503)]
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(MCPHTTPError) as raised:
                await MCPTasksClient(client).wait("T", "t")

    assert raised.value.status == 503
    assert recorded.methods() == ["server/discover", "tasks/get", "tasks/get"]


@pytest.mark.asyncio
async def test_wait_ends_at_a_read_answered_with_a_protocol_error() -> None:
    async with hosting(ok_task) as (url, recorded, _):
        async with entered(url) as client:
            with pytest.raises(MCPProtocolError) as raised:
                await MCPTasksClient(client).wait("T" * 64, "ok_task")

    assert raised.value.code == -32602
    assert recorded.methods() == ["server/discover", "tasks/get"]


# --- FR-39: poll cadence ---


@pytest.mark.asyncio
async def test_wait_polls_at_the_interval_of_the_task(sleeps: list[float]) -> None:
    working = task("working", pollIntervalMs=200)
    async with faked({"tasks/get": [working, working, completed()]}) as (url, recorded):
        async with entered(url) as client:
            await MCPTasksClient(client).wait("T", "t")

    assert recorded.methods() == ["server/discover", "tasks/get", "tasks/get", "tasks/get"]
    assert sleeps == [0.2, 0.2]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"pollIntervalMs": 0}, {"pollIntervalMs": -5}])
async def test_wait_polls_every_second_without_a_usable_interval(
    extra: Mapping[str, Any], sleeps: list[float]
) -> None:
    async with faked({"tasks/get": [task("working", **extra), completed()]}) as (url, recorded):
        async with entered(url) as client:
            await MCPTasksClient(client).wait("T", "t")

    assert recorded.methods() == ["server/discover", "tasks/get", "tasks/get"]
    assert sleeps == [1.0]


# --- FR-62: wait outcomes ---


@pytest.mark.asyncio
async def test_wait_returns_the_output_after_the_second_read() -> None:
    scripts: Mapping[str, Sequence[Answer]] = {
        "tasks/get": [task("working", pollIntervalMs=10), completed("ok")]
    }
    async with faked(scripts) as (url, recorded):
        async with entered(url) as client:
            output = await MCPTasksClient(client).wait("T", "t")

    assert output.to_str() == "ok"
    assert recorded.methods() == ["server/discover", "tasks/get", "tasks/get"]


@pytest.mark.asyncio
async def test_wait_raises_the_error_of_a_failed_task(monkeypatch: pytest.MonkeyPatch) -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, _, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            created = await failing_after_its_time_limit(tasks, monkeypatch)
            with pytest.raises(MCPProtocolError) as raised:
                await tasks.wait(created.task_id, "blocked", timeout=5)

    assert raised.value.code == -32603
    assert str(raised.value) == "Internal error"
    assert raised.value.data is None
    assert raised.value.server == "srv"


@pytest.mark.asyncio
async def test_wait_raises_the_error_with_its_data() -> None:
    failed = task("failed", error={"code": -32000, "message": "Quota", "data": {"left": 0}})
    async with faked({"tasks/get": [failed]}) as (url, _):
        async with entered(url) as client:
            with pytest.raises(MCPProtocolError) as raised:
                await MCPTasksClient(client).wait("T", "t")

    assert (raised.value.code, str(raised.value), raised.value.data) == (
        -32000,
        "Quota",
        {"left": 0},
    )


@pytest.mark.asyncio
async def test_wait_raises_when_the_task_is_cancelled_while_waited_for() -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, recorded, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            created = await tasks.start("blocked", {})
            assert isinstance(created, MCPTaskCreated)
            waiting = asyncio.create_task(tasks.wait(created.task_id, "blocked", timeout=5))
            while not recorded.sent("tasks/get"):
                await asyncio.sleep(0.01)

            await tasks.cancel(created.task_id)
            with pytest.raises(draive.mcp.MCPTaskCancelled) as raised:
                await waiting

        release.set()

    assert created.task_id not in str(raised.value)


@pytest.mark.asyncio
async def test_wait_of_an_input_required_task_is_invalid() -> None:
    answer = task("input_required", inputRequests={"r": {"method": "elicitation/create"}})
    async with faked({"tasks/get": [answer]}) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(MCPInvalidMessage):
                await MCPTasksClient(client).wait("T", "t")

    assert recorded.methods() == ["server/discover", "tasks/get"]


@pytest.mark.asyncio
async def test_wait_converts_an_error_result_into_a_tool_error() -> None:
    async with hosting(failing_task) as (url, _, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            created = await tasks.start("failing_task", {})
            assert isinstance(created, MCPTaskCreated)
            with pytest.raises(ToolError) as raised:
                await tasks.wait(created.task_id, "failing_task", timeout=5)

    assert raised.value.message == "Remote tool failing_task failed: bad"


# --- FR-64: wait arguments ---


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1.0, math.nan, math.inf])
async def test_wait_refuses_a_timeout_out_of_range_sending_nothing(timeout: float) -> None:
    async with faked({"tasks/get": [completed()]}) as (url, recorded):
        async with entered(url) as client:
            with pytest.raises(ValueError):
                await MCPTasksClient(client).wait("T", "t", timeout=timeout)

    assert recorded.methods() == ["server/discover"]


# --- FR-41: no task ID in logs and messages ---


@pytest.mark.asyncio
async def test_client_failures_hold_no_task_id(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    task_id = "secret-task-id"
    scripts: Mapping[str, Sequence[Answer]] = {
        "tasks/get": [task("cancelled", task_id), task("bogus", task_id)],
    }
    raised: list[Exception] = []
    async with faked(scripts) as (url, _):
        async with entered(url) as client:
            tasks = MCPTasksClient(client)
            for _ in range(2):
                try:
                    await tasks.wait(task_id, "t")

                except MCPException as exc:
                    raised.append(exc)

    assert [type(exc).__name__ for exc in raised] == ["MCPTaskCancelled", "MCPInvalidMessage"]
    assert all(task_id not in str(exc) for exc in raised)
    assert task_id not in caplog.text


# --- FR-52: public exports ---

_EXPORTS = (
    "MCPServerTasks",
    "MCPTasksClient",
    "MCPTaskStatus",
    "MCPTaskCreated",
    "MCPTask",
    "MCPWorkingTask",
    "MCPCompletedTask",
    "MCPFailedTask",
    "MCPCancelledTask",
    "MCPTaskCancelled",
)


def test_task_types_are_exported_from_draive_mcp() -> None:
    from draive.mcp import MCPServerTasks, MCPTask, MCPTasksClient

    assert (MCPServerTasks, MCPTask, MCPTasksClient) == (
        draive.mcp.MCPServerTasks,
        draive.mcp.MCPTask,
        draive.mcp.MCPTasksClient,
    )
    assert set(_EXPORTS) <= set(draive.mcp.__all__)
    assert all(hasattr(draive.mcp, name) for name in _EXPORTS)


def test_task_types_are_not_exported_from_draive() -> None:
    from draive import ToolExecution

    assert ToolExecution is draive.ToolExecution
    assert set(_EXPORTS).isdisjoint(draive.__all__)
    assert "ToolExecution" in draive.__all__
