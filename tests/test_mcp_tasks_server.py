import asyncio
import base64
import hmac
import json
import logging
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import (
    BasicValue,
    InMemoryJobsStore,
    JobContentRejected,
    Jobs,
    JobsMissing,
    JobsStore,
    JobSummary,
    Missing,
    Observability,
    Pagination,
    State,
    ctx,
)
from haiway.context.jobs import JobCancel, JobQuery, JobSpawn, JobsStoreSession
from haiway.starlette import ServerContext, application
from starlette.routing import Route

from draive.mcp.extensions import MCPRequest
from draive.mcp.server import MCPServer
from draive.mcp.tasks.server import (
    _MCPTaskArgument,  # pyright: ignore[reportPrivateUsage]
    _task_run,  # pyright: ignore[reportPrivateUsage]
    tasks_extension,
)
from draive.mcp.tasks.types import MCPServerTasks, make_task_id, verify_task_id
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SERVER_INFO,
    MCP_META_SUBSCRIPTION_ID,
    MCP_PROTOCOL_VERSION,
    MCPClientCapabilities,
    MCPServerAuthorization,
)
from draive.tools import Tool, ToolError, tool
from tests._mcp_http import HTTPResult, request, serve, stream_events

TASKS = "io.modelcontextprotocol/tasks"
KEY: bytes = bytes(range(32))
SECRET = "secret-value"


# --- helpers, shared with test_mcp_tasks_job ---


def server_name() -> str:
    # unique to each test (TDS-003 FR-50)
    return f"s-{uuid4().hex[:12]}"


def tasks_server(
    name: str,
    *tools: Tool,
    poll_interval: float = 1.0,
    authorization: MCPServerAuthorization | None = None,
) -> MCPServer:
    return MCPServer(
        name=name,
        tools=tools,
        tasks=MCPServerTasks(key=KEY, poll_interval=poll_interval),
        authorization=authorization,
    )


@asynccontextmanager
async def hosted(
    server: MCPServer,
    *,
    store: JobsStore,
    concurrency: int = 2,
    disposables: Sequence[Any] = (),
    observability: Observability | None = None,
) -> AsyncGenerator[str]:
    context: ServerContext = (
        ServerContext(
            disposables=(*disposables, server),
            jobs_store=store,
            jobs_concurrency_limit=concurrency,
        )
        if observability is None
        else ServerContext(
            disposables=(*disposables, server),
            jobs_store=store,
            jobs_concurrency_limit=concurrency,
            observability=observability,
        )
    )
    app = application(context, routes=[Route("/mcp", endpoint=server.endpoint)])
    async with serve(app, lifespan="on") as url:
        yield f"{url}/mcp"


async def post(
    url: str,
    method: str,
    params: Mapping[str, BasicValue] | None = None,
    *,
    declaring: bool = True,
    token: str | None = None,
) -> HTTPResult:
    arguments: Mapping[str, BasicValue] = params or {}
    headers: list[tuple[str, str]] = [
        ("Content-Type", "application/json"),
        ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
        ("Mcp-Method", method),
    ]
    match method, arguments:  # Mcp-Name of FR-40 and of the tasks extension's routing headers
        case ("tools/call", {"name": str() as name}) | (
            "tasks/get" | "tasks/update" | "tasks/cancel",
            {"taskId": str() as name},
        ):
            headers.append(("Mcp-Name", name))

        case _:
            pass

    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))

    return await request(
        "POST",
        url,
        headers=headers,
        body=message(method, arguments, declaring=declaring),
    )


def message(
    method: str,
    params: Mapping[str, BasicValue],
    *,
    declaring: bool = True,
    request_id: int = 1,
) -> Mapping[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": {
            **params,
            "_meta": {
                MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
                MCP_META_CLIENT_CAPABILITIES: {"extensions": {TASKS: {}}} if declaring else {},
            },
        },
    }


def result_of(response: HTTPResult) -> Mapping[str, Any]:
    assert response.status == 200, response.body
    assert isinstance(response.json, Mapping)
    body: Mapping[str, Any] = response.json
    assert "error" not in body, body
    result: Mapping[str, Any] = body["result"]
    return result


def error_of(response: HTTPResult, *, status: int) -> Mapping[str, Any]:
    assert response.status == status, response.body
    assert isinstance(response.json, Mapping)
    body: Mapping[str, Any] = response.json
    error: Mapping[str, Any] = body["error"]
    return error


async def create(
    url: str,
    tool_name: str,
    arguments: Mapping[str, BasicValue] | None = None,
    *,
    token: str | None = None,
) -> Mapping[str, Any]:
    result = result_of(
        await post(
            url, "tools/call", {"name": tool_name, "arguments": arguments or {}}, token=token
        )
    )
    assert result["resultType"] == "task"
    return result


async def get(url: str, task_id: str, *, token: str | None = None) -> Mapping[str, Any]:
    return result_of(await post(url, "tasks/get", {"taskId": task_id}, token=token))


async def settled(url: str, task_id: str, *, seen: set[str] | None = None) -> Mapping[str, Any]:
    async with asyncio.timeout(10):
        while True:
            task = await get(url, task_id)
            if seen is not None:
                seen.add(task["status"])

            if task["status"] != "working":
                return task

            await asyncio.sleep(0.01)


def store_scope(store: JobsStore) -> AbstractAsyncContextManager[None]:
    # a spawn-only runtime on a store a host shares, to read it or to spawn into it
    return Jobs.scope(store=store, concurrency_limit=0)


async def summaries(store: JobsStore) -> Sequence[JobSummary]:
    async with ctx.scope("test"), store_scope(store):
        return (await Jobs.query(pagination=Pagination.of(limit=1000))).items


def job_of(name: str, task_id: str) -> UUID:
    job: UUID | None = verify_task_id(KEY, server=name, task_id=task_id)
    assert job is not None
    return job


def text_of(result: Mapping[str, Any]) -> str:
    [block] = result["content"]
    text: str = block["text"]
    return text


def wrapped_store(
    store: JobsStore,
    change: Callable[[JobsStoreSession], JobsStoreSession],
) -> JobsStore:
    @asynccontextmanager
    async def opening() -> AsyncGenerator[JobsStoreSession]:
        async with store.open() as session:
            yield change(session)

    return JobsStore(opening=opening)


def argument_of(
    name: str,
    *,
    tool_name: str = "ok_task",
    principal: str | None = None,
) -> _MCPTaskArgument:
    return _MCPTaskArgument(
        server=name,
        request=MCPRequest(
            method="tools/call",
            params={"name": tool_name, "arguments": {}},
            meta={},
            protocol_version=MCP_PROTOCOL_VERSION,
            client_capabilities=MCPClientCapabilities(extensions={TASKS: {}}),
        ),
        principal=principal,
    )


async def spawned(store: JobsStore, argument: _MCPTaskArgument) -> UUID:
    async with ctx.scope("test"), store_scope(store):
        return (await Jobs.spawn(_task_run, argument)).identifier


# --- tools ---


@tool(execution="task")
async def ok_task() -> str:
    return "ok"


@tool(execution="task")
async def echo_task(text: str) -> str:
    return text


@tool
async def inline_tool() -> str:
    return "inline"


@tool(execution="task")
async def failing_task() -> str:
    raise ToolError("bad")


@tool(execution="task")
async def exploding() -> str:
    raise RuntimeError("secret")


@tool(execution="task")
async def request_reading() -> str:
    extensions = ctx.state(MCPRequest).client_capabilities.extensions
    return json.dumps(sorted(extensions) if extensions is not Missing else [])


@tool(execution="task")
async def cancel_checking() -> str:
    return str(await MCPServerTasks.cancel_requested())


class Principal(State):
    user: str


class Other(State):
    user: str


class Unserializable(State):
    call: Callable[[], None]


@tool(execution="task")
async def principal_reading() -> str:
    return ctx.state(Principal).user


def authorization(
    principals: Mapping[str, State],
    principal: type[State] = Principal,
) -> MCPServerAuthorization:
    async def authorizing(token: str) -> State | None:
        return principals.get(token)

    return MCPServerAuthorization(authorizing=authorizing, principal=principal)


# --- FR-1: declaration ---


@pytest.mark.asyncio
async def test_server_with_tasks_declares_the_extension() -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        capabilities = result_of(await post(url, "server/discover"))["capabilities"]

    assert capabilities["extensions"] == {TASKS: {}}


@pytest.mark.asyncio
async def test_server_without_tasks_declares_no_extension() -> None:
    server = MCPServer(name=server_name(), tools=[ok_task])
    async with hosted(server, store=InMemoryJobsStore()) as url:
        capabilities = result_of(await post(url, "server/discover"))["capabilities"]

    assert "extensions" not in capabilities


# --- FR-27, FR-63: configuration ---


def test_short_key_is_refused_without_the_key() -> None:
    key = b"k" * 31
    with pytest.raises(ValueError) as raised:
        MCPServer(name=server_name(), tasks=MCPServerTasks(key=key))

    assert key.decode() not in str(raised.value)


def test_key_of_32_bytes_is_accepted_and_redacted() -> None:
    tasks = MCPServerTasks(key=KEY)
    MCPServer(name=server_name(), tasks=tasks)

    assert "<redacted>" in repr(tasks)
    assert KEY.hex() not in repr(tasks)


@pytest.mark.parametrize("interval", [0.0005, -1.0, float("inf"), float("nan"), 1e306])
def test_poll_interval_out_of_range_is_refused(interval: float) -> None:
    with pytest.raises(ValueError):
        MCPServer(name=server_name(), tasks=MCPServerTasks(key=KEY, poll_interval=interval))


# --- FR-2, FR-3, FR-19, FR-20: task creation ---


@pytest.mark.asyncio
async def test_task_tool_called_by_declaring_client_creates_a_task() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        created = await create(url, "ok_task")
        polled = await get(url, created["taskId"])  # resolves right after (FR-3)

    assert created["status"] == "working"
    assert created["createdAt"] == created["lastUpdatedAt"]
    assert created["ttlMs"] is None
    assert created["pollIntervalMs"] == 1000
    assert "statusMessage" not in created
    assert polled["status"] in ("working", "completed")
    [summary] = await summaries(store)
    assert datetime.fromisoformat(created["createdAt"]) == summary.created
    assert summary.identifier == job_of(name, created["taskId"])


@pytest.mark.asyncio
async def test_task_creation_does_not_wait_for_the_tool() -> None:
    release = asyncio.Event()

    @tool(execution="task")
    async def blocked_task() -> str:
        await release.wait()
        return "released"

    async with hosted(tasks_server(server_name(), blocked_task), store=InMemoryJobsStore()) as url:
        try:
            # a creation that waited for the tool would hang here, and fail at 5 s
            async with asyncio.timeout(5):
                created = await create(url, "blocked_task")

        finally:
            release.set()

    assert created["status"] == "working"


@pytest.mark.asyncio
async def test_inline_tool_of_declaring_client_stores_no_job() -> None:
    store = InMemoryJobsStore()
    async with hosted(tasks_server(server_name(), inline_tool), store=store) as url:
        result = result_of(await post(url, "tools/call", {"name": "inline_tool", "arguments": {}}))

    assert result["resultType"] == "complete"
    assert text_of(result) == "inline"
    assert await summaries(store) == ()


@pytest.mark.asyncio
async def test_unknown_tool_of_declaring_client_stores_no_job() -> None:
    store = InMemoryJobsStore()
    async with hosted(tasks_server(server_name(), ok_task), store=store) as url:
        error = error_of(
            await post(url, "tools/call", {"name": "x", "arguments": {}}),
            status=400,
        )

    assert error["code"] == -32602
    assert error["message"] == "Unknown tool: x"
    assert await summaries(store) == ()


@pytest.mark.asyncio
async def test_poll_interval_is_sent_in_milliseconds() -> None:
    name = server_name()
    async with hosted(
        tasks_server(name, ok_task, poll_interval=2.5), store=InMemoryJobsStore()
    ) as url:
        created = await create(url, "ok_task")
        polled = await settled(url, created["taskId"])

    assert created["pollIntervalMs"] == 2500
    assert polled["pollIntervalMs"] == 2500
    assert polled["ttlMs"] is None


@pytest.mark.asyncio
async def test_smallest_poll_interval_is_one_millisecond() -> None:
    async with hosted(
        tasks_server(server_name(), ok_task, poll_interval=0.001), store=InMemoryJobsStore()
    ) as url:
        created = await create(url, "ok_task")

    assert created["pollIntervalMs"] == 1


# --- FR-4, FR-25: non-declaring clients ---


@pytest.mark.asyncio
async def test_task_tool_of_non_declaring_client_runs_in_the_request() -> None:
    store = InMemoryJobsStore()
    async with hosted(tasks_server(server_name(), ok_task), store=store) as url:
        result = result_of(
            await post(url, "tools/call", {"name": "ok_task", "arguments": {}}, declaring=False)
        )

    assert result["resultType"] == "complete"
    assert text_of(result) == "ok"
    assert await summaries(store) == ()


@pytest.mark.parametrize("method", ["tasks/get", "tasks/update", "tasks/cancel"])
@pytest.mark.asyncio
async def test_task_methods_of_non_declaring_client_miss_the_capability(method: str) -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        error = error_of(await post(url, method, {"taskId": "x"}, declaring=False), status=400)

    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"extensions": {TASKS: {}}}}


@pytest.mark.asyncio
async def test_task_subscription_of_non_declaring_client_misses_the_capability() -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        error = error_of(
            await post(
                url, "subscriptions/listen", {"notifications": {"taskIds": ["T"]}}, declaring=False
            ),
            status=400,
        )

    assert error["code"] == -32021


# --- FR-59: subscriptions of declaring clients ---


@pytest.mark.asyncio
async def test_task_subscription_is_acknowledged_with_nothing_and_ended() -> None:
    release = asyncio.Event()

    @tool(execution="task")
    async def waiting() -> str:
        await release.wait()
        return "done"

    async with hosted(tasks_server(server_name(), waiting), store=InMemoryJobsStore()) as url:
        created = await create(url, "waiting")
        async with stream_events(
            "POST",
            url,
            headers=[
                ("Content-Type", "application/json"),
                ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
                ("Mcp-Method", "subscriptions/listen"),
            ],
            body=message(
                "subscriptions/listen",
                {"notifications": {"taskIds": [created["taskId"]]}},
                request_id=7,
            ),
        ) as stream:
            events = [json.loads(event.event.data) async for event in stream.events]

        release.set()

    tag = {MCP_META_SUBSCRIPTION_ID: 7}
    acknowledged, completed, cancelled = events
    assert acknowledged["method"] == "notifications/subscriptions/acknowledged"
    assert acknowledged["params"] == {"notifications": {}, "_meta": tag}
    assert completed["id"] == 7
    assert cancelled["method"] == "notifications/cancelled"
    assert all(event.get("method") != "notifications/tasks" for event in events)


# --- FR-5: legacy task parameter ---


@pytest.mark.asyncio
async def test_legacy_task_parameter_is_ignored() -> None:
    async with hosted(
        tasks_server(server_name(), ok_task, inline_tool), store=InMemoryJobsStore()
    ) as url:
        inline = result_of(
            await post(
                url, "tools/call", {"name": "inline_tool", "arguments": {}, "task": {"ttl": 1000}}
            )
        )
        task = result_of(
            await post(
                url, "tools/call", {"name": "ok_task", "arguments": {}, "task": {"ttl": 1000}}
            )
        )

    assert inline["resultType"] == "complete"
    assert task["resultType"] == "task"


# --- FR-9, FR-10, FR-12, FR-65: outcomes ---


@pytest.mark.asyncio
async def test_finished_task_is_completed_with_its_result() -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        task = await settled(url, (await create(url, "ok_task"))["taskId"])

    assert task["status"] == "completed"
    assert task["resultType"] == "complete"
    assert task["result"]["content"] == [{"type": "text", "text": "ok"}]
    assert task["result"]["isError"] is False
    assert "statusMessage" not in task


@pytest.mark.asyncio
async def test_tool_error_completes_the_task_with_is_error() -> None:
    async with hosted(tasks_server(server_name(), failing_task), store=InMemoryJobsStore()) as url:
        task = await settled(url, (await create(url, "failing_task"))["taskId"])

    assert task["status"] == "completed"
    assert task["result"]["isError"] is True
    assert task["result"]["content"] == [{"type": "text", "text": "bad"}]


@pytest.mark.asyncio
async def test_arbitrary_tool_failure_completes_the_task_without_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    async with hosted(tasks_server(server_name(), exploding), store=InMemoryJobsStore()) as url:
        task = await settled(url, (await create(url, "exploding"))["taskId"])

    assert task["status"] == "completed"
    assert task["result"]["isError"] is True
    assert task["result"]["content"] == [
        {"type": "text", "text": "Tool exploding call failed with RuntimeError"}
    ]
    assert "statusMessage" not in task
    assert "secret" not in caplog.text


# --- FR-11: request context of a task run ---


@pytest.mark.asyncio
async def test_task_tool_reads_the_request_of_its_call() -> None:
    async with hosted(
        tasks_server(server_name(), request_reading), store=InMemoryJobsStore()
    ) as url:
        task = await settled(url, (await create(url, "request_reading"))["taskId"])

    assert TASKS in json.loads(text_of(task["result"]))


@pytest.mark.asyncio
async def test_task_tool_reads_the_principal_of_its_call() -> None:
    server = tasks_server(
        server_name(),
        principal_reading,
        authorization=authorization({"a": Principal(user="a")}),
    )
    async with hosted(server, store=InMemoryJobsStore()) as url:
        created = await create(url, "principal_reading", token="a")
        async with asyncio.timeout(10):
            while (task := await get(url, created["taskId"], token="a"))["status"] == "working":
                await asyncio.sleep(0.01)

    assert task["status"] == "completed"
    assert text_of(task["result"]) == "a"


# --- FR-8, FR-29: job argument and principal ---


def recording_store(spawns: list[JobSpawn]) -> JobsStore:
    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def recording(spawn: JobSpawn, /) -> UUID:
            spawns.append(spawn)
            return await session.record(spawn)

        return session.updating(recording=recording)

    return wrapped_store(InMemoryJobsStore(), change)


@pytest.mark.asyncio
async def test_job_argument_holds_server_request_and_no_principal() -> None:
    name = server_name()
    spawns: list[JobSpawn] = []
    async with hosted(tasks_server(name, echo_task), store=recording_store(spawns)) as url:
        await create(url, "echo_task", {"text": "hi"})

    [spawn] = spawns
    argument = _MCPTaskArgument.from_json(spawn.argument)
    assert spawn.name == "draive.mcp.tasks"
    assert argument.server == name
    assert argument.principal is None
    assert argument.request.method == "tools/call"
    assert argument.request.params == {"name": "echo_task", "arguments": {"text": "hi"}}
    assert argument.request.client_capabilities.extensions == {TASKS: {}}


@pytest.mark.asyncio
async def test_job_argument_holds_the_principal_text() -> None:
    spawns: list[JobSpawn] = []
    server = tasks_server(
        server_name(), ok_task, authorization=authorization({"a": Principal(user="a")})
    )
    async with hosted(server, store=recording_store(spawns)) as url:
        await create(url, "ok_task", token="a")

    [spawn] = spawns
    assert _MCPTaskArgument.from_json(spawn.argument).principal == '{"user":"a"}'


@pytest.mark.asyncio
async def test_principal_of_another_class_stores_no_job(caplog: pytest.LogCaptureFixture) -> None:
    # refused by the endpoint as an authorization failure before the wrapper runs (TDS-001
    # FR-111), so the client gets HTTP 500 rather than the -32603 TDS-003 FR-29 names
    caplog.set_level(logging.DEBUG)
    store = InMemoryJobsStore()
    server = tasks_server(
        server_name(), ok_task, authorization=authorization({"a": Other(user="a")})
    )
    async with hosted(server, store=store) as url:
        response = await post(url, "tools/call", {"name": "ok_task", "arguments": {}}, token="a")

    assert response.status == 500
    assert await summaries(store) == ()
    assert any(
        record.levelno == logging.ERROR and "Other" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_unserializable_principal_stores_no_job(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    store = InMemoryJobsStore()
    server = tasks_server(
        server_name(),
        ok_task,
        authorization=authorization({"a": Unserializable(call=lambda: None)}, Unserializable),
    )
    async with hosted(server, store=store) as url:
        error = error_of(
            await post(url, "tools/call", {"name": "ok_task", "arguments": {}}, token="a"),
            status=200,
        )

    assert error == {"code": -32603, "message": "Internal error"}
    assert await summaries(store) == ()
    assert any(
        record.levelno == logging.ERROR and "Unserializable" in record.getMessage()
        for record in caplog.records
    )


class Admin(State):
    tenant: str
    admin: bool = True


class Member(State):
    tenant: str


class Membership(State):
    # haiway decodes a union to its first type that fits, Member's JSON fits Admin
    who: Admin | Member


@tool(execution="task")
async def membership_reading() -> str:
    return repr(ctx.state(Membership).who)


@pytest.mark.asyncio
async def test_principal_not_round_tripping_stores_no_job(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    store = InMemoryJobsStore()
    server = tasks_server(
        server_name(),
        membership_reading,
        authorization=authorization(
            {
                "member": Membership(who=Member(tenant="t-secret")),
                "admin": Membership(who=Admin(tenant="t")),
            },
            Membership,
        ),
    )
    async with hosted(server, store=store) as url:
        error = error_of(
            await post(
                url,
                "tools/call",
                {"name": "membership_reading", "arguments": {}},
                token="member",
            ),
            status=200,
        )
        assert await summaries(store) == ()
        # a principal decoding back to itself still gets its task
        created = await create(url, "membership_reading", token="admin")
        async with asyncio.timeout(10):
            while (task := await get(url, created["taskId"], token="admin"))["status"] == "working":
                await asyncio.sleep(0.01)

    assert error == {"code": -32603, "message": "Internal error"}
    assert task["status"] == "completed"
    assert "Admin" in text_of(task["result"])
    assert len(await summaries(store)) == 1
    assert any(
        record.levelno == logging.ERROR and "Membership" in record.getMessage()
        for record in caplog.records
    )
    assert not any("t-secret" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_principal_of_the_configured_class_creates_a_task() -> None:
    server = tasks_server(
        server_name(), ok_task, authorization=authorization({"a": Principal(user="a")})
    )
    async with hosted(server, store=InMemoryJobsStore()) as url:
        created = await create(url, "ok_task", token="a")

    assert created["status"] == "working"


# --- FR-13, FR-14: times and task IDs ---


@pytest.mark.asyncio
async def test_task_times_are_the_job_times_in_utc() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        task = await settled(url, (await create(url, "ok_task"))["taskId"])

    [summary] = await summaries(store)
    assert task["createdAt"].endswith("+00:00")
    assert task["lastUpdatedAt"].endswith("+00:00")
    assert datetime.fromisoformat(task["createdAt"]) == summary.created
    assert datetime.fromisoformat(task["lastUpdatedAt"]) == summary.updated


@pytest.mark.asyncio
async def test_task_id_is_the_sealed_job_id() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        created = await create(url, "ok_task")

    [summary] = await summaries(store)
    job: bytes = summary.identifier.bytes
    tag: bytes = hmac.digest(
        KEY, b"draive.mcp.tasks.id\x00" + name.encode() + b"\x00" + job, "sha256"
    )
    assert created["taskId"] == base64.urlsafe_b64encode(job + tag).decode().rstrip("=")
    assert len(created["taskId"]) == 64


# --- FR-15: task access ---


@pytest.mark.asyncio
async def test_any_authorized_principal_holding_the_task_id_reads_the_task() -> None:
    server = tasks_server(
        server_name(),
        ok_task,
        authorization=authorization({"a": Principal(user="a"), "b": Principal(user="b")}),
    )
    async with hosted(server, store=InMemoryJobsStore()) as url:
        created = await create(url, "ok_task", token="a")
        read = await get(url, created["taskId"], token="b")
        unauthorized = await post(url, "tasks/get", {"taskId": created["taskId"]})

    assert read["taskId"] == created["taskId"]
    assert unauthorized.status == 401


# --- FR-16, FR-17: unknown tasks ---


def _altered(task_id: str) -> str:
    return task_id[:-1] + ("A" if task_id[-1] != "A" else "B")


@pytest.mark.parametrize("method", ["tasks/get", "tasks/update", "tasks/cancel"])
@pytest.mark.parametrize(
    "task_id",
    [
        lambda _: "x",
        _altered,
        lambda _: make_task_id(b"o" * 32, server="unused", job=uuid4()),
        lambda _: None,
    ],
)
@pytest.mark.asyncio
async def test_unreachable_task_is_unknown(
    method: str,
    task_id: Callable[[str], BasicValue],
) -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        created = await create(url, "ok_task")
        presented: BasicValue = task_id(created["taskId"])
        error = error_of(
            await post(url, method, {} if presented is None else {"taskId": presented}),
            status=400,
        )

    assert error == {"code": -32602, "message": "Unknown task"}


@pytest.mark.parametrize("method", ["tasks/get", "tasks/update", "tasks/cancel"])
@pytest.mark.asyncio
async def test_task_id_no_string_is_header_mismatch(method: str) -> None:
    # no Mcp-Name header equals a taskId that is no string, as for the name of tools/call
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        error = error_of(await post(url, method, {"taskId": 7}), status=400)

    assert error == {"code": -32020, "message": "Header mismatch"}


@pytest.mark.parametrize("method", ["tasks/get", "tasks/update", "tasks/cancel"])
@pytest.mark.parametrize("named", [(), (("Mcp-Name", "another-task"),)], ids=["missing", "other"])
@pytest.mark.asyncio
async def test_task_request_not_named_by_its_task_is_header_mismatch(
    method: str,
    named: tuple[tuple[str, str], ...],
) -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        created = await create(url, "ok_task")
        result = await request(
            "POST",
            url,
            headers=[
                ("Content-Type", "application/json"),
                ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
                ("Mcp-Method", method),
                *named,
            ],
            body=message(method, {"taskId": created["taskId"]}),
        )

    assert error_of(result, status=400) == {"code": -32020, "message": "Header mismatch"}


@pytest.mark.asyncio
async def test_task_sealed_under_another_key_is_unknown() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        created = await create(url, "ok_task")
        foreign = make_task_id(b"o" * 32, server=name, job=job_of(name, created["taskId"]))
        error = error_of(await post(url, "tasks/get", {"taskId": foreign}), status=400)

    assert error == {"code": -32602, "message": "Unknown task"}


@pytest.mark.asyncio
async def test_task_of_an_evicted_job_is_unknown() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        created = await create(url, "ok_task")
        await settled(url, created["taskId"])
        async with ctx.scope("test"), store_scope(store):
            for _ in range(256):  # settled after it, so the store drops it
                await Jobs.cancel((await Jobs.spawn(_task_run, argument_of("other"))).identifier)

        error = error_of(await post(url, "tasks/get", {"taskId": created["taskId"]}), status=400)

    assert error == {"code": -32602, "message": "Unknown task"}


@pytest.mark.asyncio
async def test_task_id_of_another_server_name_does_not_cancel_the_job() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    release = asyncio.Event()

    @tool(execution="task")
    async def waiting() -> str:
        await release.wait()
        return "done"

    async with hosted(tasks_server(name, waiting), store=store) as url:
        created = await create(url, "waiting")
        job = job_of(name, created["taskId"])
        foreign = make_task_id(KEY, server="another", job=job)
        error = error_of(await post(url, "tasks/cancel", {"taskId": foreign}), status=400)
        status = (await get(url, created["taskId"]))["status"]
        release.set()

    assert error == {"code": -32602, "message": "Unknown task"}
    assert status == "working"


@pytest.mark.asyncio
async def test_update_of_a_working_task_is_acknowledged_and_changes_nothing() -> None:
    name = server_name()
    release = asyncio.Event()

    @tool(execution="task")
    async def waiting() -> str:
        await release.wait()
        return "done"

    async with hosted(tasks_server(name, waiting), store=InMemoryJobsStore()) as url:
        created = await create(url, "waiting")
        before = await get(url, created["taskId"])
        acknowledged = result_of(
            await post(
                url,
                "tasks/update",
                {"taskId": created["taskId"], "inputResponses": {"k": {"v": 1}}},
            )
        )
        after = await get(url, created["taskId"])
        release.set()

    assert acknowledged == {
        "resultType": "complete",
        "_meta": {MCP_META_SERVER_INFO: {"name": name, "version": ""}},
    }
    assert after["status"] == before["status"] == "working"
    assert after["lastUpdatedAt"] == before["lastUpdatedAt"]


# --- FR-18, FR-28, FR-60: cancellation ---


@pytest.mark.asyncio
async def test_cancelled_working_task_reports_cancelled() -> None:
    release = asyncio.Event()

    @tool(execution="task")
    async def waiting() -> str:
        await release.wait()
        return "done"

    async with hosted(tasks_server(server_name(), waiting), store=InMemoryJobsStore()) as url:
        created = await create(url, "waiting")
        cancelled = result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        task = await get(url, created["taskId"])
        again = result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        release.set()

    assert set(cancelled) == {"resultType", "_meta"}
    assert task["status"] == "cancelled"
    assert "result" not in task
    assert set(again) == {"resultType", "_meta"}


@pytest.mark.asyncio
async def test_cancel_of_a_completed_task_keeps_its_result() -> None:
    async with hosted(tasks_server(server_name(), ok_task), store=InMemoryJobsStore()) as url:
        created = await create(url, "ok_task")
        await settled(url, created["taskId"])
        cancelled = result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        task = await get(url, created["taskId"])

    assert set(cancelled) == {"resultType", "_meta"}
    assert task["status"] == "completed"
    assert text_of(task["result"]) == "ok"


@pytest.mark.asyncio
async def test_cancelled_task_tool_runs_to_its_end() -> None:
    ticks: list[int] = []
    fifth = asyncio.Event()
    last = asyncio.Event()

    @tool(execution="task")
    async def ticking() -> str:
        for tick in range(20):
            await asyncio.sleep(0.01)
            ticks.append(tick)
            if tick == 4:
                fifth.set()

        last.set()
        return "ticked"

    async with hosted(tasks_server(server_name(), ticking), store=InMemoryJobsStore()) as url:
        created = await create(url, "ticking")
        await asyncio.wait_for(fifth.wait(), 5)
        result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        await asyncio.wait_for(last.wait(), 5)
        task = await get(url, created["taskId"])

    assert ticks == list(range(20))
    assert task["status"] == "cancelled"


@pytest.mark.asyncio
async def test_task_tool_reads_its_cancellation_while_it_runs() -> None:
    started = asyncio.Event()
    seen: list[float] = []

    @tool(execution="task")
    async def polling() -> str:
        started.set()
        async with asyncio.timeout(5):
            while not await MCPServerTasks.cancel_requested():
                await asyncio.sleep(0.01)

        seen.append(asyncio.get_running_loop().time())
        return "stopped"

    async with hosted(tasks_server(server_name(), polling), store=InMemoryJobsStore()) as url:
        created = await create(url, "polling")
        await asyncio.wait_for(started.wait(), 5)
        cancelled_at = asyncio.get_running_loop().time()
        result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        async with asyncio.timeout(5):
            while not seen:
                await asyncio.sleep(0.01)

    # the tool polls every 10 ms; the bound only catches a cancellation seen after seconds
    assert seen[0] - cancelled_at < 3


@pytest.mark.asyncio
async def test_cancel_requested_of_a_cancelled_task_is_true() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    answers: list[bool] = []

    @tool(execution="task")
    async def checking() -> str:
        started.set()
        await release.wait()
        answers.append(await MCPServerTasks.cancel_requested())
        return "checked"

    async with hosted(tasks_server(server_name(), checking), store=InMemoryJobsStore()) as url:
        created = await create(url, "checking")
        await asyncio.wait_for(started.wait(), 5)  # cancelled while it runs
        result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        release.set()
        async with asyncio.timeout(5):
            while not answers:
                await asyncio.sleep(0.01)

    assert answers == [True]


@pytest.mark.asyncio
async def test_cancel_requested_without_a_task_is_false() -> None:
    async with hosted(
        tasks_server(server_name(), cancel_checking), store=InMemoryJobsStore()
    ) as url:
        result = result_of(
            await post(
                url, "tools/call", {"name": "cancel_checking", "arguments": {}}, declaring=False
            )
        )

    assert text_of(result) == "False"


@pytest.mark.asyncio
async def test_cancel_requested_of_a_closed_runtime_is_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def closed() -> bool:
        raise JobsMissing("closed")

    monkeypatch.setattr(Jobs, "cancel_requested", staticmethod(closed))
    async with hosted(
        tasks_server(server_name(), cancel_checking), store=InMemoryJobsStore()
    ) as url:
        task = await settled(url, (await create(url, "cancel_checking"))["taskId"])

    assert text_of(task["result"]) == "True"


# --- FR-26: logs ---


@pytest.mark.asyncio
async def test_logs_hold_no_task_id_argument_or_key(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    async with hosted(
        tasks_server(server_name(), echo_task, exploding), store=InMemoryJobsStore()
    ) as url:
        created = await create(url, "echo_task", {"text": SECRET})
        failed = await create(url, "exploding", {})
        await settled(url, created["taskId"])
        await settled(url, failed["taskId"])
        result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))

    for forbidden in (
        created["taskId"],
        failed["taskId"],
        SECRET,
        KEY.hex(),
        base64.b64encode(KEY).decode(),
        base64.urlsafe_b64encode(KEY).decode(),
    ):
        assert forbidden not in caplog.text


# --- FR-55: creation failures ---


@pytest.mark.asyncio
async def test_rejected_argument_creates_no_task(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def recording(spawn: JobSpawn, /) -> UUID:
            raise JobContentRejected("recording")

        return session.updating(recording=recording)

    store = wrapped_store(InMemoryJobsStore(), change)
    async with hosted(tasks_server(server_name(), echo_task), store=store) as url:
        error = error_of(
            await post(url, "tools/call", {"name": "echo_task", "arguments": {"text": SECRET}}),
            status=200,
        )

    assert error == {"code": -32603, "message": "Internal error"}
    assert SECRET not in caplog.text
    assert "JobContentRejected" in caplog.text


@pytest.mark.asyncio
async def test_failing_summary_read_creates_no_task() -> None:
    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def querying(query: JobQuery, /) -> Any:
            raise RuntimeError("query failed")

        return session.updating(querying=querying)

    inner = InMemoryJobsStore()
    store = wrapped_store(inner, change)
    async with hosted(tasks_server(server_name(), ok_task), store=store, concurrency=0) as url:
        error = error_of(
            await post(url, "tools/call", {"name": "ok_task", "arguments": {}}),
            status=200,
        )

    assert error == {"code": -32603, "message": "Internal error"}
    # the job stored already is cancelled, nobody could read or cancel its task
    [job] = await summaries(inner)
    assert job.status == "cancelled"


@pytest.mark.asyncio
async def test_failing_cancel_of_an_unanswered_job_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def querying(query: JobQuery, /) -> Any:
            raise RuntimeError("query failed")

        async def cancelling(cancel: JobCancel, /) -> Any:
            raise RuntimeError("cancel failed")

        return session.updating(querying=querying, cancelling=cancelling)

    store = wrapped_store(InMemoryJobsStore(), change)
    async with hosted(tasks_server(server_name(), ok_task), store=store, concurrency=0) as url:
        error = error_of(
            await post(url, "tools/call", {"name": "ok_task", "arguments": {}}),
            status=200,
        )

    assert error == {"code": -32603, "message": "Internal error"}
    assert "failed cancelling the unanswered job" in caplog.text
    assert "cancel failed" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ("recording", "querying"))
async def test_cancelled_creation_cancels_the_stored_job(held: str) -> None:
    reached = asyncio.Event()
    release = asyncio.Event()

    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def recording(spawn: JobSpawn, /) -> UUID:
            identifier = await session.record(spawn)  # stored before the request is cancelled
            if held == "recording":
                reached.set()
                await release.wait()

            return identifier

        async def querying(query: JobQuery, /) -> Any:
            if held == "querying":
                reached.set()
                await release.wait()

            return await session.query(query)

        return session.updating(recording=recording, querying=querying)

    async def core() -> Mapping[str, BasicValue]:
        raise AssertionError("a task tool runs in no request")

    inner = InMemoryJobsStore()
    name = server_name()
    server = tasks_server(name, ok_task)
    wrapping = tasks_extension(MCPServerTasks(key=KEY)).wrapping["tools/call"]
    async with server as serving:
        async with (
            ctx.scope("test", serving),
            Jobs.scope(store=wrapped_store(inner, change), concurrency_limit=0),
        ):
            calling = asyncio.ensure_future(wrapping(argument_of(name).request, core))
            await asyncio.wait_for(reached.wait(), 5)
            calling.cancel()  # the client left while the store was busy
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await calling

    [job] = await summaries(inner)
    assert job.status == "cancelled"


@pytest.mark.asyncio
async def test_host_without_jobs_runtime_creates_no_task() -> None:
    server = tasks_server(server_name(), ok_task)
    serving: State = await server.__aenter__()
    endpoint = server.endpoint

    async def host(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            return

        async with ctx.scope("host", serving):  # the serving state, no jobs runtime
            await endpoint(scope, receive, send)

    async with serve(host) as url:
        error = error_of(
            await post(f"{url}/mcp", "tools/call", {"name": "ok_task", "arguments": {}}),
            status=200,
        )

    assert error == {"code": -32603, "message": "Internal error"}
