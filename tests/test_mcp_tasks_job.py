import asyncio
import logging
import subprocess  # nosec: B404
import sys
from collections.abc import Mapping
from types import TracebackType
from typing import Any

import pytest
from haiway import (
    InMemoryJobsStore,
    Jobs,
    Missing,
    Observability,
    ObservabilityLevel,
    State,
    ctx,
)
from haiway.context.jobs import JobFinish, JobRelease, JobsStoreSession

from draive.mcp.server import MCPServer
from draive.mcp.tasks.server import (
    _MCPTaskError,  # pyright: ignore[reportPrivateUsage]
    _MCPTaskOutcome,  # pyright: ignore[reportPrivateUsage]
    _task_run,  # pyright: ignore[reportPrivateUsage]
)
from draive.mcp.tasks.types import make_task_id
from draive.tools import tool
from tests.test_mcp_tasks_server import (
    KEY,
    Principal,
    argument_of,
    authorization,
    create,
    get,
    hosted,
    job_of,
    ok_task,
    post,
    server_name,
    settled,
    spawned,
    summaries,
    tasks_server,
    text_of,
    wrapped_store,
)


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


class Recorder:
    """A test observability recording log lines."""

    def __init__(self) -> None:
        self.logs: list[str] = []

    def observability(self) -> Observability:
        def log_recording(
            scope: Any,
            level: ObservabilityLevel,
            message: str,
            *args: Any,
            exception: BaseException | None,
        ) -> None:
            self.logs.append(message % args if args else message)

        def ignored(*args: Any, **kwargs: Any) -> None:
            pass

        return Observability(
            trace_identifying=lambda scope: scope.path[0].hex,
            log_recording=log_recording,
            metric_recording=ignored,
            event_recording=ignored,
            attributes_recording=ignored,
            scope_entering=lambda scope, /, *, links: scope.path[0].hex,
            scope_exiting=ignored,
        )


@tool(execution="task")
async def host_reading() -> str:
    return ctx.state(HostState).value


@tool(execution="task")
async def logging_task() -> str:
    ctx.log_info("task log record")
    return "logged"


@tool(execution="task")
async def sleeping_long() -> str:
    await asyncio.sleep(10)
    return "slept"


# --- FR-7, FR-22: registration ---


@pytest.mark.asyncio
async def test_created_task_is_a_job_of_the_task_job_name() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        created = await create(url, "ok_task")

    [summary] = await summaries(store)
    assert summary.name == "draive.mcp.tasks"
    assert summary.identifier == job_of(name, created["taskId"])


def test_task_job_name_is_taken() -> None:
    async def other(argument: _MCPTaskOutcome) -> _MCPTaskOutcome:
        return argument

    with pytest.raises(ValueError):
        Jobs.register(name="draive.mcp.tasks")(other)


def test_import_fails_when_the_task_job_name_is_taken() -> None:
    program = (
        "from haiway import Jobs, State\n"
        "class A(State):\n"
        "    x: int\n"
        "async def taken(argument: A) -> A:\n"
        "    return argument\n"
        "Jobs.register(name='draive.mcp.tasks')(taken)\n"
        "import draive.mcp\n"
    )
    completed = subprocess.run(  # nosec: B603
        [sys.executable, "-B", "-c", program],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert completed.returncode != 0
    assert "ValueError" in completed.stderr


def test_task_job_has_haiway_defaults() -> None:
    assert _task_run.name == "draive.mcp.tasks"
    assert _task_run._time_limit == 3600.0  # pyright: ignore[reportPrivateUsage]
    assert _task_run._retry_limit == 0  # pyright: ignore[reportPrivateUsage]


# --- FR-9, FR-10, FR-65: outcomes of a worker ---


@pytest.mark.asyncio
async def test_worker_without_the_tool_fails_the_task_with_its_error() -> None:
    name = server_name()
    store = InMemoryJobsStore()

    @tool(execution="task")
    async def other() -> str:
        return "other"

    async with (
        hosted(tasks_server(name, ok_task), store=store, concurrency=0) as url,
        hosted(tasks_server(name, other), store=store),
    ):
        task = await settled(url, (await create(url, "ok_task"))["taskId"])

    assert task["status"] == "failed"
    assert task["error"] == {"code": -32602, "message": "Unknown tool: ok_task"}
    assert task["statusMessage"] == "Unknown tool: ok_task"


@pytest.mark.asyncio
async def test_stored_result_decodes_into_the_variant_of_the_status() -> None:
    name = server_name()
    releases: list[JobRelease] = []

    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def releasing(release: JobRelease, /) -> None:
            releases.append(release)
            await session.release(release)

        return session.updating(releasing=releasing)

    store = wrapped_store(InMemoryJobsStore(), change)
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        task = await settled(url, (await create(url, "ok_task"))["taskId"])

    [release] = releases
    assert isinstance(release.outcome, JobFinish)
    outcome = _MCPTaskOutcome.from_json(release.outcome.content)
    assert task["status"] == "completed"
    assert outcome.outcome.kind == "completed"


# --- FR-6, FR-12, FR-21, FR-65: time limit ---


@pytest.mark.asyncio
async def test_task_past_its_time_limit_fails_with_internal_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_task_run, "_time_limit", 0.2)
    seen: set[str] = set()
    async with hosted(tasks_server(server_name(), sleeping_long), store=InMemoryJobsStore()) as url:
        task = await settled(url, (await create(url, "sleeping_long"))["taskId"], seen=seen)

    assert task["status"] == "failed"
    assert task["error"] == {"code": -32603, "message": "Internal error"}
    assert task["statusMessage"] == "Internal error"
    assert seen <= {"working", "failed"}


@pytest.mark.asyncio
async def test_tasks_never_report_input_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_task_run, "_time_limit", 0.5)

    @tool(execution="task")
    async def raising() -> str:
        raise RuntimeError("raised")

    seen: set[str] = set()
    async with hosted(
        tasks_server(server_name(), ok_task, raising, sleeping_long), store=InMemoryJobsStore()
    ) as url:
        returning = await create(url, "ok_task")
        failing = await create(url, "raising")
        expiring = await create(url, "sleeping_long")
        cancelled = await create(url, "sleeping_long")
        await post(url, "tasks/cancel", {"taskId": cancelled["taskId"]})
        for task in (returning, failing, expiring, cancelled):
            await settled(url, task["taskId"], seen=seen)

    assert seen <= {"working", "completed", "failed", "cancelled"}
    assert {"completed", "failed", "cancelled"} <= seen


# --- FR-10: core handler errors ---


@pytest.mark.asyncio
async def test_core_protocol_error_fails_the_task_with_it() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    async with hosted(tasks_server(name, ok_task), store=store) as url:
        job = await spawned(store, argument_of(name, tool_name="x"))
        task = await settled(url, make_task_id(KEY, server=name, job=job))

    assert task["status"] == "failed"
    assert task["error"] == {"code": -32602, "message": "Unknown tool: x"}


# --- FR-11: host states ---


@pytest.mark.asyncio
async def test_task_tool_reads_the_states_of_the_host() -> None:
    async with hosted(
        tasks_server(server_name(), host_reading),
        store=InMemoryJobsStore(),
        disposables=(Providing(),),
    ) as url:
        task = await settled(url, (await create(url, "host_reading"))["taskId"])

    assert text_of(task["result"]) == "host"


# --- FR-53, FR-68: hosts in one process ---


@pytest.mark.asyncio
async def test_same_name_servers_run_their_own_tools() -> None:
    name = server_name()

    @tool(name="t", execution="task")
    async def first() -> str:
        return "1"

    @tool(name="t", execution="task")
    async def second() -> str:
        return "2"

    async with (
        hosted(tasks_server(name, first), store=InMemoryJobsStore()) as first_url,
        hosted(tasks_server(name, second), store=InMemoryJobsStore()) as second_url,
    ):
        first_task = await settled(first_url, (await create(first_url, "t"))["taskId"])
        second_task = await settled(second_url, (await create(second_url, "t"))["taskId"])

    assert text_of(first_task["result"]) == "1"
    assert text_of(second_task["result"]) == "2"


# --- FR-23: workers ---


@pytest.mark.asyncio
async def test_worker_host_runs_the_tasks_of_a_spawning_host() -> None:
    name = server_name()
    store = InMemoryJobsStore()
    ran: list[str] = []

    @tool(name="t", execution="task")
    async def spawning() -> str:
        ran.append("web")
        return "web"

    @tool(name="t", execution="task")
    async def working() -> str:
        ran.append("worker")
        return "worker"

    async with (
        hosted(tasks_server(name, spawning), store=store, concurrency=0) as url,
        hosted(tasks_server(name, working), store=store, concurrency=1),
    ):
        task = await settled(url, (await create(url, "t"))["taskId"])

    assert task["status"] == "completed"
    assert ran == ["worker"]


# --- FR-71: mismatched runs ---


@pytest.mark.asyncio
async def test_task_run_by_a_host_of_another_server_fails(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    spawning = server_name()
    running = server_name()
    store = InMemoryJobsStore()
    ran: list[str] = []

    @tool(name="ok_task", execution="task")
    async def foreign() -> str:
        ran.append("foreign")
        return "foreign"

    async with (
        hosted(tasks_server(spawning, ok_task), store=store, concurrency=0) as url,
        hosted(tasks_server(running, foreign), store=store),
    ):
        task = await settled(url, (await create(url, "ok_task"))["taskId"])

    assert task["status"] == "failed"
    assert task["error"] == {"code": -32603, "message": "Internal error"}
    assert ran == []
    assert any(
        record.levelno == logging.ERROR
        and spawning in record.getMessage()
        and running in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_task_run_without_a_serving_state_fails() -> None:
    store = InMemoryJobsStore()
    job = await spawned(store, argument_of(server_name()))
    async with ctx.scope("runtime"), Jobs.scope(store=store):
        handle = await Jobs.handle(job)
        assert handle is not Missing
        outcome = await asyncio.wait_for(handle.typed(_task_run).wait(interval=0.01), 10)

    assert outcome == _MCPTaskOutcome(outcome=_MCPTaskError(code=-32603, message="Internal error"))


@pytest.mark.parametrize("authorized", [False, True])
@pytest.mark.asyncio
async def test_task_run_of_another_authorization_fails(
    authorized: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    name = server_name()
    store = InMemoryJobsStore()
    ran: list[str] = []

    @tool(name="ok_task", execution="task")
    async def recording() -> str:
        ran.append("ran")
        return "ran"

    server: MCPServer = tasks_server(
        name,
        recording,
        authorization=authorization({"a": Principal(user="a")}) if authorized else None,
    )
    async with hosted(server, store=store) as url:
        # the principal the server's own requests never carry
        job = await spawned(
            store, argument_of(name, principal=None if authorized else '{"user":"a"}')
        )
        task_id = make_task_id(KEY, server=name, job=job)
        async with asyncio.timeout(10):
            while (task := await _get(url, task_id, authorized))["status"] == "working":
                await asyncio.sleep(0.01)

    assert task["status"] == "failed"
    assert task["error"] == {"code": -32603, "message": "Internal error"}
    assert ran == []
    assert any(
        record.levelno == logging.ERROR and name in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_undecodable_principal_fails_the_task_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    name = server_name()
    store = InMemoryJobsStore()
    server = tasks_server(name, ok_task, authorization=authorization({"a": Principal(user="a")}))
    async with hosted(server, store=store) as url:
        job = await spawned(store, argument_of(name, principal='{"other":"secret-principal"}'))
        task_id = make_task_id(KEY, server=name, job=job)
        async with asyncio.timeout(10):
            while (task := await _get(url, task_id, True))["status"] == "working":
                await asyncio.sleep(0.01)

    assert task["error"] == {"code": -32603, "message": "Internal error"}
    assert "secret-principal" not in caplog.text


async def _get(url: str, task_id: str, authorized: bool) -> Mapping[str, Any]:
    return await get(url, task_id, token="a" if authorized else None)


# --- FR-69: interrupted runs ---


@pytest.mark.asyncio
async def test_task_interrupted_by_the_host_exit_stays_working() -> None:
    name = server_name()
    releases: list[JobRelease] = []
    started = asyncio.Event()

    @tool(execution="task")
    async def long_running() -> str:
        started.set()
        await asyncio.sleep(10)
        return "slept"

    def change(session: JobsStoreSession) -> JobsStoreSession:
        async def releasing(release: JobRelease, /) -> None:
            releases.append(release)
            await session.release(release)

        return session.updating(releasing=releasing)

    store = wrapped_store(InMemoryJobsStore(), change)
    async with hosted(tasks_server(name, long_running), store=store) as url:
        created = await create(url, "long_running")
        await asyncio.wait_for(started.wait(), 5)

    [summary] = await summaries(store)
    assert releases
    assert all(release.outcome.kind == "returned" for release in releases)
    assert summary.status == "pending"
    # a host of the server entered again on the store, spawning only so it does not run it
    async with hosted(tasks_server(name, long_running), store=store, concurrency=0) as url:
        task = await get(url, created["taskId"])

    assert task["status"] == "working"


# --- FR-56: observability of task runs ---


@pytest.mark.parametrize("inside_scope", [False, True])
@pytest.mark.asyncio
async def test_task_run_records_through_the_host_observability(inside_scope: bool) -> None:
    host = Recorder()
    outer = Recorder()

    async def run() -> None:
        async with hosted(
            tasks_server(server_name(), logging_task),
            store=InMemoryJobsStore(),
            observability=host.observability(),
        ) as url:
            await settled(url, (await create(url, "logging_task"))["taskId"])

    if inside_scope:
        async with ctx.scope("app", observability=outer.observability()):
            await run()

    else:
        await run()

    assert "task log record" in host.logs
    assert "task log record" not in outer.logs
