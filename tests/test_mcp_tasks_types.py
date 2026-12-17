import base64
import hmac
import json
import math
import sys
from datetime import UTC, datetime
from uuid import UUID

import pytest
from haiway import Jobs, JobsMissing, Missing, State, ctx

from draive.mcp.extensions import MCPRequest
from draive.mcp.tasks.types import (
    MCPCancelledTask,
    MCPCompletedTask,
    MCPFailedTask,
    MCPInputRequiredTask,
    MCPServerTasks,
    MCPTaskCancelled,
    MCPTaskCreated,
    MCPTaskRun,
    MCPWorkingTask,
    check_tasks,
    make_task_id,
    verify_task_id,
)
from draive.mcp.types import MCPClientCapabilities, MCPError, MCPException

KEY: bytes = bytes(range(32))
SERVER: str = "calc"
# chosen so that its task ID holds both "-" and "_", which the alphabet cases rely on
JOB: UUID = UUID("01234567-89ab-cdef-0123-456789abcd00")
TASK_ID: str = "ASNFZ4mrze8BI0VniavNAEj3mGdGz-jAEVDZWMilq6I_jSqR7DqDHMs39KKy51Xd"
CREATED: datetime = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
UPDATED: datetime = datetime(2026, 12, 16, 10, 0, 5, tzinfo=UTC)


def _request() -> MCPRequest:
    return MCPRequest(
        method="tools/call",
        params={"name": "tool", "arguments": {}},
        meta={},
        protocol_version="2026-07-28",
        client_capabilities=MCPClientCapabilities(),
    )


def _task_run() -> tuple[MCPRequest, MCPTaskRun]:
    # the states the job body binds: the request and the marker naming that very request
    request: MCPRequest = _request()
    return (request, MCPTaskRun(request=request))


def test_task_id_matches_independent_computation() -> None:
    tag: bytes = hmac.digest(
        KEY,
        b"draive.mcp.tasks.id\x00" + SERVER.encode() + b"\x00" + JOB.bytes,
        "sha256",
    )
    expected: str = base64.urlsafe_b64encode(JOB.bytes + tag).decode().rstrip("=")

    task_id: str = make_task_id(KEY, server=SERVER, job=JOB)

    assert task_id == expected == TASK_ID
    assert len(task_id) == 64
    assert "-" in task_id and "_" in task_id


@pytest.mark.parametrize(
    "server",
    [SERVER, "", "zażółć", "a\x00b"],
)
def test_task_id_verifies_to_its_job(server: str) -> None:
    task_id: str = make_task_id(KEY, server=server, job=JOB)

    assert verify_task_id(KEY, server=server, task_id=task_id) == JOB


@pytest.mark.parametrize(
    "task_id",
    [
        pytest.param("x", id="short"),
        pytest.param("", id="empty"),
        pytest.param(TASK_ID[:-1], id="63 characters"),
        pytest.param(TASK_ID + "A", id="65 characters"),
        pytest.param(TASK_ID + "=", id="padding appended"),
        pytest.param(TASK_ID[:-1] + "=", id="padding in place"),
        pytest.param(TASK_ID.translate(str.maketrans("-_", "+/")), id="standard alphabet"),
        pytest.param(TASK_ID[:32] + " " + TASK_ID[32:], id="space inserted"),
        pytest.param(TASK_ID[:32] + "\n" + TASK_ID[32:], id="line break inserted"),
        pytest.param(TASK_ID + "\n", id="line break appended"),
        pytest.param(TASK_ID[:-1] + "é", id="non-ascii letter"),
        pytest.param(TASK_ID[:-1] + "٣", id="non-ascii digit"),
        pytest.param(TASK_ID[:-1] + ("B" if TASK_ID[-1] != "B" else "C"), id="last changed"),
        pytest.param(TASK_ID[:10] + TASK_ID[10:].swapcase(), id="tag changed"),
        pytest.param(make_task_id(bytes(32), server=SERVER, job=JOB), id="other key"),
        pytest.param(make_task_id(KEY, server="calc2", job=JOB), id="other server name"),
        pytest.param(make_task_id(KEY, server="cal", job=JOB), id="prefix server name"),
    ],
)
def test_task_id_not_verifying(task_id: str) -> None:
    assert verify_task_id(KEY, server=SERVER, task_id=task_id) is None


def test_task_id_lenient_decoding_would_accept_mangled_ids() -> None:
    # the cases above matter: base64 decoding alone recovers the sealed bytes from them
    sealed: bytes = base64.urlsafe_b64decode(TASK_ID)
    assert base64.urlsafe_b64decode(TASK_ID[:32] + "\n" + TASK_ID[32:]) == sealed
    assert base64.urlsafe_b64decode(TASK_ID + "==") == sealed
    assert base64.b64decode(TASK_ID.translate(str.maketrans("-_", "+/"))) == sealed


def test_short_key_is_rejected_without_the_key() -> None:
    key: bytes = b"0123456789abcdefghijklmnopqrstu"
    assert len(key) == 31

    with pytest.raises(ValueError) as exc_info:
        check_tasks(MCPServerTasks(key=key))

    rendered: str = f"{exc_info.value!s} {exc_info.value!r} {exc_info.value.args!r}"
    assert "0123456789" not in rendered
    assert key.hex()[:20] not in rendered


def test_key_of_32_bytes_is_accepted_and_redacted() -> None:
    key: bytes = b"0123456789abcdefghijklmnopqrstuv"
    tasks: MCPServerTasks = MCPServerTasks(key=key)

    check_tasks(tasks)

    assert "<redacted>" in repr(tasks)
    assert "<redacted>" in str(tasks)
    assert "0123456789" not in repr(tasks)
    assert "0123456789" not in str(tasks)


@pytest.mark.parametrize(
    "poll_interval",
    [0.0005, -1.0, 0.0, math.inf, -math.inf, math.nan, 1e306, sys.float_info.max],
)
def test_poll_interval_out_of_range_is_rejected(poll_interval: float) -> None:
    with pytest.raises(ValueError, match="poll_interval"):
        check_tasks(MCPServerTasks(key=KEY, poll_interval=poll_interval))


@pytest.mark.parametrize(
    "poll_interval",
    [0.001, 1.0, 2.5, 86_400.0],
)
def test_poll_interval_in_range_is_accepted(poll_interval: float) -> None:
    check_tasks(MCPServerTasks(key=KEY, poll_interval=poll_interval))


def test_poll_interval_defaults_to_one_second() -> None:
    assert MCPServerTasks(key=KEY).poll_interval == 1.0


@pytest.mark.asyncio
async def test_cancel_requested_outside_any_scope_is_false() -> None:
    assert await MCPServerTasks.cancel_requested() is False


@pytest.mark.asyncio
async def test_cancel_requested_without_task_run_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def requested() -> bool:
        raise AssertionError("Jobs.cancel_requested called outside a task run")

    monkeypatch.setattr(Jobs, "cancel_requested", staticmethod(requested))

    async with ctx.scope("test"):
        assert await MCPServerTasks.cancel_requested() is False


@pytest.mark.parametrize("requested", [True, False])
@pytest.mark.asyncio
async def test_cancel_requested_in_task_run_reads_jobs(
    monkeypatch: pytest.MonkeyPatch,
    requested: bool,
) -> None:
    async def cancel_requested() -> bool:
        return requested

    monkeypatch.setattr(Jobs, "cancel_requested", staticmethod(cancel_requested))

    async with ctx.scope("test", *_task_run()):
        assert await MCPServerTasks.cancel_requested() is requested


@pytest.mark.asyncio
async def test_cancel_requested_in_task_run_with_jobs_missing_is_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def cancel_requested() -> bool:
        raise JobsMissing("closed")

    monkeypatch.setattr(Jobs, "cancel_requested", staticmethod(cancel_requested))

    async with ctx.scope("test", *_task_run()):
        assert await MCPServerTasks.cancel_requested() is True


@pytest.mark.asyncio
async def test_cancel_requested_in_task_run_without_jobs_runtime_is_true() -> None:
    # the unpatched haiway call: no runtime runs the job, so it raises JobsMissing
    async with ctx.scope("test", *_task_run()):
        assert await MCPServerTasks.cancel_requested() is True


@pytest.mark.asyncio
async def test_cancel_requested_in_a_request_served_within_a_task_run_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def requested() -> bool:
        return True  # the task of the run around the request was cancelled

    monkeypatch.setattr(Jobs, "cancel_requested", staticmethod(requested))

    async with ctx.scope("run", *_task_run()):
        assert await MCPServerTasks.cancel_requested() is True
        # a request served in the context of the run, a bridge of an agent the tool runs
        async with ctx.scope("request", _request()):
            assert await MCPServerTasks.cancel_requested() is False


@pytest.mark.asyncio
async def test_cancel_requested_with_a_marker_but_no_request_is_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def requested() -> bool:
        raise AssertionError("Jobs.cancel_requested called outside a task run")

    monkeypatch.setattr(Jobs, "cancel_requested", staticmethod(requested))

    async with ctx.scope("test", MCPTaskRun(request=_request())):
        assert await MCPServerTasks.cancel_requested() is False


def test_task_cancelled_is_mcp_exception() -> None:
    exc: MCPTaskCancelled = MCPTaskCancelled("MCP task was cancelled", server="calc")

    assert isinstance(exc, MCPException)
    assert exc.server == "calc"
    assert str(exc) == "MCP task was cancelled"


_TIMES: dict[str, str] = {
    "createdAt": "2026-12-16T10:00:00+00:00",
    "lastUpdatedAt": "2026-12-16T10:00:05+00:00",
}


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        pytest.param(
            {"taskId": "t", "status": "working", **_TIMES, "ttlMs": None, "pollIntervalMs": 1000},
            MCPTaskCreated(
                task_id="t",
                status="working",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=None,
                poll_interval_ms=1000,
            ),
            id="created",
        ),
        pytest.param(
            {"taskId": "t", "status": "completed", "statusMessage": "done", **_TIMES, "ttlMs": 5},
            MCPTaskCreated(
                task_id="t",
                status="completed",
                status_message="done",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=5,
            ),
            id="created with any status",
        ),
        pytest.param(
            {"taskId": "t", "status": "working", **_TIMES, "ttlMs": None},
            MCPWorkingTask(
                task_id="t",
                status="working",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=None,
            ),
            id="working",
        ),
        pytest.param(
            {
                "taskId": "t",
                "status": "input_required",
                **_TIMES,
                "ttlMs": 60_000,
                "pollIntervalMs": 500,
                "inputRequests": {"a": {"method": "elicitation/create"}},
            },
            MCPInputRequiredTask(
                task_id="t",
                status="input_required",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=60_000,
                poll_interval_ms=500,
                input_requests={"a": {"method": "elicitation/create"}},
            ),
            id="input required",
        ),
        pytest.param(
            {
                "taskId": "t",
                "status": "completed",
                **_TIMES,
                "ttlMs": None,
                "pollIntervalMs": 1000,
                "result": {"content": [{"type": "text", "text": "ok"}], "isError": False},
            },
            MCPCompletedTask(
                task_id="t",
                status="completed",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=None,
                poll_interval_ms=1000,
                result={"content": [{"type": "text", "text": "ok"}], "isError": False},
            ),
            id="completed",
        ),
        pytest.param(
            {
                "taskId": "t",
                "status": "failed",
                "statusMessage": "Internal error",
                **_TIMES,
                "ttlMs": None,
                "error": {"code": -32603, "message": "Internal error"},
            },
            MCPFailedTask(
                task_id="t",
                status="failed",
                status_message="Internal error",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=None,
                error=MCPError(code=-32603, message="Internal error"),
            ),
            id="failed",
        ),
        pytest.param(
            {
                "taskId": "t",
                "status": "failed",
                **_TIMES,
                "ttlMs": None,
                "error": {"code": -32000, "message": "m", "data": {"k": [1, None]}},
            },
            MCPFailedTask(
                task_id="t",
                status="failed",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=None,
                error=MCPError(code=-32000, message="m", data={"k": [1, None]}),
            ),
            id="failed with data",
        ),
        pytest.param(
            {"taskId": "t", "status": "cancelled", **_TIMES, "ttlMs": None},
            MCPCancelledTask(
                task_id="t",
                status="cancelled",
                created_at=CREATED,
                last_updated_at=UPDATED,
                ttl_ms=None,
            ),
            id="cancelled",
        ),
    ],
)
def test_task_round_trips(
    wire: dict[str, object],
    expected: State,
) -> None:
    received: str = json.dumps(
        {**wire, "resultType": "complete", "_meta": {"k": "v"}, "unknown": [1]}
    )

    assert type(expected).from_json(received, ignore_extra=True) == expected
    # null ttlMs is kept, Missing members are omitted, the ignored members are gone
    assert json.loads(expected.to_json()) == wire


def test_missing_members_stay_missing() -> None:
    task: MCPWorkingTask = MCPWorkingTask.from_json(
        json.dumps({"taskId": "t", "status": "working", **_TIMES, "ttlMs": None}),
        ignore_extra=True,
    )

    assert task.status_message is Missing
    assert task.poll_interval_ms is Missing
    assert task.ttl_ms is None


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        (MCPTaskCreated, "paused"),
        (MCPWorkingTask, "completed"),
        (MCPWorkingTask, "paused"),
        (MCPInputRequiredTask, "working"),
        (MCPCompletedTask, "failed"),
        (MCPFailedTask, "completed"),
        (MCPCancelledTask, "working"),
    ],
)
def test_task_with_other_status_is_rejected(
    kind: type[State],
    status: str,
) -> None:
    wire: dict[str, object] = {
        "taskId": "t",
        "status": status,
        **_TIMES,
        "ttlMs": None,
        "inputRequests": {},
        "result": {},
        "error": {"code": -32603, "message": "Internal error"},
    }

    with pytest.raises(ValueError):
        kind.from_json(json.dumps(wire), ignore_extra=True)


def test_task_without_ttl_is_rejected() -> None:
    with pytest.raises(ValueError):
        MCPWorkingTask.from_json(
            json.dumps({"taskId": "t", "status": "working", **_TIMES}),
            ignore_extra=True,
        )
