import hmac
import math
import re
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Final, Literal, final
from uuid import UUID

from haiway import (
    Alias,
    BasicValue,
    Jobs,
    JobsBinding,
    JobsMissing,
    Missing,
    Sensitive,
    State,
    ctx,
)

from draive.mcp.extensions import MCPRequest
from draive.mcp.types import MCPError, MCPException

__all__ = (
    "MCP_TASKS_EXTENSION",
    "MCPCancelledTask",
    "MCPCompletedTask",
    "MCPFailedTask",
    "MCPInputRequiredTask",
    "MCPServerTasks",
    "MCPTask",
    "MCPTaskCancelled",
    "MCPTaskCreated",
    "MCPTaskRun",
    "MCPTaskStatus",
    "MCPTaskToolsJobs",
    "MCPTasksJobs",
    "MCPWorkingTask",
    "check_tasks",
    "make_task_id",
    "verify_task_id",
)

# identifier of the extension, private to draive.mcp (TDS-003 D-49)
MCP_TASKS_EXTENSION: Final[str] = "io.modelcontextprotocol/tasks"
# the purpose label of the task tag input, zero byte included (TDS-003 Task IDs, D-47)
_TASK_TAG_LABEL: Final[bytes] = b"draive.mcp.tasks.id\x00"
# 48 bytes of job ID and tag in unpadded base64url; checked explicitly since base64 decoding
# skips characters out of its alphabet and accepts padding (TDS-003 FR-16)
_TASK_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]{64}")
# HMAC-SHA256 key floor of RFC 2104 (TDS-003 FR-27)
_KEY_MINIMUM: Final[int] = 32
# pollIntervalMs is integer milliseconds, a shorter interval would round to 0 (TDS-003 FR-63)
_POLL_INTERVAL_MINIMUM: Final[float] = 0.001

type MCPTaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]


@final
class MCPTaskCreated(State):
    """``CreateTaskResult`` of the tasks extension schema, without its ``resultType``.

    ``ttl_ms`` is ``None`` for an unlimited TTL; ``status_message`` and ``poll_interval_ms`` are
    ``Missing`` when absent.
    """

    task_id: Annotated[str, Alias("taskId")]
    status: MCPTaskStatus
    status_message: Annotated[str | Missing, Alias("statusMessage")] = Missing
    created_at: Annotated[datetime, Alias("createdAt")]
    last_updated_at: Annotated[datetime, Alias("lastUpdatedAt")]
    ttl_ms: Annotated[int | None, Alias("ttlMs")]
    poll_interval_ms: Annotated[int | Missing, Alias("pollIntervalMs")] = Missing


@final
class MCPWorkingTask(State):
    """``WorkingTask`` of the tasks extension schema."""

    task_id: Annotated[str, Alias("taskId")]
    status: Literal["working"]
    status_message: Annotated[str | Missing, Alias("statusMessage")] = Missing
    created_at: Annotated[datetime, Alias("createdAt")]
    last_updated_at: Annotated[datetime, Alias("lastUpdatedAt")]
    ttl_ms: Annotated[int | None, Alias("ttlMs")]
    poll_interval_ms: Annotated[int | Missing, Alias("pollIntervalMs")] = Missing


@final
class MCPInputRequiredTask(State):
    """``InputRequiredTask`` of the tasks extension schema, private to ``draive.mcp``.

    Decoded only, to recognize a task draive cannot serve (TDS-003 FR-35).
    """

    task_id: Annotated[str, Alias("taskId")]
    status: Literal["input_required"]
    status_message: Annotated[str | Missing, Alias("statusMessage")] = Missing
    created_at: Annotated[datetime, Alias("createdAt")]
    last_updated_at: Annotated[datetime, Alias("lastUpdatedAt")]
    ttl_ms: Annotated[int | None, Alias("ttlMs")]
    poll_interval_ms: Annotated[int | Missing, Alias("pollIntervalMs")] = Missing
    input_requests: Annotated[Mapping[str, BasicValue], Alias("inputRequests")]


@final
class MCPCompletedTask(State):
    """``CompletedTask`` of the tasks extension schema."""

    task_id: Annotated[str, Alias("taskId")]
    status: Literal["completed"]
    status_message: Annotated[str | Missing, Alias("statusMessage")] = Missing
    created_at: Annotated[datetime, Alias("createdAt")]
    last_updated_at: Annotated[datetime, Alias("lastUpdatedAt")]
    ttl_ms: Annotated[int | None, Alias("ttlMs")]
    poll_interval_ms: Annotated[int | Missing, Alias("pollIntervalMs")] = Missing
    result: Mapping[str, BasicValue]


@final
class MCPFailedTask(State):
    """``FailedTask`` of the tasks extension schema."""

    task_id: Annotated[str, Alias("taskId")]
    status: Literal["failed"]
    status_message: Annotated[str | Missing, Alias("statusMessage")] = Missing
    created_at: Annotated[datetime, Alias("createdAt")]
    last_updated_at: Annotated[datetime, Alias("lastUpdatedAt")]
    ttl_ms: Annotated[int | None, Alias("ttlMs")]
    poll_interval_ms: Annotated[int | Missing, Alias("pollIntervalMs")] = Missing
    error: MCPError


@final
class MCPCancelledTask(State):
    """``CancelledTask`` of the tasks extension schema."""

    task_id: Annotated[str, Alias("taskId")]
    status: Literal["cancelled"]
    status_message: Annotated[str | Missing, Alias("statusMessage")] = Missing
    created_at: Annotated[datetime, Alias("createdAt")]
    last_updated_at: Annotated[datetime, Alias("lastUpdatedAt")]
    ttl_ms: Annotated[int | None, Alias("ttlMs")]
    poll_interval_ms: Annotated[int | Missing, Alias("pollIntervalMs")] = Missing


type MCPTask = MCPWorkingTask | MCPCompletedTask | MCPFailedTask | MCPCancelledTask


@final
class MCPTaskCancelled(MCPException):
    """A waited task reached the status ``cancelled`` (TDS-003 FR-62)."""

    __slots__ = ()


@final
class MCPTaskRun(State):
    """Marker of a tool run by a task job, private to ``draive.mcp`` (TDS-003 FR-11, FR-60).

    ``request`` is the very request object the run binds: a request served within the run's
    context, such as one of a Claude Code bridge the tool runs, binds its own and is no part of
    the run.
    """

    request: MCPRequest


@final
class MCPTasksJobs(State):
    """The jobs runtime holding the tasks of a server, private to ``draive``.

    Bound in the request context by a host whose tasks run on a jobs runtime of their own,
    apart from the one its tools see, such as the Claude Code bridge: the tasks extension
    creates, reads and cancels its tasks there. Without it, the runtime bound in the context.
    """

    binding: JobsBinding


@final
class MCPTaskToolsJobs(State):
    """The jobs runtime the tools of a task run see, private to ``draive``.

    Bound by such a host, when its caller has a jobs runtime, in the context it enters the
    runtime of its tasks in: a task run binds it around the tool.
    """

    binding: JobsBinding


@final
class MCPServerTasks(State):
    """Configuration of the tasks an ``MCPServer`` serves.

    Attributes
    ----------
    key
        Key sealing the task IDs, at least 32 bytes; changing it invalidates every open task's
        ID.
    poll_interval
        Poll interval suggested to clients, in seconds, finite and at least 0.001.
    """

    key: Annotated[bytes, Sensitive]
    poll_interval: float = 1.0

    @staticmethod
    async def cancel_requested() -> bool:
        """Check whether the task running the calling tool was cancelled.

        Returns
        -------
        bool
            ``True`` inside a task run once its task was cancelled, is no longer held by the
            jobs store, or the jobs runtime running it closed; ``False`` outside a task run,
            such as for a task tool called without a task or a tool called by a request
            served within a task run.

        Raises
        ------
        RuntimeError
            When haiway reports a task run outside a running job.
        """
        if not ctx.contains_state(MCPTaskRun) or not ctx.contains_state(MCPRequest):
            return False

        # the request bound last is the run's own only within the run itself
        if ctx.state(MCPRequest) is not ctx.state(MCPTaskRun).request:
            return False

        try:
            return await Jobs.cancel_requested()

        except JobsMissing:  # the runtime running the job closed, nothing takes its result
            return True


def check_tasks(
    tasks: MCPServerTasks,
    /,
) -> None:
    """Check the tasks configuration of a server (TDS-003 FR-27, FR-63).

    Raises ``ValueError`` naming the violated rule, never the key.
    """
    if len(tasks.key) < _KEY_MINIMUM:
        raise ValueError(f"MCP tasks key has to hold at least {_KEY_MINIMUM} bytes")

    # milliseconds too: a finite value can still overflow them
    if (
        not math.isfinite(tasks.poll_interval * 1000)
        or tasks.poll_interval < _POLL_INTERVAL_MINIMUM
    ):
        raise ValueError(
            f"MCP tasks poll_interval has to be finite and at least {_POLL_INTERVAL_MINIMUM}s"
        )


def make_task_id(
    key: bytes,
    /,
    *,
    server: str,
    job: UUID,
) -> str:
    """Make the sealed task ID of a job of a server (TDS-003 FR-14): 64 characters of unpadded
    base64url holding the job ID and its tag."""
    return urlsafe_b64encode(job.bytes + _task_tag(key, server=server, job=job.bytes)).decode()


def verify_task_id(
    key: bytes,
    /,
    *,
    server: str,
    task_id: str,
) -> UUID | None:
    """The job ID a task ID of a server seals, ``None`` when it is not one ``make_task_id``
    makes under ``key`` for ``server`` (TDS-003 FR-16)."""
    if _TASK_ID.fullmatch(task_id) is None:
        return None

    sealed: bytes = urlsafe_b64decode(task_id)
    job: bytes = sealed[:16]
    if not hmac.compare_digest(sealed[16:], _task_tag(key, server=server, job=job)):
        return None

    return UUID(bytes=job)


def _task_tag(
    key: bytes,
    /,
    *,
    server: str,
    job: bytes,
) -> bytes:
    return hmac.digest(key, _TASK_TAG_LABEL + server.encode() + b"\x00" + job, "sha256")
