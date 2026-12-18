import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from functools import partial
from typing import Final, Literal, final
from uuid import UUID

from haiway import (
    BasicValue,
    Job,
    JobMissingException,
    Jobs,
    JobSummary,
    Missing,
    Pagination,
    State,
    ctx,
)

from draive.mcp.extensions import MCPRequest, MCPServerExtension, MCPServing, loggable
from draive.mcp.tasks.types import (
    MCP_TASKS_EXTENSION,
    MCPCancelledTask,
    MCPCompletedTask,
    MCPFailedTask,
    MCPServerTasks,
    MCPTaskCreated,
    MCPTaskRun,
    MCPTasksJobs,
    MCPTaskToolsJobs,
    MCPWorkingTask,
    check_tasks,
    make_task_id,
    verify_task_id,
)
from draive.mcp.types import INTERNAL_ERROR, INVALID_PARAMS, MCPError, MCPProtocolError
from draive.tools import Tool
from draive.utils._tasks import completed

__all__ = ("tasks_extension",)

_INTERNAL_ERROR_MESSAGE: Final[str] = "Internal error"
_UNKNOWN_TASK_MESSAGE: Final[str] = "Unknown task"


@final
class _MCPTaskArgument(State):
    # the principal as its to_json text, None exactly when none was bound (TDS-003 FR-8)
    server: str
    request: MCPRequest
    principal: str | None


@final
class _MCPTaskCompleted(State):
    kind: Literal["completed"] = "completed"
    result: Mapping[str, BasicValue]


@final
class _MCPTaskError(State):
    kind: Literal["error"] = "error"
    code: int
    message: str
    data: BasicValue | Missing = Missing


@final
class _MCPTaskOutcome(State):
    # one State class as the job result, which haiway requires (TDS-003 D-36)
    outcome: _MCPTaskCompleted | _MCPTaskError


_INTERNAL_FAILURE: Final[_MCPTaskError] = _MCPTaskError(
    code=INTERNAL_ERROR,
    message=_INTERNAL_ERROR_MESSAGE,
)


# registered at import as one static job for every server of the process, the server name
# travelling in its argument: the user's decision T1 D-70 / T3 D-47 (TDS-003 FR-7). haiway's
# registry is process-wide; registering here is the one write to it, and a taken name raises
# from the import. No time limit or retry is set: haiway's defaults apply, a try of at most
# one hour and no retry (TDS-003 FR-22).
@Jobs.register(name="draive.mcp.tasks")
async def _task_run(
    argument: _MCPTaskArgument,
) -> _MCPTaskOutcome:
    # the serving state the host bound before entering its jobs runtime, never a closure or a
    # registry, so a runtime of another server or of none runs no tool (TDS-003 FR-68, FR-71)
    if not ctx.contains_state(MCPServing):
        ctx.log_error(
            "MCP task of server %s ran in a jobs runtime serving no MCP server",
            loggable(argument.server),
        )
        return _MCPTaskOutcome(outcome=_INTERNAL_FAILURE)

    serving: MCPServing = ctx.state(MCPServing)
    if serving.server != argument.server:
        ctx.log_error(
            "MCP task of server %s ran in a jobs runtime serving MCP server %s",
            loggable(argument.server),
            serving.server,
        )
        return _MCPTaskOutcome(outcome=_INTERNAL_FAILURE)

    try:
        principal: State | None
        match (argument.principal, serving.principal):
            case (None, None):
                principal = None

            # a principal this server can not decode fails as any exception (TDS-003 FR-10)
            case (str() as principal_json, type() as principal_class):
                principal = principal_class.from_json(principal_json)

            # the principal class of the hosts sharing a store differs (TDS-003 FR-71, A-3)
            case (None, type()) | (str(), None):
                ctx.log_error(
                    "MCP task of server %s does not match the authorization of the server",
                    serving.server,
                )
                return _MCPTaskOutcome(outcome=_INTERNAL_FAILURE)

        # the request context of the tools/call which created the task (TDS-003 FR-11), in a
        # scope without an observability of its own, recording through the try's (FR-56)
        outcome: _MCPTaskCompleted | _MCPTaskError
        async with ctx.scope(
            "draive.mcp.task",
            argument.request,
            principal,
            MCPTaskRun(request=argument.request),
        ):
            try:  # within the scope, which would log the message of what it raises (C-6)
                with _jobs(MCPTaskToolsJobs):
                    outcome = _MCPTaskCompleted(result=await serving.tools_call(argument.request))

            except MCPProtocolError as exc:  # unknown tool on this host, invalid params (FR-9)
                outcome = _MCPTaskError(
                    code=exc.code,
                    message=str(exc),
                    data=Missing if exc.data is None else exc.data,
                )

            except Exception as exc:
                outcome = _internal_failure(serving.server, exc)

        return _MCPTaskOutcome(outcome=outcome)

    # never raised to haiway, which would log its message (C-6); a cancellation propagates,
    # so a try a stopping runtime interrupts is given back without an outcome (FR-69)
    except Exception as exc:
        return _MCPTaskOutcome(outcome=_internal_failure(serving.server, exc))


def _internal_failure(
    server: str,
    exc: Exception,
    /,
) -> _MCPTaskError:
    ctx.log_error("MCP server %s task failed: %s", server, type(exc).__name__)
    return _INTERNAL_FAILURE


def tasks_extension(
    tasks: MCPServerTasks,
    /,
) -> MCPServerExtension:
    """The tasks extension a server with ``tasks`` registers (TDS-001 FR-156).

    A client not declaring it gets its task tools run in the request and ``-32021`` for the
    task methods and for ``taskIds`` subscriptions (TDS-003 FR-4, FR-25).

    Raises
    ------
    ValueError
        When ``tasks`` violates its rules (TDS-003 FR-27, FR-63).
    """
    check_tasks(tasks)
    return MCPServerExtension(
        identifier=MCP_TASKS_EXTENSION,
        settings={},
        unsupported="reject",
        methods={
            "tasks/get": partial(_tasks_get, tasks),
            "tasks/update": partial(_tasks_update, tasks),
            "tasks/cancel": partial(_tasks_cancel, tasks),
        },
        wrapping={"tools/call": partial(_tools_call, tasks)},
        # task status notifications are never sent, a declaring client's subscription is
        # acknowledged with none by the core (TDS-003 FR-25, FR-59)
        subscription_members=("taskIds",),
    )


async def _tools_call(
    tasks: MCPServerTasks,
    request: MCPRequest,
    core: Callable[[], Awaitable[Mapping[str, BasicValue]]],
    /,
) -> Mapping[str, BasicValue]:
    serving: MCPServing = ctx.state(MCPServing)
    # decided by the tool alone, never by a `task` member of the params (TDS-003 FR-2, FR-5);
    # only an unknown tool is the core's to answer: a known task tool gets its task whatever
    # its arguments, which fail within the task (FR-2)
    name: BasicValue = request.params.get("name")
    tool: Tool | None = serving.tool(name) if isinstance(name, str) else None
    if tool is None or tool.execution != "task":
        return await core()

    principal: State | None = serving.bound_principal()
    principal_text: str | None = None
    if principal is not None:
        restored: State
        try:  # a principal class haiway can not serialize is found here (TDS-003 FR-29)
            principal_text = principal.to_json()
            # decoded as the job decodes it (FR-11), the class being exactly the server's
            restored = type(principal).from_json(principal_text)

        except Exception as exc:
            ctx.log_error(
                "MCP server %s can not store principal %s of a task: %s",
                serving.server,
                type(principal).__name__,
                type(exc).__name__,
            )
            raise MCPProtocolError(INTERNAL_ERROR, _INTERNAL_ERROR_MESSAGE) from exc

        # a principal decoding to another value, such as a union member decoded as the first
        # type it fits, would run the task as someone else - never its value in the log
        if restored != principal:
            ctx.log_error(
                "MCP server %s can not store principal %s of a task: it does not round-trip",
                serving.server,
                type(principal).__name__,
            )
            raise MCPProtocolError(INTERNAL_ERROR, _INTERNAL_ERROR_MESSAGE)

    # answered only once the job is stored (TDS-003 FR-3); the store is not interrupted midway,
    # so a job stored for a request cancelled meanwhile is known, and cancelled before the
    # cancellation propagates - its ID would never reach the client
    creating: asyncio.Task[tuple[Job[_MCPTaskOutcome], JobSummary | None]] = asyncio.create_task(
        _created(serving.server, request, principal_text)
    )
    job: Job[_MCPTaskOutcome]
    summary: JobSummary | None
    try:
        job, summary = await completed(creating)

    except asyncio.CancelledError:
        if not creating.cancelled() and creating.exception() is None:
            await completed(asyncio.create_task(_withdrawn(creating.result()[0].identifier)))

        raise

    # a store failure, a rejected argument or no jobs runtime bound; never the argument or the
    # exception's message in the log (TDS-003 FR-55, FR-26)
    except Exception as exc:
        ctx.log_error(
            "MCP server %s failed creating a task: %s",
            serving.server,
            type(exc).__name__,
        )
        raise MCPProtocolError(INTERNAL_ERROR, _INTERNAL_ERROR_MESSAGE) from exc

    if summary is None:  # a store dropping a pending job
        ctx.log_error("MCP server %s lost the job %s of a task", serving.server, job.identifier)
        raise MCPProtocolError(INTERNAL_ERROR, _INTERNAL_ERROR_MESSAGE)

    created: datetime = summary.created.astimezone(UTC)
    return {
        "resultType": "task",
        **MCPTaskCreated(
            task_id=make_task_id(tasks.key, server=serving.server, job=job.identifier),
            status="working",  # whatever the job did meanwhile (TDS-003 FR-3)
            created_at=created,
            last_updated_at=created,
            ttl_ms=None,  # unlimited (TDS-003 FR-19)
            poll_interval_ms=_poll_interval_ms(tasks),
        ).to_basic_object(),
    }


async def _created(
    server: str,
    request: MCPRequest,
    principal: str | None,
    /,
) -> tuple[Job[_MCPTaskOutcome], JobSummary | None]:
    job: Job[_MCPTaskOutcome]
    with _jobs(MCPTasksJobs):
        job = await Jobs.spawn(
            _task_run,
            _MCPTaskArgument(server=server, request=request, principal=principal),
        )

    try:
        return (job, await _summary(job.identifier))

    except Exception:  # answered as a failure, the task never reaches the client (FR-55)
        await _withdrawn(job.identifier)
        raise


async def _withdrawn(
    job: UUID,
    /,
) -> None:
    # a task whose ID was never answered: nobody could read or cancel it
    try:
        with _jobs(MCPTasksJobs):
            await Jobs.cancel(job)

    except Exception as exc:
        ctx.log_error(
            "MCP server %s failed cancelling the unanswered job %s of a task: %s",
            ctx.state(MCPServing).server,
            job,
            type(exc).__name__,
        )


async def _tasks_get(
    tasks: MCPServerTasks,
    request: MCPRequest,
    /,
) -> Mapping[str, BasicValue]:
    job: UUID = _task_job(tasks, request)
    summary: JobSummary | None = await _summary(job)
    if summary is None:  # evicted or deleted (TDS-003 FR-16)
        raise MCPProtocolError(INVALID_PARAMS, _UNKNOWN_TASK_MESSAGE)

    task_id: str = make_task_id(tasks.key, server=ctx.state(MCPServing).server, job=job)
    created: datetime = summary.created.astimezone(UTC)
    updated: datetime = summary.updated.astimezone(UTC)
    poll_interval_ms: int = _poll_interval_ms(tasks)
    outcome: _MCPTaskCompleted | _MCPTaskError
    match summary.status:
        case "pending" | "claimed":
            return MCPWorkingTask(
                task_id=task_id,
                status="working",
                created_at=created,
                last_updated_at=updated,
                ttl_ms=None,
                poll_interval_ms=poll_interval_ms,
            ).to_basic_object()

        case "cancelled":
            return MCPCancelledTask(
                task_id=task_id,
                status="cancelled",
                created_at=created,
                last_updated_at=updated,
                ttl_ms=None,
                poll_interval_ms=poll_interval_ms,
            ).to_basic_object()

        case "failed":  # haiway keeps an exception type only (TDS-003 FR-21)
            outcome = _INTERNAL_FAILURE

        case "finished":  # read after the summary, a settled job keeps it (TDS-003 FR-12)
            outcome = await _outcome(job)

    match outcome:
        case _MCPTaskCompleted():
            return MCPCompletedTask(
                task_id=task_id,
                status="completed",
                created_at=created,
                last_updated_at=updated,
                ttl_ms=None,
                poll_interval_ms=poll_interval_ms,
                result=outcome.result,
            ).to_basic_object()

        case _MCPTaskError():
            return MCPFailedTask(
                task_id=task_id,
                status="failed",
                status_message=outcome.message,  # a fixed text of draive (TDS-003 FR-65)
                created_at=created,
                last_updated_at=updated,
                ttl_ms=None,
                poll_interval_ms=poll_interval_ms,
                error=MCPError(code=outcome.code, message=outcome.message, data=outcome.data),
            ).to_basic_object()


async def _tasks_update(
    tasks: MCPServerTasks,
    request: MCPRequest,
    /,
) -> Mapping[str, BasicValue]:
    # acknowledged, inputResponses ignored: a draive task never waits for input (TDS-003
    # FR-17, FR-6)
    if await _summary(_task_job(tasks, request)) is None:
        raise MCPProtocolError(INVALID_PARAMS, _UNKNOWN_TASK_MESSAGE)

    return {}


async def _tasks_cancel(
    tasks: MCPServerTasks,
    request: MCPRequest,
    /,
) -> Mapping[str, BasicValue]:
    # recorded and fenced by the store, a settled job unchanged; the running tool is left to
    # run on (TDS-003 FR-18, FR-28)
    job: UUID = _task_job(tasks, request)
    with _jobs(MCPTasksJobs):
        cancelled: JobSummary | Missing = await Jobs.cancel(job)

    if cancelled is Missing:
        raise MCPProtocolError(INVALID_PARAMS, _UNKNOWN_TASK_MESSAGE)

    return {}


def _task_job(
    tasks: MCPServerTasks,
    request: MCPRequest,
    /,
) -> UUID:
    # one answer for every task the server can not reach (TDS-003 FR-16)
    task_id: BasicValue = request.params.get("taskId")
    job: UUID | None = (
        verify_task_id(tasks.key, server=ctx.state(MCPServing).server, task_id=task_id)
        if isinstance(task_id, str)
        else None
    )
    if job is None:
        raise MCPProtocolError(INVALID_PARAMS, _UNKNOWN_TASK_MESSAGE)

    return job


def _poll_interval_ms(
    tasks: MCPServerTasks,
    /,
) -> int:
    # integer milliseconds, at least 1 for a checked interval (TDS-003 FR-20, FR-63)
    return round(tasks.poll_interval * 1000)


async def _summary(
    job: UUID,
    /,
) -> JobSummary | None:
    with _jobs(MCPTasksJobs):
        page = await Jobs.query(identifiers=(job,), pagination=Pagination.of(limit=1))

    return page.items[0] if page.items else None


async def _outcome(
    job: UUID,
    /,
) -> _MCPTaskCompleted | _MCPTaskError:
    handle: Job[State] | Missing
    with _jobs(MCPTasksJobs):
        handle = await Jobs.handle(job)

    if handle is Missing:  # evicted since its summary was read
        raise MCPProtocolError(INVALID_PARAMS, _UNKNOWN_TASK_MESSAGE)

    outcome: _MCPTaskOutcome | Missing
    try:
        outcome = await handle.typed(_task_run).result()

    except JobMissingException as exc:  # evicted since its summary was read
        raise MCPProtocolError(INVALID_PARAMS, _UNKNOWN_TASK_MESSAGE) from exc

    if outcome is Missing:  # a finished job never becomes pending again
        raise RuntimeError("A finished job of a task holds no result")

    return outcome.outcome


def _jobs(
    state: type[MCPTasksJobs | MCPTaskToolsJobs],
    /,
) -> AbstractContextManager[None]:
    # the runtime a host binds apart from the one of its context, the Claude Code bridge's
    # (TDS-003 FR-46), entered for one use at a time; the one of the context otherwise
    return ctx.state(state).binding if ctx.contains_state(state) else nullcontext()
