import asyncio
from collections.abc import Callable, Coroutine, Sequence
from contextvars import Context
from functools import partial
from typing import Any

from haiway import ctx

__all__ = (
    "abandon",
    "cancellation_requested",
    "completed",
    "detached",
    "supervised",
    "threaded",
    "unwound",
)

# tasks outliving whoever started them - the loop keeps its tasks weakly, they are referenced
# here until done. created and discarded on the thread of their loop only, no lock is needed
_SUPERVISED: set[asyncio.Task[Any]] = set()


def cancellation_requested() -> bool:
    # tells a cancellation of the current task from one raised by something it awaited
    task: asyncio.Task[Any] | None = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def completed[Result](
    task: asyncio.Task[Result],
    /,
) -> Result:
    # cleanup has to complete however the caller was cancelled, also by scopes which cancel
    # again every await - the cancellation is propagated once the task is done
    try:
        await unwound(task)

    except asyncio.CancelledError:
        if not task.cancelled() and (error := task.exception()) is not None:
            # the cancellation wins, the failure is not dropped silently - its message can
            # carry sensitive data, the type only
            ctx.log_error(f"Task failed with {type(error).__name__} while its caller was cancelled")

        raise

    return task.result()


async def unwound(
    task: asyncio.Task[Any],
    /,
) -> None:
    # waits until the task is done, a cancellation of the caller is propagated then
    cancelled: bool = False
    while not task.done():
        try:
            await asyncio.wait((task,))

        except asyncio.CancelledError:
            cancelled = True

    if cancelled:
        raise asyncio.CancelledError


async def threaded[Result](
    call: Callable[[], Result],
    /,
    *,
    cleanup: Callable[[Result], None],
) -> Result:
    # a thread can not be cancelled - when the caller is, what the thread made is still released
    # once it is done, by a cleanup running in a worker thread nobody waits for
    future: asyncio.Future[Result] = asyncio.ensure_future(asyncio.to_thread(call))
    try:
        return await asyncio.shield(future)

    except asyncio.CancelledError:
        future.add_done_callback(lambda done: _release(done, cleanup))
        raise


def _release[Result](
    done: asyncio.Future[Result],
    cleanup: Callable[[Result], None],
    /,
) -> None:
    if not done.cancelled() and done.exception() is None:
        asyncio.get_running_loop().run_in_executor(None, cleanup, done.result())


def detached(
    coroutine: Coroutine[Any, Any, Any],
    /,
    *,
    failure: str,
) -> None:
    # the scope which starts the work is free to complete while it still runs - an empty context
    # keeps it from recording into a scope which is gone, records go to the root logger
    supervised(
        asyncio.get_running_loop().create_task(coroutine, context=Context()),
        failure=failure,
    )


def supervised(
    task: asyncio.Task[Any],
    /,
    *,
    failure: str,
) -> None:
    # nobody waits for the task anymore - it is kept alive until done and its failure is
    # reported instead of being dropped
    if task.done():
        _report(task, failure=failure)
        return

    _SUPERVISED.add(task)
    task.add_done_callback(partial(_report, failure=failure), context=Context())


def _report(
    task: asyncio.Task[Any],
    /,
    *,
    failure: str,
) -> None:
    _SUPERVISED.discard(task)
    if not task.cancelled() and (error := task.exception()) is not None:
        # the message can carry sensitive data, the type only
        ctx.log_error(f"{failure} with {type(error).__name__}")


async def abandon[Result](
    tasks: Sequence[asyncio.Task[Result]],
    /,
    *,
    grace: float,
) -> None:
    # cleanup finishing within the grace period stays inside the scope of the caller, anything
    # slower is left running under supervision
    for task in tasks:
        if not task.cancelling():  # a second cancellation would cut its cleanup short
            task.cancel()

    if not tasks:
        return

    try:
        await asyncio.wait(tasks, timeout=grace)

    finally:
        for task in tasks:  # also the finished, their failures are retrieved
            supervised(task, failure="Task failed during cleanup")
