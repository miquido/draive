import asyncio
from collections.abc import Callable, Sequence

from haiway import ctx

__all__ = (
    "abandon",
    "completed",
    "reap",
    "threaded",
)


async def completed[Result](
    task: asyncio.Task[Result],
    /,
) -> Result:
    # cleanup has to complete however the caller was cancelled, also by scopes which cancel
    # again every await - the cancellation is propagated once the task is done
    cancelled: bool = False
    while not task.done():
        try:
            await asyncio.wait((task,))

        except asyncio.CancelledError:
            cancelled = True

    if cancelled:
        if not task.cancelled() and (error := task.exception()) is not None:
            # the cancellation wins, the failure is not dropped silently - its message can
            # carry sensitive data, the type only
            ctx.log_error(f"Task failed with {type(error).__name__} while its caller was cancelled")

        raise asyncio.CancelledError

    return task.result()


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


async def reap[Result](
    task: asyncio.Task[Result],
    /,
) -> None:
    await asyncio.wait((task,))
    if not task.cancelled() and (error := task.exception()) is not None:
        # the message can carry sensitive data, the type only - not raised, the background
        # task group would log it
        ctx.log_error(f"Task failed during cleanup with {type(error).__name__}")


async def abandon[Result](
    tasks: Sequence[asyncio.Task[Result]],
    /,
    *,
    grace: float,
) -> None:
    # cleanup finishing within the grace period stays inside the scope of the caller, anything
    # slower is handed over to background supervision
    for task in tasks:
        if not task.cancelling():  # a second cancellation would cut its cleanup short
            task.cancel()

    if not tasks:
        return

    try:
        await asyncio.wait(tasks, timeout=grace)

    finally:
        for task in tasks:
            ctx.spawn_background(reap, task)  # also the finished, their failures are retrieved
