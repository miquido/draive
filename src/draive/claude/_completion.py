import asyncio
from collections.abc import Callable

__all__ = (
    "completed",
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
            await asyncio.shield(task)

        except asyncio.CancelledError:
            cancelled = True

    if cancelled:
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
