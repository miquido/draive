import asyncio
from collections.abc import Awaitable, Callable

from haiway import ctx


class CallbackExpired(Exception):
    """The invocation deadline expired before an application callback finished."""


async def _reap[Result](task: asyncio.Task[Result]) -> None:
    await asyncio.wait((task,))
    if not task.cancelled() and (error := task.exception()) is not None:
        raise error  # surfaced by the background task group as a failed task


async def _abandon[Result](task: asyncio.Task[Result], *, grace: float) -> None:
    # cleanup finishing within the grace period stays inside the caller's scope,
    # anything slower is handed over to background supervision
    task.cancel()
    try:
        await asyncio.wait((task,), timeout=grace)
    finally:
        ctx.spawn_background(_reap, task)


async def callback_result[Result](
    invoking: Callable[[], Awaitable[Result]], *, deadline: float, grace: float
) -> Result:
    async def invoke() -> Result:
        async with ctx.scope("codex.callback"):
            return await invoking()

    loop = asyncio.get_running_loop()
    task = asyncio.create_task(invoke())
    try:
        done, _ = await asyncio.wait((task,), timeout=max(0, deadline - loop.time()))
    except asyncio.CancelledError:
        await _abandon(task, grace=grace)
        raise
    if not done or loop.time() >= deadline:
        await _abandon(task, grace=grace)
        raise CallbackExpired()
    return task.result()
