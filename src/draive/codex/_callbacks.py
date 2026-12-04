import asyncio
from collections.abc import Awaitable, Callable

from haiway import ctx

from draive.codex._deadline import Deadline
from draive.codex.types import CodexTimedOut
from draive.utils._tasks import abandon


class CallbackExpired(Exception):
    """The invocation deadline expired before an application callback finished."""


class CallbackFailed(Exception):
    """An application callback failed; carries only the redacted exception type."""

    def __init__(self, error: str) -> None:
        super().__init__(f"Codex callback failed with {error}")
        self.error: str = error


async def callback_result[Result](
    invoking: Callable[[], Awaitable[Result]], *, deadline: Deadline, grace: float
) -> Result:
    async def invoke() -> Result:
        async with ctx.scope("codex.callback"):
            failure: str
            try:
                return await invoking()
            except Exception as exc:
                # callback errors can carry secrets; only the type may reach scope
                # and background logging, raised outside the handler to drop the chain
                failure = type(exc).__name__
            raise CallbackFailed(failure)

    # not ctx.spawn: a spawned task is awaited by the scope at its exit, and the caller's scope
    # must not wait for an abandoned callback which is still cleaning up
    task = asyncio.create_task(invoke())
    try:
        done, _ = await asyncio.wait((task,), timeout=deadline.remaining())
    except asyncio.CancelledError:
        await abandon((task,), grace=grace)
        raise
    if not done or deadline.expired():
        await abandon((task,), grace=grace)
        raise CallbackExpired()
    return task.result()


async def within[Result](awaitable: Awaitable[Result], *, deadline: Deadline, what: str) -> Result:
    # filesystem workers cannot be interrupted; an abandoned one finishes on its own
    try:
        return await asyncio.wait_for(awaitable, timeout=deadline.remaining())
    except TimeoutError:
        raise CodexTimedOut(what) from None
