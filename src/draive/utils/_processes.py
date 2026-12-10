import asyncio
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import final

from haiway import Subprocess, SubprocessException, SubprocessMarker, ctx

from draive.utils._tasks import completed

__all__ = (
    "ProcessHold",
    "held_process",
)


@final
class ProcessHold:
    """A running process, stopped once released or when its hold is left.

    Its output has to be read until the stop completes, a process blocked on a full pipe
    would not end by itself. A caller releasing the process ends its `Lines` first, hands
    its output to `discarding` and keeps draining its error output, then releases it or
    leaves the hold.
    """

    __slots__ = ("_process", "_released")

    def __init__(
        self,
        process: Subprocess,
        released: asyncio.Event,
        /,
    ) -> None:
        self._process: Subprocess = process
        self._released: asyncio.Event = released

    @property
    def process(self) -> Subprocess:
        return self._process

    def release(self) -> None:
        """Stop the process now, whatever its holder does - also from a timer."""
        self._released.set()


async def _owned(
    scope: AbstractAsyncContextManager[Subprocess],
    started: asyncio.Future[Subprocess],
    released: asyncio.Event,
    /,
) -> None:
    # the only code within the scope of the process, so that a release stops it while its
    # holder is suspended - a generator which is not resumed included
    async with scope as process:
        started.set_result(process)
        await released.wait()


async def _abandoned(
    owner: asyncio.Task[None],
    released: asyncio.Event,
    /,
) -> None:
    # what the holder ended with takes precedence, a failure to stop is only logged - and
    # recorded by the scope of the process already
    released.set()
    try:
        await completed(owner)

    except SubprocessException as exc:
        ctx.log_error("Held process failed while its holder ended", exception=exc)


@asynccontextmanager
async def held_process(
    executable: str,
    /,
    *arguments: str,
    environment: Mapping[str, str],
    directory: str,
    descriptors: Sequence[int] = (),
    grace: float,
    marker: SubprocessMarker | None = None,
) -> AsyncGenerator[ProcessHold]:
    """Start a process held by a task of its own until released or until the hold is left.

    Leaving the hold releases the process and waits until it is stopped, also when the
    caller is cancelled. See `Subprocess.running` for the start and the stop, `marker` has the
    same meaning there: `None` is a fresh private one, a marker is used by this process only.

    Raises
    ------
    SubprocessException
        When the process fails to start, untranslated. When it fails to stop and the body
        succeeded - otherwise the failure is logged and what the body ended with propagates.
    """
    started: asyncio.Future[Subprocess] = asyncio.get_running_loop().create_future()
    released: asyncio.Event = asyncio.Event()
    # a plain task: one spawned in the scope would raise its failures again at the exit of
    # the scope, already handled here. it runs in the context of the caller nonetheless
    owner: asyncio.Task[None] = asyncio.create_task(
        _owned(
            Subprocess.running(
                executable,
                *arguments,
                environment=environment,
                directory=directory,
                descriptors=descriptors,
                grace=grace,
                marker=marker,
            ),
            started,
            released,
        )
    )
    try:
        await asyncio.wait((started, owner), return_when=asyncio.FIRST_COMPLETED)

    except BaseException:
        await _abandoned(owner, released)
        raise

    if not started.done():
        await owner  # it failed to start - raises the failure

    try:
        yield ProcessHold(started.result(), released)

    except BaseException:
        await _abandoned(owner, released)
        raise

    released.set()
    await completed(owner)
