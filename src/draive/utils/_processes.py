import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial
from typing import Final, final

from haiway import Subprocess, SubprocessException, SubprocessMarker, ctx

from draive.utils._deadline import Deadline
from draive.utils._pipes import Lines, StderrTail, discarding
from draive.utils._tasks import completed, supervised, unwound

__all__ = (
    "OUTPUT_DRAIN",
    "ProcessHold",
    "ProcessStartFailed",
    "ProcessStopFailed",
    "TurnStop",
    "held_process",
)

# the output of a process which exited is complete once reads waited this long for more of it,
# whoever else holds its pipe - a child which inherited it can keep it open forever
OUTPUT_DRAIN: Final[float] = 1.0


@final
class ProcessStartFailed(Exception):
    """The held process could not be started, with the message of the failure."""


@final
class ProcessStopFailed(Exception):
    """The held process or what it left running could not be stopped after its holder succeeded,
    with the message of the failure."""


@final
class ProcessHold:
    """A running process, stopped once released or when its hold is left.

    Its output is read by `lines`, also in the background once released, its error output by
    `stderr` - both are read until the stop completes, a process blocked on a full pipe would not
    end by itself.
    """

    __slots__ = ("_draining", "_lines", "_process", "_released", "_stderr")

    def __init__(
        self,
        process: Subprocess,
        lines: Lines,
        stderr: StderrTail,
        draining: asyncio.Task[None],
        released: asyncio.Event,
        /,
    ) -> None:
        self._process: Subprocess = process
        self._lines: Lines = lines
        self._stderr: StderrTail = stderr
        self._draining: asyncio.Task[None] = draining
        self._released: asyncio.Event = released

    @property
    def process(self) -> Subprocess:
        return self._process

    @property
    def lines(self) -> Lines:
        """Lines of the output, those written until the stop completes kept up to their limit."""
        return self._lines

    @property
    def stderr(self) -> StderrTail:
        return self._stderr

    async def ended(self) -> None:
        """Wait a moment for the process to exit and its error output to end - a child which
        inherited the error output can keep it open after the exit."""
        exiting: asyncio.Task[int] = asyncio.create_task(self._process.wait())
        try:
            await asyncio.wait((exiting, self._draining), timeout=OUTPUT_DRAIN)

        finally:
            exiting.cancel()

    def release(self) -> None:
        """Stop the process now, whatever its holder does - also from a timer.

        Its output is read in the background from then on, what `lines` did not return yet is
        kept for them.
        """
        self._released.set()


@final
class TurnStop:
    """The deadline of a turn of a held process and the one way to stop the turn.

    The stop begins once, by the deadline or by `stop`: the descendants of the process are
    recorded, the turn is interrupted - which keeps its session resumable - and its end is waited
    for, the interrupt and the wait bounded by the grace together. Then the process is released to
    its hold, also when any of it failed. Nothing is recorded or interrupted when no turn runs or
    the turn ended already. Settling ends the stop without the release, the process ends on its
    own then. The deadline stops the process also while whoever consumes the turn is suspended.
    """

    __slots__ = (
        "_ended",
        "_escalation",
        "_expired",
        "_grace",
        "_hold",
        "_interrupt",
        "_on_stop",
        "_settled",
        "_timer",
    )

    def __init__(
        self,
        hold: ProcessHold,
        /,
        *,
        deadline: Deadline,
        grace: float,
        interrupt: Callable[[], Callable[[], Awaitable[None]] | None],
        on_stop: Callable[[bool], None],
    ) -> None:
        self._hold: ProcessHold = hold
        self._grace: float = grace
        # gives the interrupt of the turn which runs, None when nothing runs which it would stop
        self._interrupt: Callable[[], Callable[[], Awaitable[None]] | None] = interrupt
        # told whether the deadline began the stop, once it begins
        self._on_stop: Callable[[bool], None] = on_stop
        self._ended: asyncio.Event = asyncio.Event()
        self._expired: bool = False
        self._settled: bool = False
        self._escalation: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle = asyncio.get_running_loop().call_at(
            deadline.at, self._expire
        )

    @property
    def expired(self) -> bool:
        return self._expired

    @property
    def settled(self) -> bool:
        return self._settled

    def _expire(self) -> None:
        self._expired = True
        self.stop()

    def stop(self) -> None:
        """Begin stopping the turn, once - nothing is stopped once settled."""
        if self._escalation is not None or self._settled:
            return

        self._on_stop(self._expired)
        self._escalation = asyncio.create_task(self._escalate())

    async def _escalate(self) -> None:
        try:
            if not self._ended.is_set() and (interrupt := self._interrupt()) is not None:
                # taken while the process is the parent of what its tools run - the interrupt
                # stops them, which can leave what they detached without a parent
                await self._hold.process.snapshot()
                try:
                    async with asyncio.timeout(self._grace):
                        await interrupt()
                        await self._ended.wait()

                except TimeoutError, OSError, ValueError:
                    pass  # the process is released next

        finally:
            if not self._settled:  # settling ended the stop, the run ends on its own
                self._hold.release()

    def turn_ended(self) -> None:
        """The turn ended or nothing else will arrive, the stop waits no longer for it."""
        self._ended.set()

    def settle(self) -> None:
        """The run ends on its own, nothing is to be stopped or released anymore."""
        self._settled = True
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()

    async def stopped(self) -> None:
        """Wait until the stop which began is done, also when the caller is cancelled - which is
        propagated then. Nothing is stopped by the deadline anymore.

        Raises
        ------
        Exception
            What the stop failed with, other than writing the interrupt - the process was
            released nonetheless.
        """
        self._timer.cancel()
        if (escalation := self._escalation) is None:
            return

        try:
            await unwound(escalation)

        except asyncio.CancelledError:
            if not escalation.cancelled() and (error := escalation.exception()) is not None:
                # the cancellation wins, the failure is not dropped silently - its message can
                # carry sensitive data, the type only
                ctx.log_error(f"Stopping a turn failed with {type(error).__name__}")

            raise

        if not escalation.cancelled():  # cancelled only by settling, the run ended on its own
            escalation.result()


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


async def _kept(
    lines: Lines,
    released: asyncio.Event,
    /,
) -> None:
    # once released the output is read whether the holder reads it or not, a process blocked
    # on a full pipe would not end by itself
    await released.wait()
    await lines.keep()


async def _output_ended_after_exit(
    process: Subprocess,
    lines: Lines,
    /,
) -> None:
    # a child of the process which inherited its output keeps the pipe open after the exit, a
    # reader would wait for it without an end. What the process wrote is read nonetheless, also
    # by a reader which resumes much later
    await process.wait()
    lines.end_after_waiting(OUTPUT_DRAIN)


async def _abandoned(
    owner: asyncio.Task[None],
    /,
) -> None:
    # what the holder ended with takes precedence, a failure to stop is only logged - and
    # recorded by the scope of the process already
    try:
        await completed(owner)

    except SubprocessException as exc:
        ctx.log_error("Held process failed while its holder ended", exception=exc)

    except Exception as exc:
        # not a failure of the stop haiway reports - its message can carry sensitive data, the
        # type only
        ctx.log_error(f"Held process failed with {type(exc).__name__} while its holder ended")


def _outputs_discarded(
    discard: Callable[[asyncio.StreamReader], None],
    started: asyncio.Future[Subprocess],
    /,
) -> None:
    process: Subprocess = started.result()
    discard(process.stdout)
    discard(process.stderr)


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
    output_limit: int,
    secrets: Sequence[str],
) -> AsyncGenerator[ProcessHold]:
    """Start a process held by a task of its own until released or until the hold is left.

    Leaving the hold releases the process and waits until it is stopped, also when the
    caller is cancelled. Once the process exited its lines end after waiting a moment for more
    of them, also while a child holds the output open. See `Subprocess.running` for the start
    and the stop, `marker` has the same meaning there: `None` is a fresh private one, a marker
    is used by this process only.
    The lines of the output are limited by `output_limit` as a whole, `secrets` are redacted
    from the tail of the error output.

    Raises
    ------
    ProcessStartFailed
        When the process fails to start.
    ProcessStopFailed
        When it fails to stop and the body succeeded - otherwise the failure is logged and
        what the body ended with propagates.
    """
    stderr: StderrTail = StderrTail(secrets)  # nothing which can fail follows the start
    try:
        scope: AbstractAsyncContextManager[Subprocess] = Subprocess.running(
            executable,
            *arguments,
            environment=environment,
            directory=directory,
            descriptors=descriptors,
            grace=grace,
            marker=marker,
        )

    except SubprocessException as exc:  # carries neither the arguments nor the environment
        raise ProcessStartFailed(str(exc)) from exc

    started: asyncio.Future[Subprocess] = asyncio.get_running_loop().create_future()
    released: asyncio.Event = asyncio.Event()
    # a plain task: one spawned in the scope would raise its failures again at the exit of
    # the scope, already handled here. it runs in the context of the caller nonetheless
    owner: asyncio.Task[None] = asyncio.create_task(_owned(scope, started, released))
    try:
        await asyncio.wait((started, owner), return_when=asyncio.FIRST_COMPLETED)

    except BaseException:
        released.set()
        # it may start still, then both outputs are read until it is stopped
        with discarding(failure="Reading the outputs of a held process failed") as discard:
            started.add_done_callback(partial(_outputs_discarded, discard))
            await _abandoned(owner)

        raise

    if not started.done():
        try:
            await owner  # it failed to start

        except SubprocessException as exc:  # carries neither the arguments nor the environment
            raise ProcessStartFailed(str(exc)) from exc

    process: Subprocess = started.result()
    lines: Lines = Lines(process.stdout, limit=output_limit)
    # both outputs are read until the process is stopped, nothing waits for their end
    draining: asyncio.Task[None] = asyncio.create_task(stderr.drain(process.stderr))
    keeping: asyncio.Task[None] = asyncio.create_task(_kept(lines, released))
    ending: asyncio.Task[None] = asyncio.create_task(_output_ended_after_exit(process, lines))
    hold: ProcessHold = ProcessHold(process, lines, stderr, draining, released)
    try:
        try:
            yield hold

        except BaseException:
            hold.release()
            await _abandoned(owner)
            raise

        hold.release()
        try:
            await completed(owner)

        except SubprocessException as exc:
            raise ProcessStopFailed(str(exc)) from exc

    finally:
        for task in (draining, keeping, ending):
            task.cancel()
            supervised(task, failure="Reading the outputs of a held process failed")
