import asyncio
import os
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from haiway import ctx

from draive.utils._deadline import Deadline
from draive.utils._processes import TurnStop, held_process

# leaves once its input ends
_READING = "import sys\nsys.stdin.read()"


class _RecordedProcess:
    def __init__(self, process: Any, steps: list[str], failure: Exception | None) -> None:
        self._process = process
        self._steps = steps
        self._failure = failure

    def __getattr__(self, name: str) -> Any:
        return getattr(self._process, name)

    async def snapshot(self) -> None:
        if self._failure is not None:
            raise self._failure

        await self._process.snapshot()
        self._steps.append("snapshot")


class _RecordedHold:
    def __init__(self, hold: Any, steps: list[str], failure: Exception | None) -> None:
        self._hold = hold
        self._steps = steps
        self._failure = failure

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hold, name)

    @property
    def process(self) -> _RecordedProcess:
        return _RecordedProcess(self._hold.process, self._steps, self._failure)

    def release(self) -> None:
        self._steps.append("release")
        self._hold.release()


@asynccontextmanager
async def _stopping(
    steps: list[str],
    /,
    *,
    deadline: float = 60,
    grace: float = 5,
    interrupt: Callable[[], Callable[[], Awaitable[None]] | None] | None = None,
    snapshot_failure: Exception | None = None,
) -> AsyncGenerator[TurnStop]:
    async def interrupting() -> None:
        steps.append("interrupt")

    def stopping(expired: bool) -> None:
        steps.append(f"stop expired={expired}")

    async with ctx.scope("test"):
        async with held_process(
            sys.executable,
            "-c",
            _READING,
            environment={},
            directory=os.getcwd(),
            grace=0.5,
            output_limit=1024,
            secrets=(),
        ) as hold:
            yield TurnStop(
                _RecordedHold(hold, steps, snapshot_failure),
                deadline=Deadline.after(deadline),
                grace=grace,
                interrupt=(lambda: interrupting) if interrupt is None else interrupt,
                on_stop=stopping,
            )


def _now() -> float:
    return asyncio.get_running_loop().time()


@pytest.mark.asyncio
async def test_the_deadline_stops_the_turn_while_nobody_waits_for_it() -> None:
    steps: list[str] = []
    async with _stopping(steps, deadline=0.1, grace=0.3) as stop:
        started = _now()
        while "release" not in steps:  # nobody awaits the stop
            await asyncio.sleep(0.01)

        assert _now() - started >= 0.35  # the deadline, then the grace
        assert stop.expired
        await stop.stopped()

    assert steps == ["stop expired=True", "snapshot", "interrupt", "release"]


@pytest.mark.asyncio
async def test_a_stop_begins_once() -> None:
    steps: list[str] = []
    async with _stopping(steps, deadline=0.1, grace=0.3) as stop:
        stop.stop()
        stop.stop()
        await asyncio.sleep(0.2)  # the deadline passes while the stop runs
        stop.stop()
        await stop.stopped()
        assert stop.expired

    assert steps == ["stop expired=False", "snapshot", "interrupt", "release"]


@pytest.mark.asyncio
async def test_the_end_of_the_turn_ends_the_grace() -> None:
    steps: list[str] = []
    stops: list[TurnStop] = []

    async def answered() -> None:
        steps.append("interrupt")
        asyncio.get_running_loop().call_later(0.1, stops[0].turn_ended)

    async with _stopping(steps, interrupt=lambda: answered) as stop:
        stops.append(stop)
        started = _now()
        stop.stop()
        await stop.stopped()
        assert _now() - started < 1

    assert steps == ["stop expired=False", "snapshot", "interrupt", "release"]


@pytest.mark.asyncio
async def test_settling_during_the_grace_ends_the_stop_without_the_release() -> None:
    steps: list[str] = []
    async with _stopping(steps) as stop:
        started = _now()
        stop.stop()
        await asyncio.sleep(0.2)
        stop.settle()
        stop.stop()
        await stop.stopped()
        assert _now() - started < 1
        assert stop.settled

    assert steps == ["stop expired=False", "snapshot", "interrupt"]


@pytest.mark.asyncio
async def test_settling_before_the_stop_ran_ends_it_without_the_release() -> None:
    steps: list[str] = []
    async with _stopping(steps) as stop:
        stop.stop()
        stop.settle()  # before the stop got to run at all
        await stop.stopped()

    assert steps == ["stop expired=False"]


@pytest.mark.asyncio
async def test_a_settled_turn_is_not_stopped_by_the_deadline() -> None:
    steps: list[str] = []
    async with _stopping(steps, deadline=0.1) as stop:
        stop.settle()
        await asyncio.sleep(0.2)
        stop.stop()
        await stop.stopped()
        assert not stop.expired

    assert steps == []


@pytest.mark.asyncio
async def test_nothing_is_recorded_or_interrupted_when_no_turn_runs() -> None:
    steps: list[str] = []
    async with _stopping(steps, interrupt=lambda: None) as stop:
        stop.stop()
        await stop.stopped()

    assert steps == ["stop expired=False", "release"]


@pytest.mark.asyncio
async def test_nothing_is_recorded_or_interrupted_once_the_turn_ended() -> None:
    steps: list[str] = []
    async with _stopping(steps) as stop:
        stop.turn_ended()
        stop.stop()
        await stop.stopped()

    assert steps == ["stop expired=False", "release"]


@pytest.mark.asyncio
async def test_an_interrupt_slower_than_the_grace_shares_it_with_the_wait() -> None:
    steps: list[str] = []

    async def stalled() -> None:  # a flush which the process does not take
        steps.append("interrupt")
        await asyncio.sleep(5)
        steps.append("interrupt written")

    async with _stopping(steps, grace=0.3, interrupt=lambda: stalled) as stop:
        started = _now()
        stop.stop()
        await stop.stopped()
        assert _now() - started < 1  # one grace for the interrupt and the wait together

    assert steps == ["stop expired=False", "snapshot", "interrupt", "release"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OSError, ValueError, TimeoutError])
async def test_an_interrupt_which_could_not_be_written_is_followed_by_the_release(
    error: type[Exception],
) -> None:
    steps: list[str] = []

    async def failing() -> None:
        raise error("not written")

    async with _stopping(steps, interrupt=lambda: failing) as stop:
        started = _now()
        stop.stop()
        await stop.stopped()
        assert _now() - started < 1  # not given the grace

    assert steps == ["stop expired=False", "snapshot", "release"]


@pytest.mark.asyncio
async def test_another_failure_of_the_interrupt_is_raised_after_the_release() -> None:
    steps: list[str] = []

    async def failing() -> None:
        raise RuntimeError("interrupt failed")

    async with _stopping(steps, interrupt=lambda: failing) as stop:
        stop.stop()
        with pytest.raises(RuntimeError, match="interrupt failed"):
            await stop.stopped()

    assert steps == ["stop expired=False", "snapshot", "release"]


@pytest.mark.asyncio
async def test_a_failing_snapshot_is_raised_after_the_release_without_an_interrupt() -> None:
    steps: list[str] = []
    async with _stopping(steps, snapshot_failure=RuntimeError("snapshot failed")) as stop:
        stop.stop()
        with pytest.raises(RuntimeError, match="snapshot failed"):
            await stop.stopped()

    assert steps == ["stop expired=False", "release"]


@pytest.mark.asyncio
async def test_a_cancelled_caller_waits_until_the_stop_is_done() -> None:
    steps: list[str] = []
    async with _stopping(steps, grace=0.5) as stop:
        started = _now()
        stop.stop()
        waiting = asyncio.create_task(stop.stopped())
        await asyncio.sleep(0.1)
        waiting.cancel()
        await asyncio.sleep(0.1)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

        assert _now() - started >= 0.45
        assert steps == ["stop expired=False", "snapshot", "interrupt", "release"]


@pytest.mark.asyncio
async def test_a_failure_of_the_stop_is_logged_when_the_caller_was_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[str] = []
    logged: list[str] = []

    async def failing() -> None:
        await asyncio.sleep(0.2)
        raise RuntimeError("interrupt failed with very-private detail")

    def recording(message: str, *args: Any, **kwargs: Any) -> None:
        logged.append(message)

    monkeypatch.setattr(ctx, "log_error", recording)
    async with _stopping(steps, interrupt=lambda: failing) as stop:
        stop.stop()
        waiting = asyncio.create_task(stop.stopped())
        await asyncio.sleep(0.05)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

    assert steps == ["stop expired=False", "snapshot", "release"]
    assert logged == ["Stopping a turn failed with RuntimeError"]
