import asyncio
import os
import signal
import sys
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, suppress
from pathlib import Path
from typing import Any

import pytest
from haiway import SubprocessException, SubprocessMarker, ctx
from haiway.helpers import processes as haiway_processes

from draive.utils._processes import (
    ProcessHold,
    ProcessStartFailed,
    ProcessStopFailed,
    held_process,
)

_MARK = "draive-held-process-test"  # every test process carries it, to find survivors

_STUBBORN = (  # leaves only when killed
    "import signal, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)"
)


def _held(
    code: str,
    /,
    *,
    grace: float = 0.5,
) -> AbstractAsyncContextManager[ProcessHold]:
    return held_process(
        sys.executable,
        "-c",
        f"# {_MARK}\n{code}",
        environment={},
        directory=os.getcwd(),
        grace=grace,
        output_limit=1024 * 1024,
        secrets=(),
    )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)

    except ProcessLookupError:
        return False

    return True


async def _gone(pid: int) -> bool:
    # a reparented process is reaped by init a moment after it was killed
    for _ in range(200):
        if not _alive(pid):
            return True

        await asyncio.sleep(0.01)

    return False


def _killed(pid: int) -> None:
    with suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


async def _ready(hold: ProcessHold) -> None:
    assert await asyncio.wait_for(hold.lines.next(), 5) == b"ready\n"


@pytest.mark.asyncio
async def test_a_process_which_fails_to_start_raises_on_entry() -> None:
    async with ctx.scope("test"):
        with pytest.raises(ProcessStartFailed, match="ENOENT"):
            async with held_process(
                "/nonexistent/draive-missing-executable",
                environment={},
                directory=os.getcwd(),
                grace=0.5,
                output_limit=1024,
                secrets=(),
            ):
                pytest.fail("entered")


@pytest.mark.asyncio
async def test_a_process_carries_the_environment_of_its_marker() -> None:
    marker = SubprocessMarker.fresh()
    async with ctx.scope("test"):
        async with held_process(
            sys.executable,
            "-c",
            "import os\nprint(os.environ.get('HAIWAY_SUBPROCESS'), flush=True)",
            environment={},
            directory=os.getcwd(),
            grace=0.5,
            marker=marker,
            output_limit=1024,
            secrets=(),
        ) as hold:
            line = await asyncio.wait_for(hold.lines.next(), 5)

    assert line.decode().strip() == marker.environment.get("HAIWAY_SUBPROCESS", "None")


@pytest.mark.asyncio
async def test_a_process_is_stopped_on_exit() -> None:
    async with ctx.scope("test"):
        async with _held("import sys\nprint('ready', flush=True)\nsys.stdin.read()") as hold:
            await _ready(hold)
            assert hold.process.returncode is None

        assert hold.process.returncode == 0  # left at the end of its input


@pytest.mark.asyncio
async def test_a_release_stops_the_process_while_its_holder_is_suspended() -> None:
    async def holding() -> AsyncGenerator[ProcessHold]:
        async with _held(_STUBBORN, grace=0.2) as hold:
            await _ready(hold)
            yield hold

    async with ctx.scope("test"):
        holder = holding()
        try:
            hold = await anext(holder)
            asyncio.get_running_loop().call_later(0.05, hold.release)
            # the holder is not resumed - the stop runs nonetheless, SIGKILL after two graces
            assert await asyncio.wait_for(hold.process.wait(), 5) == -signal.SIGKILL
            hold.release()

        finally:
            await holder.aclose()


@pytest.mark.asyncio
async def test_cancellation_during_the_stop_waits_for_its_end() -> None:
    entered = asyncio.Event()
    holds: list[ProcessHold] = []

    async def holding() -> None:
        async with _held(_STUBBORN, grace=0.3) as hold:
            holds.append(hold)
            await _ready(hold)
            entered.set()

    async with ctx.scope("test"):
        task = asyncio.create_task(holding())
        await asyncio.wait_for(entered.wait(), 5)
        await asyncio.sleep(0.1)  # stopping, stdin is closed and ignored
        task.cancel()
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert holds[0].process.returncode == -signal.SIGKILL
        assert not _alive(holds[0].process.pid)


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", (0, 0.001, 0.005, 0.02))
async def test_cancellation_while_starting_leaves_no_process(
    tmp_path: Path,
    delay: float,
) -> None:
    started = tmp_path / "pid"

    async def holding() -> None:
        async with _held(
            f"import os, time\nopen({str(started)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)"
        ):
            pytest.fail("entered")

    async with ctx.scope("test"):
        task = asyncio.create_task(holding())
        await asyncio.sleep(delay)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    await asyncio.sleep(0.2)  # a process which started wrote its identifier by now
    if started.exists() and (written := started.read_text()):
        assert await _gone(int(written))


@pytest.mark.asyncio
async def test_ending_lines_frees_the_reader_held_open_by_a_grandchild() -> None:
    grandchild: int | None = None
    try:
        async with ctx.scope("test"):
            async with _held(
                "import os, subprocess, sys\n"
                f"child = subprocess.Popen([sys.executable, '-c', '# {_MARK}\\n"
                "import time; time.sleep(60)'])\n"
                "print(child.pid, flush=True)\n"
                "os.close(1)\n"  # only the grandchild writes to the output now
                "sys.stdin.read()",
            ) as hold:
                grandchild = int(await asyncio.wait_for(hold.lines.next(), 5))
                pending = asyncio.create_task(hold.lines.next())
                await asyncio.sleep(0.1)
                assert not pending.done()

                hold.lines.end()

                assert await asyncio.wait_for(pending, 5) == b""
                assert _alive(grandchild)

            assert await _gone(grandchild)

    finally:
        if grandchild is not None:
            _killed(grandchild)


def _failing_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    # a stop of a real process does not fail - this one stops it, then reports a failure
    stop = haiway_processes._stop

    async def failing(running: Any) -> None:
        await stop(running)
        raise SubprocessException("Subprocess did not exit after SIGKILL")

    monkeypatch.setattr(haiway_processes, "_stop", failing)


@pytest.mark.asyncio
async def test_a_failed_stop_is_raised_when_the_body_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _failing_stop(monkeypatch)
    async with ctx.scope("test"):
        with pytest.raises(ProcessStopFailed, match="did not exit after SIGKILL"):
            async with _held(_STUBBORN, grace=0.2) as hold:
                await _ready(hold)

        assert not _alive(hold.process.pid)


@pytest.mark.asyncio
async def test_a_failed_stop_does_not_replace_the_failure_of_the_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _failing_stop(monkeypatch)
    async with ctx.scope("test"):
        with pytest.raises(ValueError, match="body failed"):
            async with _held(_STUBBORN, grace=0.2) as hold:
                await _ready(hold)
                raise ValueError("body failed")

        assert not _alive(hold.process.pid)


@pytest.mark.asyncio
async def test_a_failed_stop_does_not_replace_the_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _failing_stop(monkeypatch)
    entered = asyncio.Event()
    holds: list[ProcessHold] = []

    async def holding() -> None:
        async with _held(_STUBBORN, grace=0.2) as hold:
            holds.append(hold)
            await _ready(hold)
            entered.set()
            await asyncio.Event().wait()

    async with ctx.scope("test"):
        task = asyncio.create_task(holding())
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not _alive(holds[0].process.pid)


@pytest.mark.asyncio
async def test_a_failure_of_the_body_is_neither_a_start_nor_a_stop_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _failing_stop(monkeypatch)
    async with ctx.scope("test"):
        with pytest.raises(SubprocessException, match=r"^of the body$"):
            async with _held(_STUBBORN, grace=0.2) as hold:
                await _ready(hold)
                raise SubprocessException("of the body")


@pytest.mark.asyncio
async def test_a_released_process_writing_both_outputs_while_it_stops_is_not_blocked() -> None:
    # nobody but the hold reads the outputs once released - a process blocked on a full pipe
    # would not end at the end of its input, it would be terminated
    async with ctx.scope("test"):
        async with held_process(
            sys.executable,
            "-c",
            f"# {_MARK}\n"
            "import sys\n"
            "print('ready', flush=True)\n"
            "sys.stdin.read()\n"
            "sys.stdout.write('o' * (4 * 1024 * 1024))\n"
            "sys.stderr.write('e' * (4 * 1024 * 1024) + 'SECRET end')\n",
            environment={},
            directory=os.getcwd(),
            grace=5,
            output_limit=1024,
            secrets=("SECRET",),
        ) as hold:
            await _ready(hold)
            pending = asyncio.create_task(hold.lines.next())
            hold.release()

            assert await asyncio.wait_for(pending, 5) == b""
            assert await asyncio.wait_for(hold.process.wait(), 5) == 0
            await hold.ended(5)
            assert hold.stderr.text.endswith("*** end")
