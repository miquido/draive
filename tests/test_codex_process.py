import asyncio
import os
import signal
import stat
import tomllib
from collections.abc import AsyncGenerator, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import IO, Any

import pytest
from haiway import BasicValue, SubprocessException, SubprocessMarker
from haiway.helpers import processes as haiway_processes

from draive.codex import process as codex_process
from draive.codex._commit import Commit
from draive.codex.process import CodexConnection, Turn, connect
from draive.codex.types import (
    CodexEnded,
    CodexFailed,
    CodexOutputTooLarge,
    CodexProtocolError,
    CodexTimedOut,
    CodexUnavailable,
)
from draive.utils._deadline import Deadline
from tests._codex_cli import directories_in, write_fake_codex


@asynccontextmanager
async def _connection(
    path: Path,
    *,
    scenario: str = "echo",
    settings: Mapping[str, BasicValue] | None = None,
    timeout: float = 10,
    limit: int = 100000,
    grace: float = 0.1,
    completed: bool = False,
) -> AsyncGenerator[CodexConnection]:
    async with connect(
        binary=write_fake_codex(path),
        directories=directories_in(path),
        settings=settings or {},
        environment={
            "SCENARIO": scenario,
            "CHILD": str(path / "child"),
            "LOG": str(path / "log"),
            **({"COMPLETED": "1"} if completed else {}),
        },
        deadline=Deadline.after(timeout),
        stop_grace=grace,
        max_output_bytes=limit,
        files={},
        marker=SubprocessMarker.fresh(),
    ) as connection:
        yield connection


@contextmanager
def _child_liveness(path: Path) -> Generator[int]:
    os.mkfifo(path / "child")
    descriptor = os.open(path / "child", os.O_RDONLY | os.O_NONBLOCK)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


async def _wait_for_child_exit(descriptor: int) -> None:
    async def wait() -> None:
        while True:
            try:
                assert os.read(descriptor, 1) == b""
                return
            except BlockingIOError:
                await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), 2)


@pytest.mark.asyncio
async def test_framing_settings_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret-parent")
    settings: Mapping[str, BasicValue] = {
        "one": {"nested key": ['a\n"b', True, 2, 1.5]},
        "two": False,
    }
    async with _connection(tmp_path, settings=settings) as connection:
        await connection.send({"text": "hello\nworld"})
        response: Mapping[str, Any] = await connection.receive()
        assert response["input"] == {"text": "hello\nworld"}
        arguments = response["arguments"]
        assert arguments == ["app-server", "--listen", "stdio://"]
        assert tomllib.loads((tmp_path / "config" / "config.toml").read_text()) == settings
        assert response["environment"]["HOME"] == str(tmp_path / "home")
        assert response["environment"]["CODEX_HOME"] == str(tmp_path / "config")
        assert response["environment"]["TMPDIR"] == str(tmp_path / "tmp")
        assert "OPENAI_API_KEY" not in response["environment"]
        assert response["directory"] == str(tmp_path)
        await connection.send({"second": 1})
        assert (await connection.receive())["input"] == {"second": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("crash", CodexFailed),
        ("malformed", CodexProtocolError),
        ("nonobject", CodexProtocolError),
        ("nested", CodexProtocolError),
        ("large", CodexOutputTooLarge),
    ],
)
async def test_bad_output(tmp_path: Path, scenario: str, error: type[Exception]) -> None:
    limit = 16000000 if scenario == "nested" else 1000
    async with _connection(tmp_path, scenario=scenario, limit=limit) as connection:
        with pytest.raises(error) as raised:
            await connection.receive()
        assert "secret" not in str(raised.value)


@pytest.mark.asyncio
async def test_process_exit_carries_exit_code_and_stderr_tail(tmp_path: Path) -> None:
    async with _connection(tmp_path, scenario="crash") as connection:
        with pytest.raises(CodexEnded) as raised:
            await connection.receive()
    assert raised.value.exit_code == 3
    assert raised.value.stderr == "secret stderr"
    assert "secret" not in str(raised.value)


@pytest.mark.asyncio
async def test_process_exit_ends_the_output_a_command_holds_open(tmp_path: Path) -> None:
    try:
        async with _connection(tmp_path, scenario="inherited", timeout=5) as connection:
            with pytest.raises(CodexEnded) as raised:
                await asyncio.wait_for(connection.receive(), 4)  # two drains of the output
        assert raised.value.exit_code == 3
    finally:
        _kill(tmp_path / "child.pid")


@pytest.mark.asyncio
async def test_stderr_tail_is_bounded_and_redacted(tmp_path: Path) -> None:
    async with _connection(tmp_path, scenario="stderr") as connection:
        connection.hide("SECRET-VALUE")
        await connection.send({"go": True})
        with pytest.raises(CodexEnded) as raised:
            await connection.receive()
    assert raised.value.exit_code == 3
    assert raised.value.stderr.endswith("*** tail-marker")
    assert "SECRET-VALUE" not in raised.value.stderr
    assert len(raised.value.stderr.encode()) <= 8 * 1024


@pytest.mark.asyncio
async def test_stderr_is_drained(tmp_path: Path) -> None:
    async with _connection(tmp_path, scenario="flood") as connection:
        await connection.send({"ok": True})
        assert (await asyncio.wait_for(connection.receive(), 5))["input"] == {"ok": True}


@pytest.mark.asyncio
async def test_timeout_while_consumer_stalled_kills_group(tmp_path: Path) -> None:
    with _child_liveness(tmp_path) as descriptor:
        async with _connection(tmp_path, scenario="hang", timeout=1.5) as connection:
            assert await connection.receive() == {"ready": True}
            await asyncio.sleep(1.9)
            assert connection.timed_out
            assert connection.deadline.remaining() == 0
            await _wait_for_child_exit(descriptor)
            with pytest.raises(CodexTimedOut):
                await connection.receive()


@pytest.mark.asyncio
async def test_timeout_stops_the_process_of_a_paused_consumer(tmp_path: Path) -> None:
    async def consuming() -> AsyncGenerator[None]:
        async with _connection(tmp_path, scenario="hang", timeout=1.0) as connection:
            assert await connection.receive() == {"ready": True}
            yield

    with _child_liveness(tmp_path) as descriptor:
        consumer = consuming()
        try:
            await anext(consumer)
            # never resumed - the deadline stops the process nonetheless
            await asyncio.sleep(1.0)
            await _wait_for_child_exit(descriptor)
        finally:
            await consumer.aclose()


@pytest.mark.asyncio
async def test_timeout_stops_the_process_of_a_paused_consumer_when_the_interrupt_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = CodexConnection._write

    async def failing(self: CodexConnection, message: Mapping[str, Any]) -> None:
        if message.get("method") == "turn/interrupt":
            raise RuntimeError("interrupt failed")
        await write(self, message)

    monkeypatch.setattr(CodexConnection, "_write", failing)

    async def consuming() -> AsyncGenerator[None]:
        async with _connection(tmp_path, scenario="hang", timeout=1.0) as connection:
            assert await connection.receive() == {"ready": True}
            connection.begin_turn(Turn("thread", "turn", None))
            yield

    with _child_liveness(tmp_path) as descriptor:
        consumer = consuming()
        try:
            await anext(consumer)
            # never resumed - the failed interrupt does not keep the process running
            await asyncio.sleep(1.0)
            await _wait_for_child_exit(descriptor)
        finally:
            with pytest.raises(RuntimeError, match="interrupt failed"):
                await consumer.aclose()


@pytest.mark.asyncio
async def test_cancellation_kills_group(tmp_path: Path) -> None:
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(tmp_path, scenario="hang") as connection:
            await connection.receive()
            ready.set()
            await connection.receive()

    with _child_liveness(tmp_path) as descriptor:
        task = asyncio.create_task(consume())
        await asyncio.wait_for(ready.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _wait_for_child_exit(descriptor)


@pytest.mark.asyncio
async def test_cumulative_output_limit(tmp_path: Path) -> None:
    async with _connection(tmp_path, scenario="plain", limit=7000) as connection:
        await connection.send({"text": "x" * 4000})
        await connection.receive()
        await connection.send({"text": "x" * 4000})
        with pytest.raises(CodexOutputTooLarge):
            await connection.receive()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
async def test_invalid_setting_values_are_rejected(tmp_path: Path, value: BasicValue) -> None:
    with pytest.raises(ValueError, match="Unsupported Codex setting"):
        async with _connection(tmp_path, settings={"invalid": value}):
            pass


@pytest.mark.asyncio
async def test_secret_settings_stay_in_private_config_file(tmp_path: Path) -> None:
    secret = "private-mcp-header-secret"
    settings: Mapping[str, BasicValue] = {
        "mcp_servers": {"example": {"headers": {"Authorization": secret}}}
    }
    async with _connection(tmp_path, settings=settings) as connection:
        await connection.send({})
        response = await connection.receive()
        assert secret not in str(response["arguments"])
        assert secret not in str(response["environment"])
        config = tmp_path / "config" / "config.toml"
        assert config.stat().st_mode & 0o777 == 0o600
        assert tomllib.loads(config.read_text()) == settings
    assert not config.exists()


@pytest.mark.asyncio
async def test_cancellation_during_config_write_removes_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    started = threading.Event()
    release = threading.Event()
    original = os.replace

    def delayed_replace(source: str, destination: str | os.PathLike[str]) -> None:
        started.set()
        release.wait(5)
        original(source, destination)

    monkeypatch.setattr(os, "replace", delayed_replace)

    async def open_connection() -> None:
        async with _connection(tmp_path, settings={"secret": "value"}):
            pass

    task = asyncio.create_task(open_connection())
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert not (tmp_path / "config" / "config.toml").exists()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_expired_deadline_during_config_staging_does_not_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    original = os.replace

    def delayed_replace(source: str, destination: str | os.PathLike[str]) -> None:
        time.sleep(0.1)
        original(source, destination)

    launched = tmp_path / "launched"
    binary = tmp_path / "codex"
    binary.write_text(f"#!/bin/sh\ntouch {launched}\n")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(os, "replace", delayed_replace)
    with pytest.raises(CodexTimedOut):
        async with connect(
            binary=str(binary),
            directories=directories_in(tmp_path),
            settings={},
            environment={},
            deadline=Deadline.after(0.03),
            stop_grace=0.1,
            max_output_bytes=1000,
            files={},
            marker=SubprocessMarker.fresh(),
        ):
            pass
    assert not launched.exists()
    assert not (tmp_path / "config" / "config.toml").exists()


def _log(path: Path) -> list[str]:
    return (path / "log").read_text().split() if (path / "log").exists() else []


@pytest.mark.asyncio
async def test_successful_run_closes_input_before_any_signal(tmp_path: Path) -> None:
    async with _connection(tmp_path, scenario="ordered", grace=2) as connection:
        assert await connection.receive() == {"ready": True}
    assert _log(tmp_path) == ["EOF"]


@pytest.mark.asyncio
async def test_cancellation_interrupts_the_active_turn_before_closing_input(
    tmp_path: Path,
) -> None:
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(tmp_path, scenario="interruptible", grace=2) as connection:
            await connection.receive()
            connection.begin_turn(Turn("thread", "turn", None))
            ready.set()
            await connection.receive()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _log(tmp_path) == ["interrupt", "EOF"]


@pytest.mark.asyncio
async def test_timeout_interrupts_the_active_turn_before_closing_input(tmp_path: Path) -> None:
    async with _connection(tmp_path, scenario="interruptible", timeout=1.0, grace=2) as connection:
        await connection.receive()
        connection.begin_turn(Turn("thread", "turn", None))
        with pytest.raises(CodexTimedOut):
            await connection.receive()
    assert _log(tmp_path) == ["interrupt", "EOF"]


@pytest.mark.asyncio
async def test_finished_turn_is_not_interrupted(tmp_path: Path) -> None:
    async with _connection(
        tmp_path, scenario="interruptible", grace=2, completed=True
    ) as connection:
        await connection.receive()
        connection.begin_turn(Turn("thread", "turn", None))
        assert (await connection.receive())["method"] == "turn/completed"
    assert _log(tmp_path) == ["EOF"]


@pytest.mark.asyncio
async def test_detached_command_is_killed_with_the_run(tmp_path: Path) -> None:
    # the command leads a session of its own, signalling the group of the app-server misses it
    with _child_liveness(tmp_path) as descriptor:
        async with _connection(tmp_path, scenario="detached") as connection:
            assert await connection.receive() == {"ready": True}
        await _wait_for_child_exit(descriptor)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["cancelled", "timed out"])
async def test_command_orphaned_by_the_interrupt_is_killed_with_the_run(
    tmp_path: Path, ending: str
) -> None:
    # the descendants are recorded before the interrupt, which orphans what the command detached
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(
            tmp_path, scenario="orphaning", grace=2, timeout=1.5 if ending == "timed out" else 10
        ) as connection:
            assert await connection.receive() == {"ready": True}
            connection.begin_turn(Turn("thread", "turn", None))
            ready.set()
            await connection.receive()

    with _child_liveness(tmp_path) as descriptor:
        try:
            task = asyncio.create_task(consume())
            await asyncio.wait_for(ready.wait(), 5)
            if ending == "cancelled":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(CodexTimedOut):
                    await task
            assert _log(tmp_path) == ["interrupt", "EOF"]
            await _wait_for_child_exit(descriptor)
        finally:
            _kill(tmp_path / "child.pid")


class _RecordedProcess:
    def __init__(self, process: Any, steps: list[str]) -> None:
        self._process = process
        self._steps = steps

    def __getattr__(self, name: str) -> Any:
        return getattr(self._process, name)

    async def snapshot(self) -> None:
        await self._process.snapshot()
        self._steps.append("snapshot")  # once taken


class _RecordedHold:
    def __init__(self, hold: Any, steps: list[str]) -> None:
        self._hold = hold
        self._steps = steps

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hold, name)

    @property
    def process(self) -> _RecordedProcess:
        return _RecordedProcess(self._hold.process, self._steps)

    def release(self) -> None:
        self._steps.append("release")
        self._hold.release()


def _record_stops(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    # the snapshot, the interrupt written and the release of the stop - leaving the hold
    # releases the process too, which is not recorded
    steps: list[str] = []
    held = codex_process.held_process
    write = CodexConnection._write

    async def writing(self: CodexConnection, message: Mapping[str, Any]) -> None:
        if message.get("method") == "turn/interrupt":
            steps.append("interrupt")
        await write(self, message)

    @asynccontextmanager
    async def recording(*arguments: Any, **options: Any) -> AsyncGenerator[Any]:
        async with held(*arguments, **options) as hold:
            yield _RecordedHold(hold, steps)

    monkeypatch.setattr(codex_process, "held_process", recording)
    monkeypatch.setattr(CodexConnection, "_write", writing)
    return steps


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["cancelled", "timed out"])
async def test_an_answered_interrupt_releases_the_process_before_the_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    steps = _record_stops(monkeypatch)
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(
            tmp_path,
            scenario="interruptible",
            grace=5,
            timeout=1.0 if ending == "timed out" else 10,
        ) as connection:
            await connection.receive()
            connection.begin_turn(Turn("thread", "turn", None))
            ready.set()
            await connection.receive()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), 5)
    started = asyncio.get_running_loop().time()
    if ending == "cancelled":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(CodexTimedOut):
            await task
    assert asyncio.get_running_loop().time() - started < 3  # the turn ended within the grace
    assert steps == ["snapshot", "interrupt", "release"]
    assert _log(tmp_path) == ["interrupt", "EOF"]


@pytest.mark.asyncio
async def test_an_unanswered_interrupt_releases_the_process_after_the_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _record_stops(monkeypatch)
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(tmp_path, scenario="ordered", grace=1.0) as connection:
            await connection.receive()
            connection.begin_turn(Turn("thread", "turn", None))
            ready.set()
            await connection.receive()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), 5)
    started = asyncio.get_running_loop().time()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert asyncio.get_running_loop().time() - started >= 0.9  # the whole grace
    assert steps == ["snapshot", "interrupt", "release"]
    assert _log(tmp_path) == ["EOF"]  # then the input was closed, no signal was needed


@pytest.mark.asyncio
async def test_a_stop_begun_by_the_deadline_is_waited_for_and_not_begun_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _record_stops(monkeypatch)
    started = asyncio.get_running_loop().time()
    # the deadline leaves the start time to answer, also under load
    async with _connection(tmp_path, scenario="ordered", timeout=1.5, grace=1.0) as connection:
        await connection.receive()
        connection.begin_turn(Turn("thread", "turn", None))
        with pytest.raises(CodexTimedOut):
            await connection.receive()
        # left within the grace of the stop the deadline began
    assert asyncio.get_running_loop().time() - started >= 2.4
    assert steps == ["snapshot", "interrupt", "release"]
    assert _log(tmp_path) == ["EOF"]


@pytest.mark.asyncio
async def test_cancelling_again_during_the_stop_lets_it_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _record_stops(monkeypatch)
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(tmp_path, scenario="ordered", grace=1.0) as connection:
            await connection.receive()
            connection.begin_turn(Turn("thread", "turn", None))
            ready.set()
            await connection.receive()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), 5)
    started = asyncio.get_running_loop().time()
    task.cancel()
    await asyncio.sleep(0.3)  # the turn is interrupted, its grace runs
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert asyncio.get_running_loop().time() - started >= 0.9  # not cut short
    assert steps == ["snapshot", "interrupt", "release"]
    assert _log(tmp_path) == ["EOF"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [OSError, ValueError, RuntimeError])
async def test_a_failing_interrupt_releases_the_process_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    write = CodexConnection._write

    async def failing(self: CodexConnection, message: Mapping[str, Any]) -> None:
        if message.get("method") == "turn/interrupt":
            raise error("interrupt failed")
        await write(self, message)

    monkeypatch.setattr(CodexConnection, "_write", failing)

    async def run() -> None:
        async with _connection(tmp_path, scenario="ordered", grace=5) as connection:
            await connection.receive()
            connection.begin_turn(Turn("thread", "turn", None))

    started = asyncio.get_running_loop().time()
    if error is RuntimeError:  # not a failure of writing, it is the outcome of the stop
        with pytest.raises(RuntimeError, match="interrupt failed"):
            await run()
    else:
        await run()
    assert asyncio.get_running_loop().time() - started < 3
    assert _log(tmp_path) == ["EOF"]


@pytest.mark.asyncio
async def test_a_failing_snapshot_fails_the_stop_and_releases_the_process_without_an_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps = _record_stops(monkeypatch)

    async def failing(self: Any) -> None:
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(_RecordedProcess, "snapshot", failing)
    started = asyncio.get_running_loop().time()
    with pytest.raises(RuntimeError, match="snapshot failed"):
        async with _connection(tmp_path, scenario="ordered", grace=5) as connection:
            await connection.receive()
            connection.begin_turn(Turn("thread", "turn", None))
    assert asyncio.get_running_loop().time() - started < 3
    assert steps == ["release"]
    assert _log(tmp_path) == ["EOF"]


@pytest.mark.asyncio
@pytest.mark.parametrize("turn", ["none", "ended", "running"])
async def test_only_a_running_turn_is_recorded_and_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turn: str
) -> None:
    steps = _record_stops(monkeypatch)
    async with _connection(
        tmp_path, scenario="interruptible", grace=5, completed=turn == "ended"
    ) as connection:
        await connection.receive()
        if turn != "none":
            connection.begin_turn(Turn("thread", "turn", None))
        if turn == "ended":
            assert (await connection.receive())["method"] == "turn/completed"
    expected = ["snapshot", "interrupt", "release"] if turn == "running" else ["release"]
    assert steps == expected


def _kill(identifier: Path) -> None:
    if identifier.exists():
        try:
            os.kill(int(identifier.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.asyncio
async def test_missing_executable_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(CodexUnavailable, match="ENOENT") as raised:
        async with connect(
            binary=str(tmp_path / "missing" / "codex"),
            directories=directories_in(tmp_path),
            settings={},
            environment={"SECRET": "value"},
            deadline=Deadline.after(5),
            stop_grace=0.1,
            max_output_bytes=1000,
            files={},
            marker=SubprocessMarker.fresh(),
        ):
            pytest.fail("connected")
    assert str(tmp_path) not in str(raised.value)
    assert "value" not in str(raised.value)
    assert not (tmp_path / "config" / "config.toml").exists()


def _failing_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    # a stop of a real process does not fail - this one stops it, then reports a failure
    stop = haiway_processes._stop

    async def failing(running: Any) -> None:
        await stop(running)
        raise SubprocessException("Subprocess did not exit after SIGKILL")

    monkeypatch.setattr(haiway_processes, "_stop", failing)


@pytest.mark.asyncio
async def test_failed_stop_after_a_successful_run_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _failing_stop(monkeypatch)
    with pytest.raises(CodexUnavailable, match=r"^Unable to stop the Codex process$"):
        async with _connection(tmp_path) as connection:
            await connection.send({"ok": True})
            assert (await connection.receive())["input"] == {"ok": True}
    assert not (tmp_path / "config" / "config.toml").exists()


@pytest.mark.asyncio
async def test_failed_stop_after_a_failed_run_keeps_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _failing_stop(monkeypatch)
    with pytest.raises(CodexEnded):
        async with _connection(tmp_path, scenario="crash") as connection:
            await connection.receive()


@pytest.mark.asyncio
async def test_failed_stop_after_a_cancelled_run_keeps_the_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _failing_stop(monkeypatch)
    ready = asyncio.Event()

    async def consume() -> None:
        async with _connection(tmp_path, scenario="ordered") as connection:
            await connection.receive()
            ready.set()
            await connection.receive()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["stopped", "failing"])
async def test_run_failing_with_a_process_error_of_its_own_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    # a failure of the run is never mistaken for a failure to stop its process
    if stop == "failing":
        _failing_stop(monkeypatch)
    with pytest.raises(SubprocessException, match=r"^of the run$"):
        async with _connection(tmp_path):
            raise SubprocessException("of the run")


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["replace", "remove"])
async def test_configuration_file_errors_are_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    def failure(*args: object, **kwargs: object) -> None:
        raise OSError("private path detail")

    monkeypatch.setattr(os, "replace" if failing == "replace" else "unlink", failure)
    with pytest.raises(CodexUnavailable) as raised:
        async with _connection(tmp_path):
            pass
    assert "private" not in str(raised.value)


@pytest.mark.asyncio
async def test_unencodable_configuration_is_typed(tmp_path: Path) -> None:
    with pytest.raises(CodexUnavailable):
        async with _connection(tmp_path, settings={"key": "\ud800"}):
            pass


@pytest.mark.asyncio
async def test_turn_completed_before_begin_turn_is_not_interrupted(tmp_path: Path) -> None:
    started = asyncio.get_running_loop().time()
    async with _connection(tmp_path, scenario="interruptible", grace=5, completed=True) as conn:
        await conn.receive()
        await asyncio.sleep(0.3)  # the output pump reads the end of the turn meanwhile
        conn.begin_turn(Turn("thread", "turn", None))
    assert _log(tmp_path) == ["EOF"]
    assert asyncio.get_running_loop().time() - started < 3


@pytest.mark.asyncio
async def test_turn_begun_after_the_output_ended_is_not_interrupted(tmp_path: Path) -> None:
    started = asyncio.get_running_loop().time()
    async with _connection(tmp_path, scenario="closed", grace=5) as connection:
        with pytest.raises(CodexFailed):
            await connection.receive()  # the output ended while the process still listens
        connection.begin_turn(Turn("thread", "turn", None))
    assert _log(tmp_path) == ["EOF"]
    assert asyncio.get_running_loop().time() - started < 3


@pytest.mark.asyncio
async def test_abandoned_config_write_never_lands_in_the_reused_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    started = threading.Event()
    release = threading.Event()
    original = os.fdopen

    def delayed_fdopen(descriptor: int, mode: str, *, encoding: str) -> IO[str]:
        started.set()
        release.wait(5)
        return original(descriptor, mode, encoding=encoding)

    monkeypatch.setattr(os, "fdopen", delayed_fdopen)
    config = tmp_path / "config"
    try:
        with pytest.raises(CodexTimedOut):
            async with _connection(tmp_path, timeout=0.2):
                pass
        assert started.is_set()
        # the next run of the session already owns the directory while the worker still waits
        (config / "config.toml").write_text("next = true\n")
        release.set()
        await asyncio.to_thread(_until_quiet, config)
        assert (config / "config.toml").read_text() == "next = true\n"
        assert [path.name for path in config.iterdir()] == ["config.toml"]
    finally:
        release.set()


@pytest.mark.asyncio
async def test_abandoned_config_write_failing_later_is_not_left_unretrieved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import threading

    release = threading.Event()
    original = codex_process._write_config

    def stalled(directory: str, files: Mapping[str, str], commit: Commit) -> None:
        release.wait(5)
        original(directory, files, commit)

    monkeypatch.setattr(codex_process, "_write_config", stalled)
    unhandled: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: unhandled.append(context))
    directory = tmp_path / "root" / "config"
    directory.mkdir(parents=True)
    try:
        with pytest.raises(CodexTimedOut):  # given up while the worker waits
            await codex_process._stage(
                str(directory), {"config.toml": "x = 1\n"}, deadline=Deadline.after(0.05)
            )

        (worker,) = (
            task for task in asyncio.all_tasks() if task.get_coro().__qualname__ == "to_thread"
        )
        directory.rmdir()  # the run removed its directories meanwhile, the worker fails then
        directory.parent.rmdir()
        release.set()
        await asyncio.wait((worker,))
        del worker
        gc.collect()  # a failure nobody retrieved is reported once its task is collected
        assert unhandled == []

    finally:
        release.set()


@pytest.mark.asyncio
async def test_config_write_failing_after_a_cancellation_is_not_left_unretrieved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import threading

    release = threading.Event()
    original = codex_process._write_config

    def stalled(directory: str, files: Mapping[str, str], commit: Commit) -> None:
        release.wait(5)
        original(directory, files, commit)

    monkeypatch.setattr(codex_process, "_write_config", stalled)
    unhandled: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: unhandled.append(context))
    directory = tmp_path / "root" / "config"
    directory.mkdir(parents=True)
    try:
        staging = asyncio.create_task(
            codex_process._stage(
                str(directory), {"config.toml": "x = 1\n"}, deadline=Deadline.after(10)
            )
        )
        await asyncio.sleep(0.1)  # the worker waits
        staging.cancel()
        await asyncio.sleep(0.05)  # the staging waits for the worker it abandoned
        directory.rmdir()  # the run removed its directories meanwhile, the worker fails then
        directory.parent.rmdir()
        release.set()
        # not awaited - the traceback of the cancellation raised again would keep the worker
        await asyncio.wait((staging,))
        assert staging.cancelled()
        del staging
        gc.collect()  # a failure nobody retrieved is reported once its task is collected
        assert unhandled == []

    finally:
        release.set()


def _until_quiet(directory: Path) -> None:
    import time

    deadline = time.monotonic() + 3
    while any(path.name.startswith(".config-") for path in directory.iterdir()):
        assert time.monotonic() < deadline, "the abandoned worker did not finish"
        time.sleep(0.02)
