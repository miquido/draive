import asyncio
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress

import pytest

from draive.utils.processes import (
    ProcessIdentity,
    ProcessReaper,
    descendant_processes,
    marked_processes,
)

_MARKER = "DRAIVE_TEST_RUN"
_TREE = """\
import os, subprocess, sys, time
# a child in the same group, a child in its own session and a grandchild in its own session
# below an intermediate process which stays alive
subprocess.Popen(["/bin/sleep", "60"])
subprocess.Popen(["/bin/sleep", "61"], start_new_session=True)
subprocess.Popen([
    sys.executable,
    "-c",
    "import subprocess, time; "
    "subprocess.Popen(['/bin/sleep', '62'], start_new_session=True); time.sleep(60)",
])
print("ready", flush=True)
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    status = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return bool(status) and not status.startswith("Z")


async def _until(condition: Callable[[], bool], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.02)


@contextmanager
def _tree(value: str) -> Generator[subprocess.Popen[str]]:
    process = subprocess.Popen(
        [sys.executable, "-c", _TREE],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env={**os.environ, _MARKER: value},
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        yield process
    finally:
        for identity in descendant_processes(process.pid):
            with suppress(ProcessLookupError):
                os.kill(identity.pid, signal.SIGKILL)
        process.kill()
        process.wait()


def _sleepers(root: int) -> list[int]:
    return [
        identity.pid
        for identity in descendant_processes(root)
        if subprocess.run(
            ["ps", "-o", "command=", "-p", str(identity.pid)],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.startswith("/bin/sleep")
    ]


@pytest.mark.asyncio
async def test_descendants_include_detached_session_leaders() -> None:
    with _tree("descendants") as process:
        await _until(lambda: len(_sleepers(process.pid)) >= 3)
        found = {identity.pid: identity for identity in descendant_processes(process.pid)}
        leaders = [identity for identity in found.values() if identity.pgid == identity.pid]
        assert len([pid for pid in _sleepers(process.pid) if found[pid].pgid == pid]) == 2
        assert leaders
        assert all(identity.pgid != os.getpgrp() for identity in found.values())
        assert os.getpid() not in found
        assert process.pid not in found


@pytest.mark.asyncio
async def test_reaper_kills_snapshot_after_root_exit() -> None:
    with _tree("reaper") as process:
        await _until(lambda: len(_sleepers(process.pid)) >= 3)
        reaper = ProcessReaper(process.pid, marker=(_MARKER, "reaper"))
        await reaper.snapshot()
        # identities are kept before the root exits, the victims are cleaned up independently
        # of the reaper under test
        victims = {identity.pid: identity for identity in descendant_processes(process.pid)}
        sleepers = _sleepers(process.pid)
        try:
            process.kill()
            process.wait()
            await _until(lambda: all(_alive(pid) for pid in sleepers))  # orphaned and alive
            await reaper.kill()
            await _until(lambda: not any(_alive(pid) for pid in sleepers))
        finally:
            for identity in victims.values():
                with suppress(ProcessLookupError, PermissionError):
                    os.kill(identity.pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_reaper_ignores_reused_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeper = subprocess.Popen(["/bin/sleep", "60"])
    try:
        # the snapshot describes another process which once held this identifier
        def descendants(root: int, /) -> list[ProcessIdentity]:
            return [ProcessIdentity(pid=sleeper.pid, pgid=sleeper.pid, started=1)]

        monkeypatch.setattr("draive.utils.processes.descendant_processes", descendants)
        reaper = ProcessReaper(os.getpid())
        await reaper.snapshot()
        await reaper.kill()
        assert sleeper.poll() is None
    finally:
        sleeper.kill()
        sleeper.wait()


@pytest.mark.asyncio
async def test_reaper_keeps_the_latest_identity_of_a_reused_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeper = subprocess.Popen(["/bin/sleep", "60"])
    try:
        current = next(
            identity for identity in _descendants_of_self() if identity.pid == sleeper.pid
        )
        snapshots = iter(
            (
                # an earlier process which held this identifier
                [ProcessIdentity(pid=sleeper.pid, pgid=sleeper.pid, started=1)],
                [current],
            )
        )

        def descendants(root: int, /) -> list[ProcessIdentity]:
            return next(snapshots)

        monkeypatch.setattr("draive.utils.processes.descendant_processes", descendants)
        reaper = ProcessReaper(os.getpid())
        await reaper.snapshot()
        await reaper.snapshot()
        await reaper.kill()
        await _until(lambda: sleeper.poll() is not None)
    finally:
        sleeper.kill()
        sleeper.wait()


def _descendants_of_self() -> list[ProcessIdentity]:
    return list(descendant_processes(os.getpid()))


@pytest.mark.skipif(sys.platform != "linux", reason="environment markers need /proc")
@pytest.mark.asyncio
async def test_marked_processes_found_on_linux() -> None:
    with _tree("marked") as process:
        await _until(lambda: len(marked_processes(_MARKER, "marked")) >= 3)
        found = {identity.pid: identity for identity in marked_processes(_MARKER, "marked")}
        assert process.pid in found
        assert found[process.pid].pgid == process.pid
        assert found[process.pid].started > 0
        assert os.getpid() not in found


def test_marked_processes_are_not_reported_on_macos() -> None:
    if sys.platform != "darwin":
        pytest.skip("macOS only behavior")
    with _tree("hidden"):
        assert marked_processes(_MARKER, "hidden") == ()


@pytest.mark.asyncio
async def test_reaper_records_nothing_once_root_identifier_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _tree("reused") as process:
        await _until(lambda: len(_sleepers(process.pid)) >= 3)
        reaper = ProcessReaper(process.pid)
        # the identifier now belongs to a process which started later

        def later(pid: int) -> ProcessIdentity:
            return ProcessIdentity(pid=pid, pgid=pid, started=1)

        monkeypatch.setattr("draive.utils.processes._identity", later)
        await reaper.snapshot()
        await reaper.kill()
        assert all(_alive(pid) for pid in _sleepers(process.pid))
