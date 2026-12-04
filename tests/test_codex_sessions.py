import asyncio
import errno
from pathlib import Path
from uuid import UUID

import pytest
from haiway import ValidationError

from draive.codex._deadline import Deadline
from draive.codex.sessions import (
    CodexSessions,
    SessionRecord,
    read_session,
    save_session,
    session_lock,
)
from draive.utils._sessions import SessionStamp

THREAD = UUID("11111111-1111-4111-8111-111111111111")
OTHER_THREAD = UUID("22222222-2222-4222-8222-222222222222")
STAMP = SessionStamp.started("agent://first", THREAD, None)


def test_mapping_keys_are_stable_and_distinct_per_agent_and_thread() -> None:
    first = CodexSessions.identifier("agent://first", THREAD)
    assert first == CodexSessions.identifier("agent://first", THREAD)
    assert first != CodexSessions.identifier("agent://second", THREAD)
    assert first != CodexSessions.identifier("agent://first", OTHER_THREAD)
    assert str(UUID(first)) == first


def test_session_directory_cannot_be_empty() -> None:
    with pytest.raises(ValidationError):
        CodexSessions(state_directory="  ")


@pytest.mark.asyncio
async def test_same_key_waits_while_different_key_proceeds(tmp_path: Path) -> None:
    same_started = asyncio.Event()
    same_entered = asyncio.Event()
    other_entered = asyncio.Event()

    async def use_same_key() -> None:
        same_started.set()
        async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)):
            same_entered.set()

    async def use_other_key() -> None:
        async with session_lock(tmp_path, str(OTHER_THREAD), deadline=Deadline.after(30)):
            other_entered.set()

    same: asyncio.Task[None] | None = None
    other: asyncio.Task[None] | None = None
    try:
        async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)):
            same = asyncio.create_task(use_same_key())
            other = asyncio.create_task(use_other_key())
            await asyncio.wait_for(same_started.wait(), 2)
            await asyncio.wait_for(other_entered.wait(), 2)
            await asyncio.sleep(0.1)
            assert not same_entered.is_set()
        await asyncio.wait_for(asyncio.gather(same, other), 2)
        assert same_entered.is_set()
    finally:
        tasks = [task for task in (same, other) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_block_future_calls(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def wait_for_lock() -> None:
        started.set()
        async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)):
            pytest.fail("waiting task acquired the held lock")

    async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)):
        task = asyncio.create_task(wait_for_lock())
        await asyncio.wait_for(started.wait(), 2)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    async def acquire_again() -> None:
        async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)):
            pass

    await asyncio.wait_for(acquire_again(), 2)


@pytest.mark.asyncio
async def test_mapping_persists_across_session_objects(tmp_path: Path) -> None:
    first = CodexSessions(state_directory=str(tmp_path))
    key = first.identifier("agent://first", THREAD)
    async with session_lock(Path(first.state_directory), key, deadline=Deadline.after(30)) as path:
        assert (
            await read_session(
                path, tools_hash="t", instructions_hash="i", deadline=Deadline.after(30)
            )
            is None
        )
        await save_session(
            path,
            "native-thread",
            tools_hash="t",
            instructions_hash="i",
            stamp=STAMP,
            deadline=Deadline.after(30),
        )

    second = CodexSessions(state_directory=str(tmp_path))
    async with session_lock(
        Path(second.state_directory),
        second.identifier("agent://first", THREAD),
        deadline=Deadline.after(30),
    ) as path:
        assert await read_session(
            path, tools_hash="t", instructions_hash="i", deadline=Deadline.after(30)
        ) == SessionRecord("native-thread", False, STAMP)
        await save_session(
            path,
            "new-native-thread",
            tools_hash="t",
            instructions_hash="i",
            stamp=STAMP,
            deadline=Deadline.after(30),
        )

    async with session_lock(tmp_path, key, deadline=Deadline.after(30)) as path:
        assert await read_session(
            path, tools_hash="t", instructions_hash="i", deadline=Deadline.after(30)
        ) == SessionRecord("new-native-thread", False, STAMP)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents",
    ["not json", "null", "[]", "{}", '{"thread_id": ""}', '{"thread_id": 1}', '"thread-id"'],
)
async def test_invalid_mapping_is_rejected(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "mapping.json"
    path.write_text(contents)
    with pytest.raises(ValueError, match="stored Codex thread mapping is invalid"):
        await read_session(path, tools_hash="t", instructions_hash="i", deadline=Deadline.after(30))


@pytest.mark.asyncio
async def test_cancellation_during_open_closes_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import threading

    opened = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    original_open = os.open
    descriptors: list[int] = []

    def delayed_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        descriptor = original_open(path, flags, mode, dir_fd=dir_fd)
        descriptors.append(descriptor)
        opened.set()
        release.wait(5)
        finished.set()
        return descriptor

    monkeypatch.setattr(os, "open", delayed_open)

    async def acquire() -> None:
        async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)):
            pass

    task = asyncio.create_task(acquire())
    leaked = False
    try:
        assert await asyncio.to_thread(opened.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.to_thread(finished.wait, 2)
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.1)
        try:
            os.fstat(descriptors[0])
        except OSError as error:
            assert error.errno == errno.EBADF
        else:
            leaked = True
            pytest.fail("session descriptor remained open")
    finally:
        release.set()
        if leaked:
            os.close(descriptors[0])


@pytest.mark.asyncio
async def test_tool_fingerprint_persists_and_rejects_changes(tmp_path: Path) -> None:
    async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)) as path:
        await save_session(
            path,
            "native-thread",
            tools_hash="first-hash",
            instructions_hash="i",
            stamp=STAMP,
            deadline=Deadline.after(30),
        )
        assert await read_session(
            path, tools_hash="first-hash", instructions_hash="i", deadline=Deadline.after(30)
        ) == SessionRecord("native-thread", False, None)
        with pytest.raises(ValueError, match="start a new Draive thread"):
            await read_session(
                path,
                tools_hash="different-hash",
                instructions_hash="i",
                deadline=Deadline.after(30),
            )

    async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)) as path:
        assert await read_session(
            path, tools_hash="first-hash", instructions_hash="i", deadline=Deadline.after(30)
        ) == SessionRecord("native-thread", False, None)


@pytest.mark.asyncio
async def test_expired_deadline_starts_no_session_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mapping.json"
    path.write_text("{}")
    expired = Deadline.after(-1)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("worker started after the deadline")

    monkeypatch.setattr(Path, "read_text", unexpected)
    monkeypatch.setattr("draive.codex.sessions._save_session", unexpected)
    with pytest.raises(TimeoutError):
        await read_session(path, tools_hash="t", instructions_hash="i", deadline=expired)
    with pytest.raises(TimeoutError):
        await save_session(
            path, "id", tools_hash="t", instructions_hash="i", stamp=STAMP, deadline=expired
        )


@pytest.mark.asyncio
async def test_timed_out_save_cannot_replace_the_record_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import time

    path = tmp_path / "mapping.json"
    original = os.fsync

    def slow(descriptor: int) -> None:
        time.sleep(0.4)
        original(descriptor)

    monkeypatch.setattr(os, "fsync", slow)
    with pytest.raises(TimeoutError):
        await save_session(
            path,
            "id",
            tools_hash="t",
            instructions_hash="i",
            stamp=STAMP,
            deadline=Deadline.after(0.1),
        )
    await asyncio.sleep(0.6)
    assert not path.exists()
    assert not list(tmp_path.glob(".thread-*"))


@pytest.mark.asyncio
async def test_repeated_cancellation_keeps_waiting_for_the_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import threading

    started = threading.Event()
    release = threading.Event()
    original = os.replace

    def delayed_replace(source: str, destination: str | os.PathLike[str]) -> None:
        started.set()
        release.wait(5)
        original(source, destination)

    monkeypatch.setattr(os, "replace", delayed_replace)
    path = tmp_path / "thread.json"
    task = asyncio.create_task(
        save_session(
            path,
            "native",
            tools_hash="t",
            instructions_hash="i",
            stamp=STAMP,
            deadline=Deadline.after(30),
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)  # the caller starts waiting for the worker
        task.cancel()  # again, before anything else got to run
        await asyncio.sleep(0.1)
        assert not task.done()  # the session stays owned while the worker writes
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert await read_session(
            path, tools_hash="t", instructions_hash="i", deadline=Deadline.after(30)
        ) == SessionRecord("native", False, None)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_pending_flag_is_read_with_the_record(tmp_path: Path) -> None:
    async with session_lock(tmp_path, str(THREAD), deadline=Deadline.after(30)) as path:
        await save_session(
            path,
            "native-thread",
            tools_hash="t",
            instructions_hash="i",
            pending=True,
            stamp=STAMP,
            deadline=Deadline.after(30),
        )
        assert await read_session(
            path, tools_hash="t", instructions_hash="i", deadline=Deadline.after(30)
        ) == SessionRecord("native-thread", True, None)
