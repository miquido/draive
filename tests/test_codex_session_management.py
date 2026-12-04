import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import ctx

from draive.codex._deadline import Deadline
from draive.codex.agent import codex_agent
from draive.codex.client import Codex
from draive.codex.credentials import CodexApiKey
from draive.codex.exceptions import (
    CodexSessionBusy,
    CodexSessionExists,
    CodexSessionMissing,
    CodexUnavailable,
)
from draive.codex.sessions import CodexSessions, save_session, session_lock, session_place
from draive.utils._sessions import SessionStamp
from tests._codex_agent_cli import write_fake_agent_codex
from tests.test_codex_agent import _config  # pyright: ignore[reportPrivateUsage]

AGENT = "agent://codex/one"
OTHER_AGENT = "agent://codex/two"

# root bypasses the mode of a file, so a mode 000 does not make anything unreadable for it
_NEEDS_PERMISSIONS = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")


async def _stored(
    state: Path,
    agent_uri: str = AGENT,
    thread: UUID | None = None,
    *,
    pending: bool = False,
) -> UUID:
    thread = thread or uuid4()
    key = CodexSessions.identifier(agent_uri, thread)
    place = session_place(state, key)
    async with session_lock(state, key, deadline=Deadline.after(30)) as record:
        await save_session(
            record,
            "native-thread",
            tools_hash="tools",
            instructions_hash="instructions",
            stamp=SessionStamp.started(agent_uri, thread, None),
            pending=pending,
            deadline=Deadline.after(30),
        )

    home = place.root / "codex"
    (home / "sessions").mkdir(parents=True)
    (home / "sessions" / "rollout.jsonl").write_text(
        json.dumps({"cwd": str(place.root / "workspace"), "text": "history"})
    )
    for name in ("state_5.sqlite", "state_5.sqlite-wal", "logs_1.sqlite"):
        (home / name).write_text("database")

    (home / "config.toml").write_text("model = 'x'")
    for name in ("tmp", "shell-tmp"):
        (place.root / name).mkdir()
        (place.root / name / "scratch").write_text("scratch")

    workspace = place.root / "workspace"
    (workspace / "tmp").mkdir(parents=True)
    (workspace / "tmp" / "keep").write_text("keep")
    (workspace / "data.sqlite").write_text("project data")
    return thread


def _path_of(source: object) -> str:
    # copytree hands entries of scandir, copies of single files get paths
    path: object = getattr(source, "path", source)
    assert isinstance(path, str)
    return path


def _sessions(state: Path) -> CodexSessions:
    return CodexSessions(state_directory=str(state))


@pytest.mark.asyncio
async def test_a_run_records_its_thread_and_keeps_the_time_of_creation(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    state = tmp_path / "state"
    sessions = _sessions(state)
    thread = uuid4()
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        agent = codex_agent("record", sessions=sessions, config=_config(tmp_path))
        _ = [chunk async for chunk in agent.call(thread=thread, input="hi")]
        (first,) = await sessions.threads()
        _ = [chunk async for chunk in agent.call(thread=thread, input="again")]
        (second,) = await sessions.threads()

    record = state / "threads" / f"{sessions.identifier(agent.identity.uri, thread)}.json"
    content = json.loads(record.read_text())
    assert {"agent_uri", "thread", "created", "updated", "thread_id", "pending"} <= set(content)
    assert (first.agent_uri, first.thread) == (agent.identity.uri, thread)
    assert second.created == first.created
    assert second.updated >= first.updated


@pytest.mark.asyncio
async def test_threads_lists_genuine_records_of_an_agent_newest_first(tmp_path: Path) -> None:
    state = tmp_path / "state"
    first = await _stored(state)
    await asyncio.sleep(0.01)
    second = await _stored(state)
    other = await _stored(state, OTHER_AGENT)
    sessions = _sessions(state)
    async with ctx.scope("test"):
        assert [info.thread for info in await sessions.threads(AGENT)] == [second, first]
        assert {info.thread for info in await sessions.threads()} == {first, second, other}


@pytest.mark.asyncio
async def test_threads_skips_records_which_are_not_their_own(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    threads = state / "threads"
    record = threads / f"{CodexSessions.identifier(AGENT, thread)}.json"
    (threads / f"{uuid4()}.json").write_text(record.read_text())  # a copy of another thread
    (threads / f"{uuid4()}.json").write_text("not json")
    (threads / f"{uuid4()}.json").write_text('{"thread_id": "x"}')  # no stamp
    async with ctx.scope("test"):
        assert [info.thread for info in await _sessions(state).threads()] == [thread]


@pytest.mark.asyncio
async def test_threads_of_a_missing_state_directory_is_empty(tmp_path: Path) -> None:
    async with ctx.scope("test"):
        assert await _sessions(tmp_path / "missing").threads() == ()

    assert not (tmp_path / "missing").exists()


@pytest.mark.asyncio
async def test_delete_removes_the_session_and_is_idempotent(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    kept = await _stored(state)
    outside = tmp_path / "configured"
    outside.mkdir()
    (outside / "file").write_text("x")
    place = session_place(state, CodexSessions.identifier(AGENT, thread))
    (place.root / "workspace" / "link").symlink_to(outside)
    sessions = _sessions(state)
    for _ in range(2):
        await sessions.delete(AGENT, thread)

    assert not place.root.exists()
    assert not place.record.exists()
    assert not place.lock.exists()
    assert (outside / "file").read_text() == "x"
    async with ctx.scope("test"):
        assert [info.thread for info in await sessions.threads()] == [kept]


@pytest.mark.asyncio
async def test_delete_of_nothing_creates_nothing(tmp_path: Path) -> None:
    await _sessions(tmp_path / "state").delete(AGENT, uuid4())
    assert not (tmp_path / "state").exists()


@pytest.mark.asyncio
async def test_delete_waits_for_the_lock_and_is_busy_after_the_timeout(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    key = CodexSessions.identifier(AGENT, thread)
    place = session_place(state, key)
    async with session_lock(state, key, deadline=Deadline.after(30)):
        with pytest.raises(CodexSessionBusy):
            await _sessions(state).delete(AGENT, thread, timeout=0.1)

        assert place.root.exists()
        deleting = asyncio.create_task(_sessions(state).delete(AGENT, thread))
        await asyncio.sleep(0.2)
        assert not deleting.done()

    await asyncio.wait_for(deleting, 5)
    assert not place.root.exists()


@pytest.mark.asyncio
async def test_fork_copies_the_native_home_without_its_database(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    sessions = _sessions(state)
    source = session_place(state, CodexSessions.identifier(AGENT, thread))
    os.mkfifo(source.root / "workspace" / "pipe")
    into = uuid4()
    info = await sessions.fork(AGENT, thread, into=into)
    destination = session_place(state, CodexSessions.identifier(AGENT, into))

    assert (info.agent_uri, info.thread) == (AGENT, into)
    record = json.loads(destination.record.read_text())
    original = json.loads(source.record.read_text())
    assert record["thread_id"] == original["thread_id"]  # the same native thread
    assert record["pending"] is False
    assert record["tools_hash"] == original["tools_hash"]
    assert record["instructions_hash"] == original["instructions_hash"]
    assert record["thread"] == str(into)
    home = destination.root / "codex"
    rollout = (home / "sessions" / "rollout.jsonl").read_text()
    assert source.identifier not in rollout  # the rollout points at the root of its own thread
    assert str(destination.root / "workspace") in rollout
    assert (home / "config.toml").is_file()
    assert [path.name for path in home.glob("*.sqlite*")] == []
    assert not (destination.root / "tmp").exists()
    assert not (destination.root / "shell-tmp").exists()
    assert (destination.root / "workspace" / "tmp" / "keep").read_text() == "keep"
    assert (destination.root / "workspace" / "data.sqlite").read_text() == "project data"
    assert not (destination.root / "workspace" / "pipe").exists()
    # the source is untouched
    assert (source.root / "codex" / "state_5.sqlite").exists()
    assert (source.root / "tmp" / "scratch").exists()
    assert [path.name for path in (state / "runs").glob(".*")] == []
    async with ctx.scope("test"):
        assert {item.thread for item in await sessions.threads()} == {thread, into}


@pytest.mark.asyncio
async def test_fork_needs_a_started_thread(tmp_path: Path) -> None:
    state = tmp_path / "state"
    sessions = _sessions(state)
    with pytest.raises(CodexSessionMissing):  # nothing stored
        await sessions.fork(AGENT, uuid4())

    assert not state.exists()
    pending = await _stored(state, pending=True)
    with pytest.raises(CodexSessionMissing):
        await sessions.fork(AGENT, pending)

    other = await _stored(state, OTHER_AGENT)
    with pytest.raises(CodexSessionMissing):  # a thread belongs to its agent
        await sessions.fork(AGENT, other)


@pytest.mark.asyncio
async def test_fork_never_replaces_a_session(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    taken = await _stored(state)
    sessions = _sessions(state)
    with pytest.raises(CodexSessionExists):
        await sessions.fork(AGENT, thread, into=taken)

    with pytest.raises(CodexSessionExists):
        await sessions.fork(AGENT, thread, into=thread)

    into = uuid4()
    session_place(state, CodexSessions.identifier(AGENT, into)).root.mkdir()
    with pytest.raises(CodexSessionExists):  # a root without a record is a session of the thread
        await sessions.fork(AGENT, thread, into=into)


@pytest.mark.asyncio
async def test_fork_is_busy_when_a_lock_is_not_released_in_time(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    into = uuid4()
    for held in (thread, into):
        async with session_lock(
            state, CodexSessions.identifier(AGENT, held), deadline=Deadline.after(30)
        ):
            with pytest.raises(CodexSessionBusy):
                await _sessions(state).fork(AGENT, thread, into=into, timeout=0.1)

    destination = session_place(state, CodexSessions.identifier(AGENT, into))
    assert not destination.root.exists()
    await _sessions(state).fork(AGENT, thread, into=into)


@pytest.mark.asyncio
async def test_a_failed_fork_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    state = tmp_path / "state"
    thread = await _stored(state)
    sessions = _sessions(state)
    into = uuid4()
    copy = shutil.copyfile

    def failing(source: Any, destination: Any, **kwargs: Any) -> Any:
        name: str = _path_of(source)
        if name.endswith("rollout.jsonl"):
            raise OSError(5, "Input/output error")

        return copy(source, destination, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", failing)
    with pytest.raises(CodexUnavailable):
        await sessions.fork(AGENT, thread, into=into)

    monkeypatch.undo()
    destination = session_place(state, CodexSessions.identifier(AGENT, into))
    assert [path.name for path in (state / "runs").glob(".*")] == []
    assert not destination.root.exists()
    assert not destination.record.exists()
    await sessions.fork(AGENT, thread, into=into)  # the locks were released


@pytest.mark.asyncio
async def test_a_cancelled_fork_removes_its_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    state = tmp_path / "state"
    thread = await _stored(state)
    sessions = _sessions(state)
    copying, release = threading.Event(), threading.Event()
    into = uuid4()
    copy = shutil.copyfile

    def waiting(source: Any, destination: Any, **kwargs: Any) -> Any:
        name: str = _path_of(source)
        if name.endswith("rollout.jsonl"):
            copying.set()  # the copy is being made
            release.wait(5)

        return copy(source, destination, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", waiting)
    forking = asyncio.create_task(sessions.fork(AGENT, thread, into=into))
    assert await asyncio.to_thread(copying.wait, 5)  # cancelled once the copy has started
    forking.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await forking

    monkeypatch.undo()
    destination = session_place(state, CodexSessions.identifier(AGENT, into))
    assert [path.name for path in (state / "runs").glob(".*")] == []
    assert not destination.root.exists()
    assert not destination.record.exists()
    await sessions.fork(AGENT, thread, into=into)  # the locks were released


@_NEEDS_PERMISSIONS
@pytest.mark.asyncio
async def test_unreadable_storage_is_unavailable_and_a_missing_one_is_empty(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    sessions = _sessions(state)
    threads = state / "threads"
    threads.chmod(0o000)
    try:
        async with ctx.scope("test"):
            with pytest.raises(CodexUnavailable):
                await sessions.threads()

        with pytest.raises(CodexUnavailable):
            await sessions.fork(AGENT, thread)

    finally:
        threads.chmod(0o700)

    blocked = tmp_path / "blocked"
    blocked.mkdir()
    blocked.chmod(0o000)
    try:
        with pytest.raises(CodexUnavailable):
            await _sessions(blocked / "state").delete(AGENT, thread)

    finally:
        blocked.chmod(0o700)


@_NEEDS_PERMISSIONS
@pytest.mark.asyncio
async def test_an_unreadable_record_is_unavailable(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    record = session_place(state, CodexSessions.identifier(AGENT, thread)).record
    record.chmod(0o000)
    try:
        with pytest.raises(CodexUnavailable):
            await _sessions(state).fork(AGENT, thread)

        async with ctx.scope("test"):
            with pytest.raises(CodexUnavailable):
                await _sessions(state).threads()

    finally:
        record.chmod(0o600)


@pytest.mark.asyncio
async def test_fork_copies_what_the_agent_made_unreadable(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    source = session_place(state, CodexSessions.identifier(AGENT, thread))
    secret = source.root / "workspace" / "private"
    secret.mkdir()
    (secret / "file").write_text("kept")
    (secret / "file").chmod(0o000)
    secret.chmod(0o000)
    into = uuid4()
    await _sessions(state).fork(AGENT, thread, into=into)
    destination = session_place(state, CodexSessions.identifier(AGENT, into))
    assert (destination.root / "workspace" / "private" / "file").read_text() == "kept"


@pytest.mark.asyncio
async def test_failed_calls_leave_no_lock_files(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    sessions = _sessions(state)
    missing, into = uuid4(), uuid4()
    with pytest.raises(CodexSessionMissing):
        await sessions.fork(AGENT, missing, into=into)

    for identifier in (missing, into):
        place = session_place(state, CodexSessions.identifier(AGENT, identifier))
        assert not place.lock.exists()

    taken = await _stored(state)
    with pytest.raises(CodexSessionExists):
        await sessions.fork(AGENT, thread, into=taken)


@pytest.mark.asyncio
async def test_temporaries_of_dead_processes_are_swept(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    dead = 2**22 + 12345  # beyond any pid in use
    (state / "runs" / f".fork-{dead}-abc").mkdir()
    (state / "threads" / f".thread-{dead}-abc").write_text("{}")
    live = state / "threads" / f".thread-{os.getpid()}-abc"
    live.write_text("{}")
    await _sessions(state).fork(AGENT, thread)
    assert [path.name for path in (state / "runs").glob(".*")] == []
    assert [path.name for path in (state / "threads").glob(".*")] == [live.name]


@pytest.mark.asyncio
async def test_fork_refuses_a_linked_native_home(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread = await _stored(state)
    source = session_place(state, CodexSessions.identifier(AGENT, thread))
    elsewhere = tmp_path / "elsewhere"
    (source.root / "codex").rename(elsewhere)
    (source.root / "codex").symlink_to(elsewhere)
    with pytest.raises(CodexUnavailable):
        await _sessions(state).fork(AGENT, thread)

    assert [path.name for path in (state / "runs").glob(".*")] == []
