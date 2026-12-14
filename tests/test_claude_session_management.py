import asyncio
import json
import os
import threading
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from haiway import ctx

import draive.claude.sessions as sessions_module
from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeSandbox,
    ClaudeCodeSessionBusy,
    ClaudeCodeSessionExists,
    ClaudeCodeSessionMissing,
    ClaudeCodeSessionRoot,
    ClaudeCodeSessions,
    ClaudeCodeUnavailable,
)
from draive.claude._settings import read_scopes
from draive.claude._storage import session_lock
from draive.claude.sessions import record_session
from draive.claude.workspace import ClaudeCodeWorkspace
from tests._claude_cli import launch_at
from tests.test_claude_agent import _call, _Setup  # pyright: ignore[reportPrivateUsage]

AGENT = "agent://claude/one"
OTHER_AGENT = "agent://claude/two"


async def _stored(
    state: Path,
    agent_uri: str = AGENT,
    thread: UUID | None = None,
    *,
    transcript: bool = True,
    project: str | None = None,
) -> tuple[UUID, ClaudeCodeSessionRoot]:
    thread = thread or uuid4()
    root = ClaudeCodeSessions(state_directory=str(state)).root(agent_uri, thread)
    root.prepare()
    key = root.identifier
    workspace = root.directory / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "notes.txt").write_text("notes")
    configuration = root.directory / "claude"
    if transcript:
        projects = configuration / "projects" / (project or f"-state-runs-{key}-workspace")
        projects.mkdir(parents=True)
        (projects / f"{key}.jsonl").write_text(
            json.dumps({"sessionId": key, "cwd": str(workspace)}) + "\n"
        )

    (configuration / "session-env" / key).mkdir(parents=True)
    (configuration / ".claude.json").write_text(json.dumps({"projects": {str(workspace): {}}}))
    await record_session(root, agent_uri, thread)
    return thread, root


def _sessions(state: Path) -> ClaudeCodeSessions:
    return ClaudeCodeSessions(state_directory=str(state))


@pytest.mark.asyncio
async def test_a_run_records_its_session_and_keeps_the_time_of_creation(tmp_path: Path) -> None:
    state = tmp_path / "state"
    setup = _Setup(tmp_path, sessions=_sessions(state))
    thread = uuid4()
    async with setup.scope():
        agent = setup.agent("one")
        await _call(agent, "hello", thread)
        (first,) = await _sessions(state).threads()
        await _call(agent, "again", thread)
        (second,) = await _sessions(state).threads()

    root = _sessions(state).root(agent.identity.uri, thread)
    assert root.record == state.resolve() / "runs" / f"{root.identifier}.json"
    assert not root.directory.joinpath(root.record.name).exists()
    assert (first.agent_uri, first.thread) == (agent.identity.uri, thread)
    assert second.created == first.created
    assert second.updated >= first.updated
    assert first.created.utcoffset() is not None
    assert set(json.loads(root.record.read_text())) == {"agent_uri", "thread", "created", "updated"}


@pytest.mark.asyncio
async def test_threads_lists_genuine_records_of_an_agent_newest_first(tmp_path: Path) -> None:
    state = tmp_path / "state"
    first, _ = await _stored(state)
    await asyncio.sleep(0.01)
    second, _ = await _stored(state)
    other, _ = await _stored(state, OTHER_AGENT)
    sessions = _sessions(state)
    async with ctx.scope("test"):
        assert [info.thread for info in await sessions.threads(AGENT)] == [second, first]
        assert {info.thread for info in await sessions.threads()} == {first, second, other}
        assert [info.agent_uri for info in await sessions.threads(OTHER_AGENT)] == [OTHER_AGENT]


@pytest.mark.asyncio
async def test_threads_skips_records_which_are_not_their_own(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    runs = state.resolve() / "runs"
    forged = runs / f"{uuid4()}.json"
    forged.write_text(root.record.read_text())  # a copy, not the record of its own thread
    (runs / f"{uuid4()}.json").write_text("not json")
    (runs / f"{uuid4()}.json").write_text("[]")
    mismatched = json.loads(root.record.read_text())
    mismatched["created"] = "2020-01-01T00:00:00"  # no time zone
    (runs / f"{root.identifier}.json").write_text(json.dumps(mismatched))
    async with ctx.scope("test"):
        assert await _sessions(state).threads() == ()

    root.record.write_text(json.dumps({**json.loads(forged.read_text()), "thread": str(thread)}))
    async with ctx.scope("test"):
        assert [info.thread for info in await _sessions(state).threads()] == [thread]


@pytest.mark.asyncio
async def test_threads_ignores_opened_sessions_without_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(ctx, "log_warning", lambda message, *_, **__: warnings.append(message))
    sessions = _sessions(tmp_path)
    async with sessions.opened(str(uuid4())):
        (thread, _) = await _stored(tmp_path)
        async with ctx.scope("test"):
            listed = await sessions.threads()

    assert [info.thread for info in listed] == [thread]
    assert warnings == []


@pytest.mark.asyncio
async def test_threads_of_a_missing_state_directory_is_empty(tmp_path: Path) -> None:
    async with ctx.scope("test"):
        assert await _sessions(tmp_path / "missing").threads() == ()

    assert not (tmp_path / "missing").exists()


@pytest.mark.asyncio
async def test_delete_removes_the_session_and_is_idempotent(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    kept, other = await _stored(state)
    outside = tmp_path / "configured"
    outside.mkdir()
    (outside / "file").write_text("x")
    (root.directory / "workspace" / "link").symlink_to(outside)
    sessions = _sessions(state)
    for _ in range(2):
        await sessions.delete(AGENT, thread)

    assert not root.directory.exists()
    assert not root.record.exists()
    assert not root.lock.exists()
    assert (outside / "file").read_text() == "x"
    assert other.directory.exists()
    assert other.record.exists()
    async with ctx.scope("test"):
        assert [info.thread for info in await sessions.threads()] == [kept]


@pytest.mark.asyncio
async def test_delete_of_nothing_creates_nothing(tmp_path: Path) -> None:
    await _sessions(tmp_path / "state").delete(AGENT, uuid4())
    assert not (tmp_path / "state").exists()


@pytest.mark.asyncio
async def test_delete_waits_for_the_lock_of_the_session(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    async with session_lock(root):
        deleting = asyncio.create_task(_sessions(state).delete(AGENT, thread))
        await asyncio.sleep(0.2)
        assert not deleting.done()
        assert root.directory.exists()

    await asyncio.wait_for(deleting, 5)
    assert not root.directory.exists()


@pytest.mark.asyncio
async def test_delete_is_busy_when_the_lock_is_not_released_in_time(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    async with session_lock(root):
        with pytest.raises(ClaudeCodeSessionBusy):
            await _sessions(state).delete(AGENT, thread, timeout=0.1)

    assert root.directory.exists()
    assert root.record.exists()


@pytest.mark.asyncio
async def test_a_deleted_session_is_started_again_by_a_run(tmp_path: Path) -> None:
    state = tmp_path / "state"
    setup = _Setup(tmp_path, sessions=_sessions(state))
    thread = uuid4()
    async with setup.scope():
        agent = setup.agent("one")
        await _call(agent, "hello", thread)
        await _sessions(state).delete(agent.identity.uri, thread)
        await _call(agent, "hello", thread)
        assert "--resume" not in setup.recorded()["arguments"]
        assert len(await _sessions(state).threads()) == 1


@pytest.mark.asyncio
async def test_fork_copies_and_rebases_the_session(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    os.mkfifo(source.directory / "workspace" / "pipe")
    sessions = _sessions(state)
    into = uuid4()
    info = await sessions.fork(AGENT, thread, into=into)
    destination = sessions.root(AGENT, into)
    src, dst = source.identifier, destination.identifier

    assert (info.agent_uri, info.thread) == (AGENT, into)
    assert info.created == info.updated
    assert json.loads(destination.record.read_text())["thread"] == str(into)
    assert (destination.directory / "workspace" / "notes.txt").read_text() == "notes"
    assert not (destination.directory / "workspace" / "pipe").exists()
    assert (source.directory / "workspace" / "pipe").exists()
    configuration = destination.directory / "claude"
    transcript = configuration / "projects" / f"-state-runs-{dst}-workspace" / f"{dst}.jsonl"
    assert transcript.is_file()
    assert (configuration / "session-env" / dst).is_dir()
    for path in (transcript, configuration / ".claude.json"):
        assert src not in path.read_text()
        assert dst in path.read_text()

    # the source is untouched and nothing temporary is left
    assert (source.directory / "claude" / "projects" / f"-state-runs-{src}-workspace").is_dir()
    original = source.directory / "claude" / "projects" / f"-state-runs-{src}-workspace"
    assert src in (original / f"{src}.jsonl").read_text()
    assert sorted(path.name for path in (state.resolve() / "runs").glob(".*")) == []
    async with ctx.scope("test"):
        assert {item.thread for item in await sessions.threads()} == {thread, into}


@pytest.mark.asyncio
@pytest.mark.parametrize("dangling", [True, False])
async def test_fork_skips_the_link_to_the_credentials_file_of_a_run(
    tmp_path: Path,
    dangling: bool,
) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    target = tmp_path / "launch" / ".credentials.json"
    target.parent.mkdir()
    if not dangling:
        target.write_text('{"claudeAiOauth": {"accessToken": "sk-ant-oat01-never-copied"}}')

    link = source.directory / "claude" / ".credentials.json"
    link.symlink_to(target)
    sessions = _sessions(state)
    into = uuid4()

    await sessions.fork(AGENT, thread, into=into)

    copied = sessions.root(AGENT, into).directory / "claude" / ".credentials.json"
    assert not os.path.lexists(copied)
    assert (sessions.root(AGENT, into).directory / "claude" / ".claude.json").is_file()
    assert link.is_symlink()  # the source is untouched


@pytest.mark.asyncio
async def test_fork_rebases_the_records_of_the_transcript_and_keeps_the_history(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    src = source.identifier
    workspace = source.directory / "workspace"
    transcript = source.directory / "claude" / "projects" / f"-state-runs-{src}-workspace"
    history = {"type": "user", "sessionId": src, "message": {"content": f"my id is {src}"}}
    other = {"type": "summary", "summary": f"about {src}"}  # not of this session
    transcript.joinpath(f"{src}.jsonl").write_text(
        "\n".join(
            (
                json.dumps({"sessionId": src, "cwd": str(workspace)}),
                json.dumps(history, ensure_ascii=False),
                json.dumps(other),
                f"not a record about {src}",
                json.dumps([src]),
                "",
            )
        )
    )

    sessions = _sessions(state)
    into = uuid4()
    await sessions.fork(AGENT, thread, into=into)
    destination = sessions.root(AGENT, into)
    dst = destination.identifier

    lines = (
        (
            (destination.directory / "claude" / "projects" / f"-state-runs-{dst}-workspace")
            / f"{dst}.jsonl"
        )
        .read_text()
        .split("\n")
    )
    first, second = json.loads(lines[0]), json.loads(lines[1])
    assert first["sessionId"] == dst
    assert src not in first["cwd"]
    assert dst in first["cwd"]
    assert second["sessionId"] == dst
    assert second["message"] == {"content": f"my id is {src}"}  # the history is not rewritten
    assert lines[2] == json.dumps(other)
    assert lines[3] == f"not a record about {src}"
    assert lines[4] == json.dumps([src])
    assert lines[5] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [-1.0, float("nan"), float("inf")])
async def test_a_timeout_has_to_be_finite_and_not_negative(tmp_path: Path, timeout: float) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    with pytest.raises(ValueError, match="finite"):
        await _sessions(state).delete(AGENT, thread, timeout=timeout)

    with pytest.raises(ValueError, match="finite"):
        await _sessions(state).fork(AGENT, thread, timeout=timeout)

    assert root.directory.exists()  # nothing was done


@pytest.mark.asyncio
async def test_fork_generates_the_thread_of_the_copy(tmp_path: Path) -> None:
    thread, _ = await _stored(tmp_path / "state")
    info = await _sessions(tmp_path / "state").fork(AGENT, thread)
    assert info.thread != thread


@pytest.mark.asyncio
async def test_fork_needs_a_record_and_a_transcript(tmp_path: Path) -> None:
    state = tmp_path / "state"
    sessions = _sessions(state)
    with pytest.raises(ClaudeCodeSessionMissing):  # nothing stored
        await sessions.fork(AGENT, uuid4())

    assert not state.exists()
    unrecorded, root = await _stored(state)
    root.record.unlink()
    with pytest.raises(ClaudeCodeSessionMissing):
        await sessions.fork(AGENT, unrecorded)

    without, _ = await _stored(state, transcript=False)
    with pytest.raises(ClaudeCodeSessionMissing):
        await sessions.fork(AGENT, without)

    other_agent, _ = await _stored(state, OTHER_AGENT)
    with pytest.raises(ClaudeCodeSessionMissing):  # a thread belongs to its agent
        await sessions.fork(AGENT, other_agent)


@pytest.mark.asyncio
async def test_fork_never_replaces_a_session(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, _ = await _stored(state)
    taken, _ = await _stored(state)
    sessions = _sessions(state)
    with pytest.raises(ClaudeCodeSessionExists):
        await sessions.fork(AGENT, thread, into=taken)

    with pytest.raises(ClaudeCodeSessionExists):  # the same lock would be taken twice
        await sessions.fork(AGENT, thread, into=thread)

    into = uuid4()
    leftover = sessions.root(AGENT, into)
    leftover.directory.mkdir()  # a root without its record is still a session of the thread
    with pytest.raises(ClaudeCodeSessionExists):
        await sessions.fork(AGENT, thread, into=into)


@pytest.mark.asyncio
async def test_fork_is_busy_when_a_lock_is_not_released_in_time(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    into = uuid4()
    destination = _sessions(state).root(AGENT, into)
    for held in (source, destination):
        async with session_lock(held):
            with pytest.raises(ClaudeCodeSessionBusy):
                await _sessions(state).fork(AGENT, thread, into=into, timeout=0.1)

        assert not destination.directory.exists()
        assert not destination.record.exists()

    await _sessions(state).fork(AGENT, thread, into=into)  # nothing was left held


@pytest.mark.asyncio
async def test_a_failed_fork_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    thread, _ = await _stored(state)
    sessions = _sessions(state)
    into = uuid4()

    def failing(source: str, destination: str, root: Path, /) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(sessions_module, "_rebase", failing)
    with pytest.raises(ClaudeCodeUnavailable):
        await sessions.fork(AGENT, thread, into=into)

    runs = state.resolve() / "runs"
    assert sorted(path.name for path in runs.glob(".*")) == []
    assert not sessions.root(AGENT, into).directory.exists()
    assert not sessions.root(AGENT, into).record.exists()
    monkeypatch.undo()
    await sessions.fork(AGENT, thread, into=into)  # the locks were released


@pytest.mark.asyncio
async def test_a_cancelled_fork_removes_its_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    thread, _ = await _stored(state)
    sessions = _sessions(state)
    copying, release = threading.Event(), threading.Event()
    into = uuid4()

    def waiting(source: str, destination: str, root: Path, /) -> None:
        copying.set()  # the copy is made and being adapted
        release.wait(5)

    monkeypatch.setattr(sessions_module, "_rebase", waiting)
    forking = asyncio.create_task(sessions.fork(AGENT, thread, into=into))
    assert await asyncio.to_thread(copying.wait, 5)  # the copy began, it is not cancelled before
    forking.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await forking

    monkeypatch.undo()
    runs = state.resolve() / "runs"
    assert sorted(path.name for path in runs.glob(".*")) == []
    assert not sessions.root(AGENT, into).directory.exists()
    assert not sessions.root(AGENT, into).record.exists()
    await sessions.fork(AGENT, thread, into=into)  # the locks were released


def test_the_sandbox_hides_records_and_locks_of_the_sessions(tmp_path: Path) -> None:
    # the records and locks live beside the roots, within the directory the sandbox denies
    root = ClaudeCodeSessions(state_directory=str(tmp_path / "state")).root(AGENT, uuid4())
    workspace = ClaudeCodeWorkspace(
        root=str(root.directory),
        directory=str(root.directory / "workspace"),
        runs=str(root.runs),
        launch=launch_at(str(root.directory / "launch")),
    )
    denied, allowed = read_scopes(ClaudeCodeConfig(), ClaudeCodeSandbox(), workspace)
    for hidden in (root.record, root.lock):
        assert any(hidden.is_relative_to(path) for path in denied)
        assert not any(hidden.is_relative_to(path) for path in allowed)


@pytest.mark.asyncio
async def test_fork_does_not_need_the_key_in_the_name_of_the_project_directory(
    tmp_path: Path,
) -> None:
    # long paths are shortened and hashed by Claude Code, the transcript is found by its identifier
    state = tmp_path / "state"
    thread, source = await _stored(state, project="-shortened-3k2j1h")
    into = uuid4()
    await _sessions(state).fork(AGENT, thread, into=into)
    destination = _sessions(state).root(AGENT, into)
    transcript = destination.directory / "claude" / "projects" / "-shortened-3k2j1h"
    assert (transcript / f"{destination.identifier}.jsonl").is_file()
    assert not (transcript / f"{source.identifier}.jsonl").exists()


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
async def test_unreadable_storage_is_unavailable_and_a_missing_one_is_empty(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    sessions = _sessions(state)
    runs = root.runs
    runs.chmod(0o000)
    try:
        async with ctx.scope("test"):
            with pytest.raises(ClaudeCodeUnavailable):
                await sessions.threads()

        with pytest.raises(ClaudeCodeUnavailable):
            await sessions.delete(AGENT, thread)

        with pytest.raises(ClaudeCodeUnavailable):
            await sessions.fork(AGENT, thread)

    finally:
        runs.chmod(0o700)

    blocked = tmp_path / "blocked"
    blocked.mkdir()
    blocked.chmod(0o000)
    try:
        with pytest.raises(ClaudeCodeUnavailable):
            await _sessions(blocked / "state").delete(AGENT, thread)

    finally:
        blocked.chmod(0o700)


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
async def test_an_unreadable_record_is_unavailable_and_keeps_its_creation(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    sessions = _sessions(state)
    root.record.chmod(0o000)
    try:
        with pytest.raises(ClaudeCodeUnavailable):
            await record_session(root, AGENT, thread)

        with pytest.raises(ClaudeCodeUnavailable):
            await sessions.fork(AGENT, thread)

        async with ctx.scope("test"):
            with pytest.raises(ClaudeCodeUnavailable):
                await sessions.threads()

    finally:
        root.record.chmod(0o600)


@pytest.mark.asyncio
async def test_fork_copies_what_the_agent_made_unreadable(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    secret = source.directory / "workspace" / "private"
    secret.mkdir()
    (secret / "file").write_text("kept")
    (secret / "file").chmod(0o000)
    secret.chmod(0o000)
    into = uuid4()
    await _sessions(state).fork(AGENT, thread, into=into)
    copied = _sessions(state).root(AGENT, into).directory / "workspace" / "private" / "file"
    assert copied.read_text() == "kept"


@pytest.mark.asyncio
async def test_failed_calls_leave_no_lock_files(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    sessions = _sessions(state)
    missing, into = uuid4(), uuid4()
    with pytest.raises(ClaudeCodeSessionMissing):  # both locks were made to find that out
        await sessions.fork(AGENT, missing, into=into)

    taken, taken_root = await _stored(state)
    with pytest.raises(ClaudeCodeSessionExists):
        await sessions.fork(AGENT, thread, into=taken)

    for place in (sessions.root(AGENT, missing), sessions.root(AGENT, into), root, taken_root):
        assert not place.lock.exists()


@pytest.mark.asyncio
async def test_temporaries_of_dead_processes_are_swept(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, _ = await _stored(state)
    runs = state.resolve() / "runs"
    dead = 2**22 + 12345  # beyond any pid in use
    (runs / f".fork-{dead}-abc").mkdir()
    (runs / f".fork-{dead}-abc" / "file").write_text("x")
    (runs / f".record-{dead}-abc").write_text("{}")
    live = runs / f".record-{os.getpid()}-abc"
    live.write_text("{}")
    await _sessions(state).fork(AGENT, thread)
    assert sorted(path.name for path in runs.glob(".*")) == [live.name]


@pytest.mark.asyncio
async def test_fork_refuses_a_linked_configuration(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, root = await _stored(state)
    elsewhere = tmp_path / "elsewhere"
    (root.directory / "claude").rename(elsewhere)
    (root.directory / "claude").symlink_to(elsewhere)
    with pytest.raises(ClaudeCodeUnavailable):
        await _sessions(state).fork(AGENT, thread)

    assert not list((state.resolve() / "runs").glob(".*"))
