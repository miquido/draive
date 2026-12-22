import asyncio
import importlib
import os
import stat
import tempfile
import threading
import time
import typing
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from haiway import Meta, Missing, ctx

import draive.claude._storage as storage
from draive import AgentIdentity, Template, TemplatesRepository
from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeDelta,
    ClaudeCodeFailed,
    ClaudeCodeFailure,
    ClaudeCodeNoSandbox,
    ClaudeCodeResult,
    ClaudeCodeRunner,
    ClaudeCodeSessionRoot,
    ClaudeCodeSessions,
    ClaudeCodeSuccess,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude._storage import session_lock
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.utils import ProcessingEvent
from draive.utils._files import remove_tree
from tests.test_claude_agent import _call, _record_infos, _Setup  # pyright: ignore[reportPrivateUsage]

_ISOLATED = ("directory", "HOME", "TMPDIR", "CLAUDE_CONFIG_DIR")
# kept with the session, the temporary directory is a short one of the run
_KEPT = ("directory", "HOME", "CLAUDE_CONFIG_DIR")


def _places(recorded: Any) -> dict[str, str]:
    return {
        "directory": recorded["directory"],
        **{name: recorded["environment"][name] for name in _ISOLATED[1:]},
    }


@pytest.mark.asyncio
async def test_every_session_runs_within_directories_of_its_own(tmp_path: Path) -> None:
    state = tmp_path / "state"
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(state)))
    thread, other = uuid4(), uuid4()
    runs: dict[str, dict[str, str]] = {}

    async with setup.scope():
        for label, name, selected in (
            ("first", "one", thread),
            ("other thread", "one", other),
            ("other agent", "two", thread),
            ("again", "one", thread),
        ):
            await _call(setup.agent(name), "hello", selected)
            runs[label] = _places(setup.recorded())

    for label in ("other thread", "other agent"):
        for name in _ISOLATED:  # nothing is shared, not even a parent to be written to
            assert not Path(runs[label][name]).is_relative_to(runs["first"][name])
            assert not Path(runs["first"][name]).is_relative_to(runs[label][name])

        assert not set(runs[label].values()) & set(runs["first"].values())

    for name in _KEPT:  # the same thread continues where it was
        assert runs["again"][name] == runs["first"][name]

    for label in runs:  # the temporary files are the ones of the run, never within the state
        assert Path(runs[label]["TMPDIR"]).parent == _parent().resolve()
        assert not Path(runs[label]["TMPDIR"]).exists()

    assert len({places["TMPDIR"] for places in runs.values()}) == len(runs)
    root = Path(runs["first"]["HOME"]).parent
    assert root.parent == state.resolve() / "runs"
    for path in (state, state / "runs", root, *(Path(runs["first"][name]) for name in _KEPT)):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700


@pytest.mark.asyncio
async def test_sessions_are_resumed_only_by_the_thread_which_started_them(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(state)))
    thread = uuid4()

    async with setup.scope():
        await _call(setup.agent("one"), "hello", thread)
        await _call(setup.agent("one"), "hello", uuid4())  # others do not find its transcript
        assert "--resume" not in setup.recorded()["arguments"]
        await _call(setup.agent("two"), "hello", thread)
        assert "--resume" not in setup.recorded()["arguments"]
        await _call(setup.agent("one"), "hello", thread)
        assert "--resume" in setup.recorded()["arguments"]


def _root(state: Path, key: str | None = None) -> ClaudeCodeSessionRoot:
    root = ClaudeCodeSessionRoot(str(state), key or str(uuid4()))
    root.prepare()
    return root


@pytest.mark.asyncio
async def test_a_lock_is_held_exclusively_per_key(tmp_path: Path) -> None:
    root, other = _root(tmp_path), _root(tmp_path)
    entered: list[str] = []

    async def locked(name: str, hold: asyncio.Event) -> None:
        async with session_lock(root):
            entered.append(name)
            await hold.wait()

    release = asyncio.Event()
    first = asyncio.create_task(locked("first", release))
    await asyncio.sleep(0.2)
    second = asyncio.create_task(locked("second", asyncio.Event()))
    await asyncio.sleep(0.3)
    assert entered == ["first"]  # the same key waits

    async with session_lock(other):  # a different one does not
        pass

    release.set()
    await asyncio.wait_for(first, 5)
    await asyncio.sleep(0.3)
    assert entered == ["first", "second"]
    second.cancel()  # cancelled while holding, the descriptor is closed with it
    await asyncio.gather(second, return_exceptions=True)
    async with asyncio.timeout(5), session_lock(root):
        pass


@pytest.mark.asyncio
async def test_a_cancelled_wait_for_a_lock_leaves_it_to_the_others(tmp_path: Path) -> None:
    root = _root(tmp_path)

    async with session_lock(root):
        waiting = asyncio.create_task(session_lock(root).__aenter__())
        await asyncio.sleep(0.3)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)

    async with asyncio.timeout(5), session_lock(root):
        pass


@pytest.mark.asyncio
async def test_a_lock_which_can_not_be_opened_is_unavailable_without_paths(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    root.lock.symlink_to(tmp_path / "elsewhere")  # a link is never followed

    with pytest.raises(ClaudeCodeUnavailable) as raised:
        async with session_lock(root):
            pass

    assert str(tmp_path) not in str(raised.value)


@pytest.mark.asyncio
async def test_calls_of_a_thread_wait_for_each_other_while_others_run(tmp_path: Path) -> None:
    state = tmp_path / "state"
    started: list[str] = []
    gate = asyncio.Event()

    async def running(launch: Any) -> AsyncGenerator[Any]:
        started.append(launch.prompt)
        await gate.wait()
        yield ClaudeCodeResult(session_id="s", outcome=ClaudeCodeSuccess(text="done"), turns=1)

    agent = claude_code_agent("coder", sessions=ClaudeCodeSessions(state_directory=str(state)))
    thread = uuid4()

    async with ctx.scope(
        "test", ClaudeCodeConfig(), ClaudeCodeRunner(binary="/f", running=running)
    ):
        calls = [
            asyncio.create_task(_call(agent, text, selected))
            for text, selected in (("a", thread), ("b", thread), ("c", uuid4()))
        ]
        await asyncio.sleep(0.5)
        assert len(started) == 2  # one of the thread and the other thread
        assert sum(f'"text":"{text}"' in prompt for prompt in started for text in "ab") == 1
        assert any('"text":"c"' in prompt for prompt in started)
        gate.set()
        await asyncio.wait_for(asyncio.gather(*calls), 10)

    assert len(started) == 3


@pytest.mark.asyncio
async def test_the_wait_for_a_session_obeys_the_deadline(tmp_path: Path) -> None:
    state = tmp_path / "state"
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(state)))
    setup.config = setup.config.updating(timeout=0.5)
    agent = setup.agent("coder")
    thread = uuid4()
    root = _root(state, ClaudeCodeSessions.identifier(agent.identity.uri, thread))

    async with setup.scope():
        async with session_lock(root):  # another call of the thread
            started = time.monotonic()
            with pytest.raises(ClaudeCodeTimedOut):
                await _call(agent, "hello", thread)

            assert time.monotonic() - started < 3

    assert not setup.record.exists()  # the process never started


@pytest.mark.asyncio
async def test_the_deadline_covers_the_preparation_of_the_run(tmp_path: Path) -> None:
    setup = _Setup(tmp_path)
    setup.config = setup.config.updating(timeout=0.5)

    async def loading(identifier: str, meta: Meta, **extra: Any) -> str | None:
        await asyncio.sleep(30)
        return "never"

    repository = TemplatesRepository.volatile(rules="rules").updating(_loading=loading)
    agent = claude_code_agent("coder", instructions=Template.of("rules"))

    async with setup.scope(repository):
        started = time.monotonic()
        with pytest.raises(ClaudeCodeTimedOut):
            await _call(agent)

        assert time.monotonic() - started < 5

    assert not setup.record.exists()  # the process never started


@pytest.mark.asyncio
async def test_the_process_gets_what_is_left_of_the_timeout(tmp_path: Path) -> None:
    timeouts: list[float] = []

    async def loading(identifier: str, meta: Meta, **extra: Any) -> str | None:
        await asyncio.sleep(0.5)
        return "rules"

    async def running(launch: Any) -> AsyncGenerator[Any]:
        timeouts.append(launch.budget)
        assert launch.timeout == 30  # the configured one is reported
        yield ClaudeCodeResult(session_id="s", outcome=ClaudeCodeSuccess(text="done"), turns=1)

    repository = TemplatesRepository.volatile(rules="rules").updating(_loading=loading)
    agent = claude_code_agent("coder", instructions=Template.of("rules"))

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(timeout=30),
        ClaudeCodeRunner(binary="/f", running=running),
        repository,
    ):
        await _call(agent)

    assert 0 < timeouts[0] < 29.8


@pytest.mark.asyncio
async def test_a_failed_call_reports_it_before_it_raises(tmp_path: Path) -> None:
    setup = _Setup(tmp_path, scenario="error401")
    chunks: list[Any] = []

    async with setup.scope():
        with pytest.raises(ClaudeCodeFailed):
            async for chunk in claude_code_agent("coder").call(input="hello"):
                chunks.append(chunk)

    failed = [chunk for chunk in chunks if isinstance(chunk, ProcessingEvent)][-1]
    assert failed.event == "claude_code.failed"
    assert failed.meta.get("error") == "ClaudeCodeAuthenticationFailed"


@pytest.mark.asyncio
async def test_a_failure_of_the_cleanup_while_closing_is_not_hidden() -> None:
    class _Cleanup(ClaudeCodeUnavailable):
        pass

    async def running(launch: Any) -> AsyncGenerator[Any]:
        try:
            yield ClaudeCodeDelta(text="working")
            await asyncio.sleep(30)

        finally:
            raise _Cleanup("cleanup failed")

    agent = claude_code_agent("coder")

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(stream_deltas=True),  # the delta reaches the caller
        ClaudeCodeRunner(binary="/f", running=running),
    ):
        stream = agent.call(input="hello")
        await anext(stream)  # a run which was started
        with pytest.raises(_Cleanup):  # not a RuntimeError of an event yielded while closing
            await stream.aclose()


@pytest.mark.asyncio
async def test_the_agent_requires_the_disposable_with_a_domain_failure() -> None:
    async with ctx.scope("test", ClaudeCodeConfig()):
        chunks: list[Any] = []
        with pytest.raises(ClaudeCodeUnavailable, match="Enter a ClaudeCode disposable"):
            async for chunk in claude_code_agent("coder").call(input="hello"):
                chunks.append(chunk)

    assert [chunk.event for chunk in chunks] == ["claude_code.failed"]


def test_an_identity_takes_no_description_or_meta() -> None:
    names = [
        set(typing.get_type_hints(overload).keys())
        for overload in typing.get_overloads(claude_code_agent)
    ]
    assert len(names) == 2
    by_identity = next(hints for hints in names if "description" not in hints)
    by_name = next(hints for hints in names if "description" in hints)
    assert "meta" not in by_identity
    assert "meta" in by_name
    assert typing.get_type_hints(typing.get_overloads(claude_code_agent)[0])["agent"] is (
        AgentIdentity
    )


def test_removal_grants_access_to_read_only_trees(tmp_path: Path) -> None:
    root = tmp_path / "root"
    nested = root / "pkg" / "mod"
    nested.mkdir(parents=True)
    (nested / "file.go").write_text("x")
    (nested / "file.go").chmod(0o400)
    nested.chmod(0o500)  # as the module cache of Go
    (root / "pkg").chmod(0o500)

    assert remove_tree(root)
    assert not root.exists()


def test_removal_grants_access_to_unreadable_directories(tmp_path: Path) -> None:
    root = tmp_path / "root"
    for name, mode in (("closed", 0o000), ("listed", 0o555), ("read_only", 0o700)):
        directory = root / name / "inner"
        directory.mkdir(parents=True)
        (directory / "file").write_text("x")
        if name == "read_only":
            (directory / "file").chmod(0o400)

        else:
            directory.chmod(mode)
            (root / name).chmod(mode)

    assert remove_tree(root)
    assert not root.exists()


def test_removal_which_fails_does_not_raise(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    root = parent / "root"
    root.mkdir(parents=True)
    (root / "file").write_text("x")
    parent.chmod(0o500)  # the root itself can not be unlinked

    try:
        assert not remove_tree(root)

    finally:
        parent.chmod(0o700)


@pytest.mark.asyncio
async def test_a_failed_removal_of_a_temporary_root_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("ERROR"):
        async with ctx.scope("test"):
            async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace:
                root = Path(workspace.root)
                root.parent.chmod(0o500)  # the root itself can not be unlinked

    try:
        assert "Failed to remove temporary directory" in caplog.text
        assert root.exists()  # emptied, what the parent kept

    finally:
        root.parent.chmod(0o700)


def test_a_session_root_needs_a_uuid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ClaudeCodeSessionRoot(str(tmp_path), "../escape")


@pytest.mark.asyncio
async def test_the_state_directory_open_to_others_is_reported_not_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []
    _record_infos(monkeypatch, records)
    state = tmp_path / "state"
    state.mkdir()
    state.chmod(0o755)
    (state / "runs").mkdir()
    (state / "runs").chmod(0o777)  # the one which is ours is always closed
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(state)))

    async with setup.scope():
        await _call(setup.agent("coder"), "hello", uuid4())

    assert any(
        record.get("attributes", {}).get("claude_code.state_directory_open") is True
        for record in records
    )
    assert stat.S_IMODE(state.stat().st_mode) == 0o755
    assert stat.S_IMODE((state / "runs").stat().st_mode) == 0o700


@pytest.mark.asyncio
async def test_a_state_directory_which_can_not_be_used_is_unavailable(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("x")
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(blocked / "state")))
    chunks: list[Any] = []

    async with setup.scope():
        with pytest.raises(ClaudeCodeUnavailable) as raised:
            async for chunk in setup.agent("coder").call(input="hello"):
                chunks.append(chunk)

    assert str(tmp_path) not in str(raised.value)
    assert [chunk.event for chunk in chunks] == ["claude_code.failed"]


@pytest.mark.asyncio
async def test_the_failure_is_reported_after_the_run_released_everything(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state"
    released = asyncio.Event()

    async def running(launch: Any) -> AsyncGenerator[Any]:
        try:
            yield ClaudeCodeResult(
                session_id="s",
                outcome=ClaudeCodeFailure(reason="no"),
                turns=1,
            )

        finally:
            released.set()

    agent = claude_code_agent("coder", sessions=ClaudeCodeSessions(state_directory=str(state)))
    thread = uuid4()
    root = ClaudeCodeSessions(state_directory=str(state)).root(agent.identity.uri, thread)
    seen: list[str] = []

    async with ctx.scope(
        "test", ClaudeCodeConfig(), ClaudeCodeRunner(binary="/f", running=running)
    ):
        stream = agent.call(input="hello", thread=thread)
        with pytest.raises(ClaudeCodeFailed):
            async for chunk in stream:
                if isinstance(chunk, ProcessingEvent):  # held by a consumer taking its time
                    seen.append(chunk.event)
                    assert released.is_set()  # the run is over already
                    async with asyncio.timeout(2), session_lock(root):
                        pass  # and so is its lock

                    await asyncio.sleep(0.1)

    assert seen == ["claude_code.failed"]


@pytest.mark.asyncio
async def test_a_failure_of_the_cleanup_does_not_hide_the_failure_of_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def serving(toolbox: Any, skills: Any, grace: float) -> AsyncGenerator[None]:
        yield None
        raise RuntimeError("cleanup broke")

    monkeypatch.setattr("draive.claude.agent._serving", serving)

    async def running(launch: Any) -> AsyncGenerator[Any]:
        yield ClaudeCodeResult(session_id="s", outcome=ClaudeCodeFailure(reason="no"), turns=1)

    async with ctx.scope(
        "test", ClaudeCodeConfig(), ClaudeCodeRunner(binary="/f", running=running)
    ):
        with pytest.raises(ClaudeCodeFailed) as raised:
            await _call(claude_code_agent("coder"))

    assert any("RuntimeError" in note for note in raised.value.__notes__)


@pytest.mark.asyncio
async def test_a_timeout_reports_the_configured_one(tmp_path: Path) -> None:
    setup = _Setup(tmp_path, scenario="hang")
    setup.config = setup.config.updating(timeout=1.0, stop_grace=0.5)

    async def loading(identifier: str, meta: Meta, **extra: Any) -> str | None:
        await asyncio.sleep(0.4)
        return "rules"

    repository = TemplatesRepository.volatile(rules="rules").updating(_loading=loading)
    agent = claude_code_agent("coder", instructions=Template.of("rules"))

    async with setup.scope(repository):
        with pytest.raises(ClaudeCodeTimedOut) as raised:
            await _call(agent)

    assert raised.value.timeout == 1.0  # not what was left after the template


@pytest.fixture(autouse=True)
def _own_parent(monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    # never the real parent of the user, a run or a test of another process could be using it
    base = Path(tempfile.mkdtemp(prefix="", dir="/tmp"))
    parent = base / "p"  # short enough for the limit of Claude Code
    monkeypatch.setattr("draive.claude._storage._parent_path", lambda: parent)
    yield parent
    remove_tree(base)


def _parent() -> Path:
    return storage._parent_path()  # pyright: ignore[reportPrivateUsage]


def _short_directories() -> set[str]:
    return {path.name for path in _parent().glob("*")}


@pytest.mark.asyncio
async def test_sandboxed_bash_gets_a_short_directory_removed_with_the_run() -> None:
    before = _short_directories()
    config = ClaudeCodeConfig(tools=("Bash",))

    async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
        short = workspace.sandbox_temporary
        assert isinstance(short, str)
        assert short.startswith(f"{_parent().resolve()}/")  # canonical, no hidden symlink traversal
        assert len(short) + len("/claude-") + len(str(os.getuid())) <= 44
        assert stat.S_IMODE(Path(short).stat().st_mode) == 0o700
        (Path(short) / f"claude-{os.getuid()}" / "cc-socks").mkdir(parents=True)

    assert not Path(short).exists()
    assert _short_directories() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["failure", "cancellation"])
async def test_the_short_directory_is_removed_when_the_run_fails_or_is_cancelled(
    ending: str,
) -> None:
    before = _short_directories()
    config = ClaudeCodeConfig(tools=("Bash",))
    entered = asyncio.Event()
    seen: list[str] = []

    async def run() -> None:
        async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
            assert isinstance(workspace.sandbox_temporary, str)
            seen.append(workspace.sandbox_temporary)
            entered.set()
            if ending == "failure":
                raise RuntimeError("run failed")

            await asyncio.sleep(30)

    task = asyncio.create_task(run())
    await entered.wait()
    if ending == "cancellation":
        task.cancel()

    with pytest.raises((RuntimeError, asyncio.CancelledError)):
        await task

    assert not Path(seen[0]).exists()
    assert _short_directories() == before


@pytest.mark.asyncio
async def test_a_directory_put_in_place_of_the_short_one_is_not_removed() -> None:
    async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(tools=("Bash",)), None) as workspace:
        assert isinstance(workspace.sandbox_temporary, str)
        short = Path(workspace.sandbox_temporary)
        (short / "own").write_text("x")
        moved = short.with_name(f"{short.name}-moved")
        short.rename(moved)
        short.mkdir()
        (short / "kept").write_text("x")

    assert (short / "kept").exists()  # not the one of the run, nothing is removed by its name
    assert moved.is_dir()
    assert not any(moved.iterdir())  # the one of the run is emptied where it is


@pytest.mark.asyncio
async def test_a_short_directory_which_is_too_long_is_refused_and_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _short_directories()
    monkeypatch.setattr("draive.claude.workspace._TEMPORARY_LIMIT", 20)

    with pytest.raises(ClaudeCodeUnavailable, match="too long"):
        async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(tools=("Bash",)), None):
            pass

    assert _short_directories() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    (
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()),
        ClaudeCodeConfig(tools=("Read",)),
    ),
)
async def test_no_short_directory_without_a_sandboxed_bash(config: ClaudeCodeConfig) -> None:
    async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
        assert workspace.sandbox_temporary is Missing


@pytest.mark.asyncio
async def test_the_shared_parent_is_kept_and_closed_to_others() -> None:
    config = ClaudeCodeConfig(tools=("Bash",))

    async with ClaudeCodeWorkspace.prepare(config, None):
        _parent().chmod(0o755)  # as left by something else

    async with ClaudeCodeWorkspace.prepare(config, None):
        assert stat.S_IMODE(_parent().stat().st_mode) == 0o700  # fixed before it is used

    assert _parent().is_dir()  # only the directories of the runs are removed


@pytest.mark.asyncio
async def test_a_symlink_in_place_of_the_shared_parent_is_refused(tmp_path: Path) -> None:
    _parent().symlink_to(tmp_path)
    try:
        with pytest.raises(ClaudeCodeUnavailable) as raised:
            async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(tools=("Bash",)), None):
                pass

        assert str(tmp_path) not in str(raised.value)
        assert not list(tmp_path.iterdir())  # nothing was created through the link

    finally:
        _parent().unlink()


@pytest.mark.asyncio
async def test_runs_without_sessions_live_within_the_private_parent_of_the_user() -> None:
    async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace:
        root = Path(workspace.root)
        assert root.parent == _parent().resolve()
        assert stat.S_IMODE(_parent().stat().st_mode) == 0o700
        assert stat.S_IMODE(root.stat().st_mode) == 0o700
        # the sandbox hides the parent, which holds the roots of all runs
        assert workspace.runs == str(_parent())
        assert Path(workspace.directory) == root / "workspace"
        # a directory of its own beside the root, the root holds nothing handed to the process
        launch = Path(workspace.launch_directory)
        assert launch.parent == _parent().resolve()
        assert launch.name.startswith("launch-")
        assert stat.S_IMODE(launch.stat().st_mode) == 0o700
        assert not (root / "launch").exists()

    assert not root.exists()
    assert not launch.exists()
    assert _short_directories() == set()


@pytest.mark.asyncio
async def test_runs_with_sessions_launch_within_the_private_parent_of_the_user(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path / "state")
    async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), root) as workspace:
        launch = Path(workspace.launch_directory)
        assert launch.parent == _parent().resolve()  # the root of the session is not within it
        assert stat.S_IMODE(launch.stat().st_mode) == 0o700
        assert not Path(workspace.root).is_relative_to(_parent())

    assert not launch.exists()  # the session is kept, its launch directory is not


@pytest.mark.asyncio
async def test_runs_with_sessions_get_a_short_temporary_directory_removed_with_the_run(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path / "state")
    config = ClaudeCodeConfig(tools=("Bash",))
    async with ClaudeCodeWorkspace.prepare(config, root) as workspace:
        temporary = Path(workspace.temporary_directory)
        # the sockets of the sandbox are created within it, a path of the state is too long for them
        assert temporary.parent == _parent().resolve()
        assert stat.S_IMODE(temporary.stat().st_mode) == 0o700
        assert not temporary.is_relative_to(tmp_path)
        assert not (Path(workspace.root) / "tmp").exists()
        assert len(workspace.temporary_directory) + len("/claude-socks-0123456789abcdef.sock") < 108

    assert not temporary.exists()
    assert _short_directories() == set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    (
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()),
        ClaudeCodeConfig(tools=("Bash",), settings={"sandbox": {"enabled": False}}),
        ClaudeCodeConfig(tools=("Read",)),
    ),
)
async def test_no_short_temporary_directory_is_made_without_a_sandboxed_bash(
    config: ClaudeCodeConfig,
) -> None:
    async with ClaudeCodeWorkspace.prepare(config, None) as workspace:
        assert workspace.sandbox_temporary is Missing

    assert _short_directories() == set()


@pytest.mark.asyncio
async def test_a_working_directory_which_does_not_exist_leaves_no_root() -> None:
    with pytest.raises(ValueError, match="existing directory"):
        async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(directory="/missing/work"), None):
            pass

    assert _short_directories() == set()


async def _gone(parent: Path) -> bool:
    for _ in range(100):
        if not list(parent.glob("*")):
            return True

        await asyncio.sleep(0.05)

    return False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "preparing",
    [
        "draive.claude.workspace._prepare_run_directories",
        "haiway.helpers.temporary.mkdtemp",  # making the directories of the run
    ],
)
async def test_a_preparation_cancelled_in_its_thread_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch,
    preparing: str,
) -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    module, name = preparing.rsplit(".", 1)
    original = getattr(importlib.import_module(module), name)

    def blocked(*arguments: Any, **keywords: Any) -> Any:
        started.set()
        release.wait(10)
        result = original(*arguments, **keywords)  # the thread finishes what it started
        finished.set()
        return result

    monkeypatch.setattr(preparing, blocked)

    async def prepare() -> None:
        async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(tools=("Bash",)), None):
            pass

    task = asyncio.create_task(prepare())
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0.2)  # whatever does not wait for the thread is removed by now
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert await asyncio.to_thread(finished.wait, 5)
    assert await _gone(_parent())
