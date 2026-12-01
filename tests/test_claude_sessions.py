import asyncio
import os
import stat
import time
import typing
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from haiway import Meta, ctx

from draive import AgentIdentity, Template, TemplatesRepository
from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeDelta,
    ClaudeCodeFailed,
    ClaudeCodeResult,
    ClaudeCodeRunner,
    ClaudeCodeSessions,
    ClaudeCodeSuccess,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude._storage import remove_tree, session_lock
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.utils import ProcessingEvent
from tests.test_claude_agent import _call, _Setup  # pyright: ignore[reportPrivateUsage]

_ISOLATED = ("directory", "HOME", "TMPDIR", "CLAUDE_CONFIG_DIR")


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

    assert runs["again"] == runs["first"]  # the same thread continues where it was
    root = Path(runs["first"]["HOME"]).parent
    assert root.parent == state.resolve() / "runs"
    for path in (state, state / "runs", root, *(Path(place) for place in runs["first"].values())):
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


@pytest.mark.asyncio
async def test_a_lock_is_held_exclusively_per_key(tmp_path: Path) -> None:
    key, other = str(uuid4()), str(uuid4())
    entered: list[str] = []

    async def locked(name: str, hold: asyncio.Event) -> None:
        async with session_lock(tmp_path, key):
            entered.append(name)
            await hold.wait()

    release = asyncio.Event()
    first = asyncio.create_task(locked("first", release))
    await asyncio.sleep(0.2)
    second = asyncio.create_task(locked("second", asyncio.Event()))
    await asyncio.sleep(0.3)
    assert entered == ["first"]  # the same key waits

    async with session_lock(tmp_path, other):  # a different one does not
        pass

    release.set()
    await asyncio.wait_for(first, 5)
    await asyncio.sleep(0.3)
    assert entered == ["first", "second"]
    second.cancel()  # cancelled while holding, the descriptor is closed with it
    await asyncio.gather(second, return_exceptions=True)
    async with asyncio.timeout(5), session_lock(tmp_path, key):
        pass


@pytest.mark.asyncio
async def test_a_cancelled_wait_for_a_lock_leaves_it_to_the_others(tmp_path: Path) -> None:
    key = str(uuid4())

    async with session_lock(tmp_path, key):
        waiting = asyncio.create_task(session_lock(tmp_path, key).__aenter__())
        await asyncio.sleep(0.3)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)

    async with asyncio.timeout(5), session_lock(tmp_path, key):
        pass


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
    key = ClaudeCodeSessions.identifier(agent.identity.uri, thread)

    async with setup.scope():
        async with session_lock(state.resolve(), key):  # another call of the thread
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
        timeouts.append(launch.timeout)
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
        "test", ClaudeCodeConfig(), ClaudeCodeRunner(binary="/f", running=running)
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
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr("draive.claude.workspace.remove_tree", lambda root: False)

    with caplog.at_level("WARNING"):
        async with ctx.scope("test"):
            async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace:
                root = Path(workspace.root)

    assert "could not remove its temporary directory" in caplog.text
    assert root.exists()  # what the stub left
    remove_tree(root)


@pytest.mark.asyncio
async def test_a_workspace_of_a_session_needs_a_valid_key(tmp_path: Path) -> None:
    sessions = ClaudeCodeSessions(state_directory=str(tmp_path))

    for key in (None, "../escape"):
        with pytest.raises(ValueError):
            async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), sessions, key=key):
                pass

    assert not os.listdir(tmp_path)


@pytest.mark.asyncio
async def test_the_legacy_shared_layout_is_reported_and_left_alone(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = tmp_path / "state"
    (state / "home").mkdir(parents=True)
    (state / "home" / "kept").write_text("x")
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(state)))

    with caplog.at_level("WARNING"):
        async with setup.scope():
            await _call(setup.agent("coder"), "hello", uuid4())

    assert "Legacy shared Claude Code session state found" in caplog.text
    assert str(state.resolve()) in caplog.text
    assert (state / "home" / "kept").read_text() == "x"
    assert "--resume" not in setup.recorded()["arguments"]


@pytest.mark.asyncio
async def test_no_legacy_warning_without_the_old_layout(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    setup = _Setup(tmp_path, sessions=ClaudeCodeSessions(state_directory=str(tmp_path / "state")))

    with caplog.at_level("WARNING"):
        async with setup.scope():
            await _call(setup.agent("coder"), "hello", uuid4())

    assert "Legacy shared" not in caplog.text
