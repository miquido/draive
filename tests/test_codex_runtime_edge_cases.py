import asyncio
import json
import os
import tempfile
import time
import tomllib
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any
from uuid import uuid4

import pytest
from haiway import BasicValue, Meta, SubprocessMarker, ctx

from draive.codex import (
    Codex,
    CodexApiKey,
    CodexApprovalDecision,
    CodexApprovalDecline,
    CodexApprovalRequest,
    CodexConfig,
    CodexFailed,
    CodexProjectInstructions,
    CodexRequest,
    CodexRunner,
    CodexSessions,
    CodexTimedOut,
    CodexUnavailable,
    codex_agent,
)
from draive.codex import process as codex_process
from draive.codex._commit import Commit
from draive.codex.process import connect
from draive.codex.sessions import session_lock
from draive.multimodal import MultimodalContentPart, Template, TemplatesRepository, TextContent
from draive.tools import tool
from draive.utils import ProcessingEvent
from draive.utils._deadline import Deadline
from tests._codex_agent_cli import write_fake_agent_codex
from tests._codex_cli import directories_in, write_fake_codex


def _config(path: Path, scenario: str = "text") -> CodexConfig:
    return CodexConfig(environment={"SCENARIO": scenario, "EVENT_LOG": str(path / "events")})


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events").read_text().splitlines()]


@pytest.mark.asyncio
async def test_literal_top_level_settings_cannot_inject_toml(tmp_path: Path) -> None:
    settings = {"key with space": "value", "x = 1\ninjected": "data", "del\x7f": "del\x7f"}
    async with connect(
        binary=write_fake_codex(tmp_path),
        directories=directories_in(tmp_path),
        settings=settings,
        environment={},
        deadline=Deadline.after(2),
        stop_grace=0.1,
        max_output_bytes=100000,
        files={},
        marker=SubprocessMarker.fresh(),
    ):
        assert tomllib.loads((tmp_path / "config" / "config.toml").read_text()) == settings


@pytest.mark.asyncio
async def test_template_resolution_is_within_invocation_deadline() -> None:
    started: list[CodexRequest] = []

    async def resolve(identifier: str, meta: Meta, **extra: Any) -> str:
        await asyncio.sleep(0.1)
        return "resolved"

    async def running(
        request: CodexRequest,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        started.append(request)
        yield TextContent.of("late")

    async with ctx.scope(
        "test",
        TemplatesRepository(loading=resolve),
        CodexRunner(binary="unused", credential=CodexApiKey(value="dummy"), running=running),
    ):
        with pytest.raises(CodexTimedOut):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "deadline",
                    instructions=Template.of("slow"),
                    config=CodexConfig(timeout=0.02),
                ).call(input="hello")
            ]
    assert not started


@pytest.mark.asyncio
async def test_runner_receives_budget_left_after_template_resolution() -> None:
    started: list[CodexRequest] = []

    async def resolve(identifier: str, meta: Meta, **extra: Any) -> str:
        await asyncio.sleep(0.05)
        return "resolved"

    async def running(
        request: CodexRequest,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        started.append(request)
        yield TextContent.of("done")
        yield ProcessingEvent.of("codex.result", meta={"status": "completed"})

    async with ctx.scope(
        "test",
        TemplatesRepository(loading=resolve),
        CodexRunner(binary="unused", credential=CodexApiKey(value="dummy"), running=running),
    ):
        _ = [
            chunk
            async for chunk in codex_agent(
                "budget", instructions=Template.of("fast"), config=CodexConfig(timeout=1)
            ).call(input="hello")
        ]
    assert started[0].instructions == "resolved"
    assert started[0].config.timeout <= 0.95


@pytest.mark.asyncio
async def test_failure_event_precedes_domain_exception() -> None:
    async def running(
        request: CodexRequest,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        raise CodexFailed("failure")
        yield TextContent.of("unreachable")

    events: list[ProcessingEvent] = []
    async with ctx.scope(
        "test", CodexRunner(binary="unused", credential=CodexApiKey(value="dummy"), running=running)
    ):
        with pytest.raises(CodexFailed):
            async for chunk in codex_agent("failure").call(input="hello"):
                if isinstance(chunk, ProcessingEvent):
                    events.append(chunk)
    assert events[-1].event == "codex.failed"


@pytest.mark.asyncio
async def test_failure_during_stream_close_propagates_without_event() -> None:
    async def running(
        request: CodexRequest,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        try:
            yield TextContent.of("first")
            yield TextContent.of("second")
        finally:
            raise CodexFailed("cleanup failure")

    async with ctx.scope(
        "test", CodexRunner(binary="unused", credential=CodexApiKey(value="dummy"), running=running)
    ):
        stream = codex_agent("closing").call(input="hello")
        async for chunk in stream:
            if isinstance(chunk, TextContent):
                break
        with pytest.raises(CodexFailed, match="cleanup failure"):
            await stream.aclose()


class _HeldStream(AsyncGenerator[MultimodalContentPart | ProcessingEvent]):
    # unlike a native generator, it still holds its resources after failing, until closed
    def __init__(self, closing: Exception | None = None) -> None:
        self.closing = closing
        self.closed = False

    async def asend(self, value: None) -> MultimodalContentPart | ProcessingEvent:
        raise CodexFailed("failure")

    async def athrow(
        self,
        typ: type[BaseException] | BaseException,
        val: object = None,
        tb: TracebackType | None = None,
        /,
    ) -> MultimodalContentPart | ProcessingEvent:
        raise typ if isinstance(typ, BaseException) else typ()

    async def aclose(self) -> None:
        self.closed = True
        if self.closing is not None:
            raise self.closing


@pytest.mark.asyncio
async def test_failure_event_follows_stream_release() -> None:
    stream = _HeldStream()
    closed_at_event: list[bool] = []
    async with ctx.scope(
        "test",
        CodexRunner(
            binary="unused", credential=CodexApiKey(value="dummy"), running=lambda _: stream
        ),
    ):
        with pytest.raises(CodexFailed, match="failure"):
            async for chunk in codex_agent("held").call(input="hello"):
                if isinstance(chunk, ProcessingEvent) and chunk.event == "codex.failed":
                    closed_at_event.append(stream.closed)
    assert closed_at_event == [True]


@pytest.mark.asyncio
async def test_failure_survives_stream_release_failure() -> None:
    stream = _HeldStream(closing=RuntimeError("cleanup"))
    events: list[ProcessingEvent] = []
    async with ctx.scope(
        "test",
        CodexRunner(
            binary="unused", credential=CodexApiKey(value="dummy"), running=lambda _: stream
        ),
    ):
        with pytest.raises(CodexFailed, match="failure") as failure:
            async for chunk in codex_agent("held").call(input="hello"):
                if isinstance(chunk, ProcessingEvent):
                    events.append(chunk)
    assert failure.value.__notes__ == ["Cleanup failed with RuntimeError"]
    assert [event.event for event in events] == ["codex.failed"]
    assert events[0].meta == {"error": "CodexFailed"}


@pytest.mark.asyncio
async def test_tool_local_timeout_returns_failed_result(tmp_path: Path) -> None:
    @tool(name="read_marker")
    async def local_timeout() -> str:
        raise TimeoutError("private timeout detail")

    @tool(name="fail_marker")
    async def succeeding() -> str:
        return "ok"

    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        _ = [
            chunk
            async for chunk in codex_agent(
                "tool",
                config=_config(tmp_path, "tool"),
                tools=(local_timeout, succeeding),
            ).call(input="hello")
        ]
    replies = [entry["reply"]["result"] for entry in _events(tmp_path) if "reply" in entry]
    assert replies[0]["success"] is False
    assert "private timeout detail" not in json.dumps(replies)
    assert replies[1]["success"] is True


@pytest.mark.asyncio
async def test_pending_resume_keeps_project_guidance(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("PENDING_PROJECT_GUIDANCE")
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        for scenario in ("before_turn", "text"):
            agent = codex_agent(
                "pending",
                sessions=sessions,
                config=_config(tmp_path, scenario).updating(
                    directory=str(tmp_path), project=CodexProjectInstructions()
                ),
            )
            if scenario == "before_turn":
                with pytest.raises(CodexFailed):
                    _ = [chunk async for chunk in agent.call(thread=thread, input="hello")]
            else:
                _ = [chunk async for chunk in agent.call(thread=thread, input="hello")]
    turns = [entry["params"] for entry in _events(tmp_path) if entry.get("method") == "turn/start"]
    assert "PENDING_PROJECT_GUIDANCE" in json.dumps(turns[1]["input"])


@pytest.mark.asyncio
async def test_resume_with_unchanged_instructions_sends_no_developer_instructions(
    tmp_path: Path,
) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        for _ in range(2):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "snapshot",
                    sessions=sessions,
                    instructions="initial",
                    config=_config(tmp_path),
                ).call(thread=thread, input="hello")
            ]
    started = next(
        entry["params"] for entry in _events(tmp_path) if entry.get("method") == "thread/start"
    )
    resumed = next(
        entry["params"] for entry in _events(tmp_path) if entry.get("method") == "thread/resume"
    )
    assert started["developerInstructions"] == "initial"
    assert "developerInstructions" not in resumed


@pytest.mark.asyncio
async def test_resume_with_changed_instructions_is_rejected(tmp_path: Path) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        _ = [
            chunk
            async for chunk in codex_agent(
                "snapshot",
                sessions=sessions,
                instructions="initial",
                config=_config(tmp_path),
            ).call(thread=thread, input="hello")
        ]
        with pytest.raises(ValueError, match="instructions changed"):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "snapshot",
                    sessions=sessions,
                    instructions="changed",
                    config=_config(tmp_path),
                ).call(thread=thread, input="hello")
            ]
    assert not any(entry.get("method") == "thread/resume" for entry in _events(tmp_path))


@pytest.mark.asyncio
async def test_run_without_result_event_fails_after_failure_event() -> None:
    async def running(
        request: CodexRequest,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        yield TextContent.of("partial")

    events: list[ProcessingEvent] = []
    async with ctx.scope(
        "test", CodexRunner(binary="unused", credential=CodexApiKey(value="dummy"), running=running)
    ):
        with pytest.raises(CodexFailed, match="without a turn result"):
            async for chunk in codex_agent("unfinished").call(input="hello"):
                if isinstance(chunk, ProcessingEvent):
                    events.append(chunk)
    assert [event.event for event in events] == ["codex.failed"]


@pytest.mark.asyncio
async def test_run_with_result_event_succeeds() -> None:
    async def running(
        request: CodexRequest,
    ) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
        yield TextContent.of("done")
        yield ProcessingEvent.of("codex.result", meta={"status": "completed"})

    async with ctx.scope(
        "test", CodexRunner(binary="unused", credential=CodexApiKey(value="dummy"), running=running)
    ):
        chunks = [chunk async for chunk in codex_agent("finished").call(input="hello")]
    assert [chunk.event for chunk in chunks if isinstance(chunk, ProcessingEvent)] == [
        "codex.result"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["", "  "])
async def test_explicit_turn_input_allows_blank_message(tmp_path: Path, message: str) -> None:
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        _ = [
            chunk
            async for chunk in codex_agent(
                "override",
                config=_config(tmp_path).updating(
                    turn_options={"input": [{"type": "text", "text": "actual"}]}
                ),
            ).call(input=message)
        ]
    turn = next(
        entry["params"] for entry in _events(tmp_path) if entry.get("method") == "turn/start"
    )
    assert turn["input"] == [{"type": "text", "text": "actual"}]


@pytest.mark.asyncio
async def test_bad_session_directory_is_domain_unavailable(tmp_path: Path) -> None:
    state = tmp_path / "not-directory"
    state.write_text("file")
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexUnavailable):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "state",
                    config=_config(tmp_path),
                    sessions=CodexSessions(state_directory=str(state)),
                ).call(input="hello")
            ]


@pytest.mark.asyncio
async def test_lock_setup_consumes_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    original_open = os.open

    def opening(path: str | Path, flags: int, mode: int = 0o777) -> int:
        time.sleep(0.06)
        return original_open(path, flags, mode)

    monkeypatch.setattr(os, "open", opening)
    with pytest.raises(TimeoutError):
        async with session_lock(tmp_path, str(uuid4()), deadline=Deadline.after(0.02)):
            pytest.fail("Lock setup used an expired deadline")


@pytest.mark.asyncio
@pytest.mark.parametrize("callback", ["tool", "approval"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_callback_cleanup_releases_native_session(
    tmp_path: Path, callback: str, cancel: bool
) -> None:

    started, cleaning, release, finished = (asyncio.Event() for _ in range(4))

    async def blocked() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            finished.set()

    @tool(name="read_marker")
    async def blocked_tool() -> str:
        await blocked()
        return "late"

    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        await blocked()
        return CodexApprovalDecline()

    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    binary = write_fake_agent_codex(tmp_path)

    async def invoking() -> None:
        async with ctx.scope(
            "invocation",
            disposables=(
                Codex(binary=binary, credential=CodexApiKey(value="dummy"), handling=handling),
            ),
        ):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "callback",
                    sessions=sessions,
                    tools=(blocked_tool,),
                    config=_config(tmp_path, callback).updating(
                        timeout=10 if cancel else 1, stop_grace=0.2
                    ),
                ).call(thread=thread, input="hello")
            ]

    task = asyncio.create_task(invoking())
    try:
        await asyncio.wait_for(started.wait(), 3)
        if cancel:
            task.cancel()
        done, _ = await asyncio.wait((task,), timeout=3)
        assert task in done
        with pytest.raises(asyncio.CancelledError if cancel else CodexTimedOut) as raised:
            task.result()
        assert cancel or (
            isinstance(raised.value, CodexTimedOut) and raised.value.thread_id is not None
        )
        await asyncio.wait_for(cleaning.wait(), 2)
        assert not finished.is_set()
        first = _events(tmp_path)
        assert not any("reply" in event for event in first)
        with pytest.raises(ProcessLookupError):
            os.kill(first[0]["pid"], 0)
        async with ctx.scope(
            "resume", disposables=(Codex(binary=binary, credential=CodexApiKey(value="dummy")),)
        ):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "callback",
                    sessions=sessions,
                    tools=(blocked_tool,),
                    config=_config(tmp_path).updating(timeout=2),
                ).call(thread=thread, input="next")
            ]
        assert any(event.get("method") == "thread/resume" for event in _events(tmp_path))
        assert not finished.is_set()
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if started.is_set():
            await asyncio.wait_for(finished.wait(), 2)
    assert not any("reply" in event for event in _events(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [TimeoutError("private handler detail"), CodexTimedOut("private handler detail")],
)
async def test_handler_local_timeout_is_not_invocation_timeout(
    tmp_path: Path, error: Exception
) -> None:

    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        raise error

    async with ctx.scope(
        "handler",
        disposables=(
            Codex(
                binary=write_fake_agent_codex(tmp_path),
                credential=CodexApiKey(value="dummy"),
                handling=handling,
            ),
        ),
    ):
        with pytest.raises(CodexFailed, match="handler failed") as failure:
            _ = [
                chunk
                async for chunk in codex_agent(
                    "handler", config=_config(tmp_path, "approval")
                ).call(input="hello")
            ]
    assert not isinstance(failure.value, CodexTimedOut)
    assert "private handler detail" not in str(failure.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", ["deadline", "cancelled"])
async def test_directory_preparation_left_unfinished_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ended: str
) -> None:
    # the run removes its temporary root once it gave up, a worker still preparing the
    # directories within it must not recreate any of it afterwards
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system))
    original_mkdir = Path.mkdir

    def stalled(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if "draive-codex-" in str(self):  # inside the workspace, not its creation
            time.sleep(0.1)
        original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    async def run(timeout: float) -> None:
        _ = [
            chunk
            async for chunk in codex_agent(
                "stalled", config=_config(tmp_path).updating(timeout=timeout)
            ).call(input="hello")
        ]

    monkeypatch.setattr(Path, "mkdir", stalled)
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        if ended == "deadline":
            with pytest.raises(CodexTimedOut):
                await run(0.05)

        else:
            running = asyncio.create_task(run(30))
            await asyncio.sleep(0.05)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running

    await asyncio.sleep(1.5)  # longer than a worker creating every directory takes
    assert list(system.iterdir()) == []


@pytest.mark.asyncio
async def test_configuration_staged_past_the_deadline_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    system = tmp_path / "system"
    system.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system))
    original_write = codex_process._write_config

    def stalled(directory: str, files: Mapping[str, str], commit: Commit) -> None:
        time.sleep(1.5)  # the abandoned worker goes on once the run removed its root
        original_write(directory, files, commit)

    monkeypatch.setattr(codex_process, "_write_config", stalled)
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexTimedOut, match="configuration"):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "stalled", config=_config(tmp_path).updating(timeout=1.0)
                ).call(input="hello")
            ]
    await asyncio.sleep(2)  # longer than the stalled worker takes
    assert list(system.iterdir()) == []


@pytest.mark.asyncio
async def test_session_directory_preparation_past_the_deadline_ends_before_the_lock_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the next run of the session prepares the same directories once it holds the lock, a
    # worker of this one must not write into them anymore
    state = tmp_path / "state"
    original_mkdir = Path.mkdir

    def stalled(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if self.parent.parent.name == "runs":  # the directories of the run, not its root
            time.sleep(0.4)
        original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", stalled)
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexTimedOut):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "stalled",
                    sessions=CodexSessions(state_directory=str(state)),
                    config=_config(tmp_path).updating(timeout=0.3),
                ).call(thread=uuid4(), input="hello")
            ]
    (root,) = (state / "runs").iterdir()
    returned = sorted(path.name for path in root.iterdir())
    await asyncio.sleep(3)  # longer than a worker creating every directory takes
    assert sorted(path.name for path in root.iterdir()) == returned


@pytest.mark.asyncio
async def test_session_lock_directory_preparation_past_the_deadline_ends_before_it_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the run releases its session once the timeout is reported, no worker may write after it
    original_mkdir = Path.mkdir
    working: list[Path] = []

    def stalled(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        working.append(self)
        try:
            time.sleep(0.2)
            original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
        finally:
            working.remove(self)

    monkeypatch.setattr(Path, "mkdir", stalled)
    with pytest.raises(TimeoutError):
        async with session_lock(tmp_path / "state", str(uuid4()), deadline=Deadline.after(0.05)):
            pytest.fail("Lock acquired after a stalled directory preparation")
    assert working == []
    created = sorted(tmp_path.rglob("*"))
    await asyncio.sleep(1)  # longer than a worker creating every level takes
    assert sorted(tmp_path.rglob("*")) == created


@pytest.mark.asyncio
async def test_session_directory_failing_past_the_deadline_is_not_left_unretrieved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc

    def failing(
        self: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        time.sleep(0.2)
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "mkdir", failing)
    unhandled: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: unhandled.append(context))
    with pytest.raises(TimeoutError):
        async with session_lock(tmp_path / "state", str(uuid4()), deadline=Deadline.after(0.05)):
            pytest.fail("Lock acquired after a failing directory preparation")
    gc.collect()  # a failure nobody retrieved is reported once its task is collected
    assert unhandled == []


@pytest.mark.asyncio
async def test_expired_deadline_before_lock_open_opens_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    original_open = os.open

    async def slow_mkdir(directory: Path, *, deadline: Deadline) -> None:
        await asyncio.sleep(0.05)  # finishes after the deadline without noticing it

    def counting_open(path: str | Path, flags: int, mode: int = 0o777) -> int:
        opened.append(str(path))
        return original_open(path, flags, mode)

    monkeypatch.setattr("draive.codex.sessions.bounded_private_directory", slow_mkdir)
    monkeypatch.setattr(os, "open", counting_open)
    with pytest.raises(TimeoutError):
        async with session_lock(tmp_path, str(uuid4()), deadline=Deadline.after(0.01)):
            pytest.fail("Lock acquired after its deadline")
    await asyncio.sleep(0.1)  # a leaked worker would open the lock file meanwhile
    assert not [path for path in opened if path.endswith(".lock")]


@pytest.mark.asyncio
async def test_stalled_project_root_discovery_obeys_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stalled(directory: str, options: Mapping[str, BasicValue], *, managed: bool) -> str:
        await asyncio.sleep(5)
        return directory

    monkeypatch.setattr("draive.codex.runtime.project_root", stalled)
    loop = asyncio.get_running_loop()
    started = loop.time()
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexTimedOut):
            _ = [
                chunk
                async for chunk in codex_agent(
                    "stalled", config=_config(tmp_path).updating(timeout=0.3)
                ).call(input="hello")
            ]
    assert loop.time() - started < 2
