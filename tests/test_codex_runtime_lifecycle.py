import asyncio
import json
import os
import stat
import time
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from haiway import SubprocessMarker, ctx

from draive.codex import (
    Codex,
    CodexApiKey,
    CodexChatGPTToken,
    CodexConfig,
    CodexErrored,
    CodexExternalSandbox,
    CodexFailed,
    CodexNoSandbox,
    CodexProtocolError,
    CodexReadOnlySandbox,
    CodexRequest,
    CodexSessions,
    CodexTimedOut,
    CodexUnavailable,
    CodexWorkspaceSandbox,
    codex_agent,
)
from draive.codex._directories import Directories
from draive.codex.process import bundled_catalog
from draive.codex.runtime import _workspace  # pyright: ignore[reportPrivateUsage]
from draive.codex.types import CodexOutputTooLarge
from draive.multimodal import MultimodalContent, MultimodalContentPart, TextContent
from draive.tools import Tool, Toolbox, tool
from draive.utils import ProcessingEvent
from draive.utils._deadline import Deadline
from tests._codex_agent_cli import write_fake_agent_codex


def _config(path: Path, scenario: str = "text", **environment: str) -> CodexConfig:
    return CodexConfig(
        environment={"SCENARIO": scenario, "EVENT_LOG": str(path / "events"), **environment}
    )


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events").read_text().splitlines()]


async def _run(
    path: Path,
    config: CodexConfig,
    *,
    credential: CodexApiKey | CodexChatGPTToken | None = None,
    sessions: CodexSessions | None = None,
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
) -> list[MultimodalContentPart | ProcessingEvent]:
    async with ctx.scope(
        "test",
        disposables=(
            Codex(
                binary=write_fake_agent_codex(path),
                credential=credential or CodexApiKey(value="dummy"),
            ),
        ),
    ):
        return [
            chunk
            async for chunk in codex_agent(
                "lifecycle", sessions=sessions, config=config, tools=tools
            ).call(input="hi")
        ]


def _names(chunks: list[MultimodalContentPart | ProcessingEvent]) -> list[str]:
    return [chunk.event for chunk in chunks if isinstance(chunk, ProcessingEvent)]


def _text(chunks: list[MultimodalContentPart | ProcessingEvent]) -> str:
    return "".join(chunk.text for chunk in chunks if isinstance(chunk, TextContent))


@pytest.mark.asyncio
async def test_commentary_is_progress_not_answer(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "commentary"))
    assert _text(chunks) == "Answer"
    commentary = [
        chunk
        for chunk in chunks
        if isinstance(chunk, ProcessingEvent) and chunk.event == "codex.commentary"
    ]
    assert len(commentary) == 1
    assert commentary[0].meta["text"] == "Looking"


@pytest.mark.asyncio
async def test_null_phase_stays_answer(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "text"))
    assert _text(chunks) == "Hello\n\nWorld"
    assert "codex.commentary" not in _names(chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "error"),
    [
        ("badid", CodexProtocolError),
        ("terminal_error", CodexFailed),
        ("login_failed", CodexUnavailable),
        ("diverge", CodexProtocolError),
        ("interrupted", CodexErrored),
    ],
)
async def test_protocol_failures_are_typed_and_redacted(
    tmp_path: Path, scenario: str, error: type[Exception]
) -> None:
    with pytest.raises(error) as raised:
        await _run(tmp_path, _config(tmp_path, scenario))
    assert "secret" not in str(raised.value)


@pytest.mark.asyncio
async def test_retried_error_does_not_fail_the_turn(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "retry_error"))
    assert "codex.result" in _names(chunks)


@pytest.mark.asyncio
async def test_chatgpt_token_login_enables_experimental_api(tmp_path: Path) -> None:
    await _run(
        tmp_path,
        _config(tmp_path),
        credential=CodexChatGPTToken(access_token="token", account_id="account", plan_type="plus"),
    )
    events = _events(tmp_path)
    initialize = next(e["params"] for e in events if e.get("method") == "initialize")
    assert initialize["capabilities"] == {"experimentalApi": True}
    login = next(e["login"] for e in events if "login" in e)
    assert login == {
        "type": "chatgptAuthTokens",
        "accessToken": "token",
        "chatgptAccountId": "account",
        "chatgptPlanType": "plus",
    }


@pytest.mark.asyncio
async def test_api_key_login_keeps_experimental_api_off(tmp_path: Path) -> None:
    await _run(tmp_path, _config(tmp_path))
    events = _events(tmp_path)
    initialize = next(e["params"] for e in events if e.get("method") == "initialize")
    assert initialize["capabilities"] == {"experimentalApi": False}
    assert next(e["login"] for e in events if "login" in e)["type"] == "apiKey"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"turnId": None},
        {"threadId": None},
        {"turnId": "other-turn"},
        {"threadId": "other-thread"},
    ],
)
async def test_tool_call_requires_matching_thread_and_turn(
    tmp_path: Path, override: dict[str, str | None]
) -> None:
    @tool(name="read_marker")
    async def read_marker() -> str:
        pytest.fail("tool called for a mismatched request")

    with pytest.raises(CodexProtocolError):
        await _run(
            tmp_path,
            _config(tmp_path, "tool_ids", OVERRIDE=json.dumps(override)),
            tools=(read_marker,),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{}, {"project_root_markers": [".git"]}])
async def test_managed_workspace_stops_the_project_root_search(
    tmp_path: Path, settings: dict[str, Any]
) -> None:
    await _run(tmp_path, _config(tmp_path).updating(settings=settings))
    events = _events(tmp_path)
    assert tomllib.loads(events[0]["config"])["project_root_markers"] == []
    start = next(e["params"] for e in events if e.get("method") == "thread/start")
    assert start["config"]["project_root_markers"] == []  # the thread overrides agree


@pytest.mark.asyncio
async def test_configured_directory_keeps_the_project_root_markers(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = _config(tmp_path).updating(directory=str(workspace))
    await _run(tmp_path, config)
    assert "project_root_markers" not in tomllib.loads(_events(tmp_path)[0]["config"])


@pytest.mark.asyncio
async def test_policy_sets_only_the_managed_variables(tmp_path: Path) -> None:
    await _run(
        tmp_path,
        _config(tmp_path).updating(settings={"shell_environment_policy": {"inherit": "all"}}),
    )
    entry = _events(tmp_path)[0]
    policy = tomllib.loads(entry["config"])["shell_environment_policy"]
    assert policy["inherit"] == "all"
    assert set(policy["set"]) == {
        "TMPDIR",
        "HOME",
        "TMPPREFIX",
        *SubprocessMarker.fresh().environment,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {"shell_environment_policy": {"set": {"TMPDIR": "/elsewhere"}}},
        {"shell_environment_policy.set.TMPDIR": "/elsewhere"},
        {"shell_environment_policy": {"set": {"HOME": "/elsewhere"}}},
        {"shell_environment_policy.set.HOME": "/elsewhere"},
    ],
)
async def test_managed_policy_variables_are_rejected(
    tmp_path: Path, settings: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="managed by Draive"):
        await _run(tmp_path, _config(tmp_path).updating(settings=settings))
    assert not (tmp_path / "events").exists()


@pytest.mark.asyncio
async def test_policy_carries_the_marker_of_the_app_server(tmp_path: Path) -> None:
    await _run(tmp_path, _config(tmp_path))
    entry = _events(tmp_path)[0]
    policy = tomllib.loads(entry["config"])["shell_environment_policy"]
    assert policy["set"].get("HAIWAY_SUBPROCESS") == entry["marker"]
    assert "HAIWAY_SUBPROCESS" in policy["set"]


@pytest.mark.asyncio
async def test_every_run_has_a_marker_of_its_own(tmp_path: Path) -> None:
    await _run(tmp_path, _config(tmp_path))
    await _run(tmp_path, _config(tmp_path))
    first, second = (entry["marker"] for entry in _events(tmp_path) if "marker" in entry)
    assert first != second


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {"shell_environment_policy": {"set": {"HAIWAY_SUBPROCESS": "elsewhere"}}},
        {"shell_environment_policy.set.HAIWAY_SUBPROCESS": "elsewhere"},
    ],
)
async def test_marker_variables_are_rejected(tmp_path: Path, settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="managed by Draive"):
        await _run(tmp_path, _config(tmp_path).updating(settings=settings))


@pytest.mark.asyncio
async def test_default_policy_sets_path(tmp_path: Path) -> None:
    await _run(tmp_path, _config(tmp_path))
    entry = _events(tmp_path)[0]
    policy = tomllib.loads(entry["config"])["shell_environment_policy"]
    assert policy["inherit"] == "none"
    assert policy["set"]["PATH"] == "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    assert policy["set"]["TMPDIR"] != entry["tmpdir"]  # apart from the app-server


@pytest.mark.asyncio
async def test_zsh_heredocs_get_a_writable_prefix_within_the_temporary_directory_of_commands(
    tmp_path: Path,
) -> None:
    await _run(tmp_path, _config(tmp_path))
    entry = _events(tmp_path)[0]
    policy = tomllib.loads(entry["config"])["shell_environment_policy"]
    assert policy["set"]["TMPPREFIX"] == str(Path(entry["tmpdir"]).parent / "shell-tmp" / "zsh")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings",
    [
        {"shell_environment_policy": {"set": {"TMPPREFIX": "/elsewhere/zsh"}}},
        {"shell_environment_policy.set.TMPPREFIX": "/elsewhere/zsh"},
    ],
)
async def test_zsh_heredoc_prefix_of_the_caller_wins(
    tmp_path: Path, settings: dict[str, Any]
) -> None:
    await _run(tmp_path, _config(tmp_path).updating(settings=settings))
    policy = tomllib.loads(_events(tmp_path)[0]["config"])["shell_environment_policy"]
    assert policy["set"]["TMPPREFIX"] == "/elsewhere/zsh"


@pytest.mark.asyncio
async def test_commands_get_a_home_of_their_own_apart_from_the_app_server(tmp_path: Path) -> None:
    await _run(tmp_path, _config(tmp_path))
    entry = _events(tmp_path)[0]
    policy = tomllib.loads(entry["config"])["shell_environment_policy"]
    shell_home = policy["set"]["HOME"]
    assert shell_home == str(Path(entry["home"]).parent / "shell-home")
    assert shell_home != entry["home"]  # what the app-server reads is not what commands write
    assert shell_home != Path.home().as_posix()


@pytest.mark.asyncio
async def test_commands_get_a_temporary_directory_apart_from_the_app_server(
    tmp_path: Path,
) -> None:
    await _run(tmp_path, _config(tmp_path))
    entry = _events(tmp_path)[0]
    policy = tomllib.loads(entry["config"])["shell_environment_policy"]["set"]
    shell_temporary = str(Path(entry["home"]).parent / "shell-tmp")
    assert policy["TMPDIR"] == shell_temporary
    assert policy["TMPPREFIX"] == f"{shell_temporary}/zsh"
    assert policy["TMPDIR"] != entry["tmpdir"]  # what the app-server uses is not what commands do


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sandbox", "writable"),
    [
        (CodexWorkspaceSandbox(writable_roots=("/work",)), True),
        (CodexReadOnlySandbox(), False),
        (CodexExternalSandbox(), False),
        (CodexNoSandbox(), False),
    ],
)
async def test_the_home_of_commands_is_writable_within_the_workspace_sandbox_only(
    tmp_path: Path, sandbox: Any, writable: bool
) -> None:
    await _run(tmp_path, _config(tmp_path).updating(sandbox=sandbox))
    events = _events(tmp_path)
    shell_home = tomllib.loads(events[0]["config"])["shell_environment_policy"]["set"]["HOME"]
    turn = next(event for event in events if event.get("method") == "turn/start")
    policy = turn["params"]["sandboxPolicy"]
    if writable:
        shell_temporary = str(Path(shell_home).parent / "shell-tmp")
        assert policy["writableRoots"] == ["/work", shell_home, shell_temporary]
        assert policy["excludeTmpdirEnvVar"] is True  # the one of the app-server
    else:
        assert policy == sandbox.policy()  # only the variable is set


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("approval_policy", "home_writable"),
    [("never", True), ("untrusted", False), ("on-request", False)],
)
async def test_the_home_of_commands_is_writable_only_when_they_can_not_leave_the_sandbox(
    tmp_path: Path, approval_policy: Any, home_writable: bool
) -> None:
    sandbox = CodexWorkspaceSandbox(writable_roots=("/work",))
    await _run(
        tmp_path,
        _config(tmp_path).updating(sandbox=sandbox, approval_policy=approval_policy),
    )
    events = _events(tmp_path)
    shell_home = tomllib.loads(events[0]["config"])["shell_environment_policy"]["set"]["HOME"]
    shell_temporary = str(Path(shell_home).parent / "shell-tmp")
    turn = next(event for event in events if event.get("method") == "turn/start")
    roots = turn["params"]["sandboxPolicy"]["writableRoots"]
    assert roots == (
        ["/work", shell_home, shell_temporary] if home_writable else ["/work", shell_temporary]
    )


@pytest.mark.asyncio
async def test_the_temporary_directory_of_commands_stays_read_only_when_excluded(
    tmp_path: Path,
) -> None:
    sandbox = CodexWorkspaceSandbox(writable_roots=("/work",), exclude_tmpdir=True)
    await _run(tmp_path, _config(tmp_path).updating(sandbox=sandbox))
    events = _events(tmp_path)
    shell_home = tomllib.loads(events[0]["config"])["shell_environment_policy"]["set"]["HOME"]
    turn = next(event for event in events if event.get("method") == "turn/start")
    assert turn["params"]["sandboxPolicy"]["writableRoots"] == ["/work", shell_home]


@pytest.mark.asyncio
async def test_cancelled_consumer_interrupts_turn_and_kills_process(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def consume() -> None:
        async with ctx.scope(
            "test",
            disposables=(
                Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="k")),
            ),
        ):
            async for chunk in codex_agent("held", config=_config(tmp_path, "hold")).call(
                input="hi"
            ):
                if isinstance(chunk, ProcessingEvent) and chunk.event == "codex.started":
                    started.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    events = _events(tmp_path)
    interrupt = next(e for e in events if e.get("method") == "turn/interrupt")
    assert interrupt["params"]["turnId"] == "turn-1"
    with pytest.raises(ProcessLookupError):
        os.kill(events[0]["pid"], 0)


@pytest.mark.asyncio
async def test_timeout_interrupts_turn(tmp_path: Path) -> None:
    with pytest.raises(CodexTimedOut):
        await _run(tmp_path, _config(tmp_path, "hold").updating(timeout=1.0, stop_grace=0.5))
    events = _events(tmp_path)
    assert any(e.get("method") == "turn/interrupt" for e in events)
    with pytest.raises(ProcessLookupError):
        os.kill(events[0]["pid"], 0)


@pytest.mark.asyncio
async def test_early_stream_close_kills_process(tmp_path: Path) -> None:
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="k")),
        ),
    ):
        stream = codex_agent("early", config=_config(tmp_path, "hold")).call(input="hi")
        async for chunk in stream:
            if isinstance(chunk, ProcessingEvent) and chunk.event == "codex.started":
                break
        await stream.aclose()
    pid = _events(tmp_path)[0]["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


async def _catalog(path: Path, scenario: str, *, timeout: float, limit: int) -> None:
    await bundled_catalog(
        binary=write_fake_agent_codex(path),
        directories=Directories(*[str(path)] * 6),
        environment={"CATALOG": scenario, "CATALOG_PID": str(path / "pid")},
        deadline=Deadline.after(timeout),
        max_output_bytes=limit,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "error", "timeout"),
    # an output over the limit ends the read on its own, its deadline is only a bound - a short
    # one races the start of the process on a loaded machine
    [("hang", CodexTimedOut, 0.5), ("large", CodexOutputTooLarge, 30.0)],
)
async def test_bundled_catalog_is_bounded_and_killed(
    tmp_path: Path, scenario: str, error: type[Exception], timeout: float
) -> None:
    with pytest.raises(error):
        await _catalog(tmp_path, scenario, timeout=timeout, limit=1000)
    pid = int((tmp_path / "pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.asyncio
async def test_bundled_catalog_is_asked_to_terminate_before_it_is_killed(tmp_path: Path) -> None:
    with pytest.raises(CodexTimedOut):
        await _catalog(tmp_path, "terminate", timeout=1.0, limit=1000)
    assert (tmp_path / "pid.terminated").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


@pytest.mark.asyncio
async def test_bundled_catalog_error_output_does_not_block_the_process(tmp_path: Path) -> None:
    await _catalog(tmp_path, "noisy", timeout=5.0, limit=100_000)


@pytest.mark.asyncio
async def test_bundled_catalog_nested_too_deep_is_invalid(tmp_path: Path) -> None:
    with pytest.raises(CodexProtocolError, match=r"^Invalid Codex model catalog$"):
        await _catalog(tmp_path, "deep", timeout=10.0, limit=8_000_000)


@pytest.mark.asyncio
async def test_bundled_catalog_which_can_not_be_started_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(CodexUnavailable, match=r"^Unable to start Codex process$"):
        await bundled_catalog(
            binary=str(tmp_path / "missing" / "codex"),
            directories=Directories(*[str(tmp_path)] * 6),
            environment={},
            deadline=Deadline.after(5.0),
            max_output_bytes=1000,
        )


@pytest.mark.asyncio
async def test_config_staging_error_emits_failure_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failure(*args: object, **kwargs: object) -> None:
        raise OSError("private detail")

    monkeypatch.setattr(os, "replace", failure)
    events: list[str] = []
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="k")),
        ),
    ):
        with pytest.raises(CodexUnavailable):
            async for chunk in codex_agent("staging", config=_config(tmp_path)).call(input="hi"):
                if isinstance(chunk, ProcessingEvent):
                    events.append(chunk.event)
    assert events == ["codex.failed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["save", "read"])
async def test_session_record_errors_are_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    if failing == "save":

        def failure(*args: object) -> None:
            raise OSError("private detail")

        monkeypatch.setattr("draive.codex.sessions._save_session", failure)
    else:
        record = (
            tmp_path
            / "state"
            / "threads"
            / f"{CodexSessions.identifier('agent://codex/failing', thread)}.json"
        )
        record.mkdir(parents=True)  # reading a directory fails with an OSError
    events: list[str] = []
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="k")),
        ),
    ):
        with pytest.raises(CodexUnavailable) as raised:
            async for chunk in codex_agent(
                "failing", sessions=sessions, config=_config(tmp_path)
            ).call(thread=thread, input="hi"):
                if isinstance(chunk, ProcessingEvent):
                    events.append(chunk.event)
    assert "private" not in str(raised.value)
    assert events[-1] == "codex.failed"


@pytest.mark.asyncio
async def test_slow_session_record_obeys_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow(*args: object) -> None:
        time.sleep(1.0)

    monkeypatch.setattr("draive.codex.sessions._save_session", slow)
    started = time.monotonic()
    with pytest.raises(CodexTimedOut):
        await _run(
            tmp_path,
            _config(tmp_path).updating(timeout=0.3),
            sessions=CodexSessions(state_directory=str(tmp_path / "state")),
        )
    assert time.monotonic() - started < 0.8


@pytest.mark.asyncio
async def test_reused_session_directories_are_cleared_and_private(tmp_path: Path) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    agent = codex_agent("reuse", sessions=sessions, config=_config(tmp_path))
    run = Path(tmp_path / "state" / "runs" / CodexSessions.identifier(agent.identity.uri, thread))
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="k")),
        ),
    ):
        _ = [chunk async for chunk in agent.call(thread=thread, input="first")]
        for name in ("home", "codex", "tmp", "shell-home", "shell-tmp"):
            (run / name).chmod(0o777)
        (run / "shell-home" / "cache").write_text("previous run")
        (run / "tmp" / "leftover").write_text("previous run")
        (run / "tmp" / "directory").mkdir()
        (run / "tmp" / "directory" / "nested").write_text("previous run")
        (run / "shell-tmp" / "leftover").write_text("previous run")
        _ = [chunk async for chunk in agent.call(thread=thread, input="second")]
    assert list((run / "tmp").iterdir()) == []
    assert list((run / "shell-tmp").iterdir()) == []
    assert (run / "shell-home" / "cache").read_text() == "previous run"  # persists with the session
    for name in ("home", "codex", "tmp", "shell-home", "shell-tmp"):
        assert stat.S_IMODE((run / name).stat().st_mode) == 0o700


def _request() -> CodexRequest:
    return CodexRequest(
        binary="codex",
        credential=CodexApiKey(value="dummy"),
        config=CodexConfig(),
        instructions="",
        content=MultimodalContent.of("hi"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancellation"])
async def test_ephemeral_workspace_exists_during_the_run_and_is_gone_after(outcome: str) -> None:
    raised: type[BaseException] | None = {
        "success": None,
        "failure": RuntimeError,
        "cancellation": asyncio.CancelledError,
    }[outcome]
    root: Path | None = None
    try:
        async with _workspace(_request(), Deadline.after(5)) as (workspace, mapping):
            root = workspace
            assert mapping is None
            assert root.is_dir()
            assert root.name.startswith("draive-codex-")
            (root / "file").write_text("content")
            if raised is not None:
                raise raised()
    except BaseException as exc:
        assert raised is not None
        assert isinstance(exc, raised)
    else:
        assert raised is None
    assert root is not None
    assert not root.exists()


@pytest.mark.asyncio
async def test_ephemeral_workspace_creation_failure_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    occupied = tmp_path / "occupied"
    occupied.write_text("")
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(occupied))
    with pytest.raises(CodexUnavailable, match="Unable to prepare Codex workspace"):
        async with _workspace(_request(), Deadline.after(5)):
            pytest.fail("the workspace must not be entered")


@pytest.mark.asyncio
async def test_a_missing_system_temporary_directory_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing() -> str:
        raise FileNotFoundError("No usable temporary directory found")

    monkeypatch.setattr("tempfile.gettempdir", missing)
    with pytest.raises(CodexUnavailable, match="Unable to prepare Codex workspace"):
        async with _workspace(_request(), Deadline.after(5)):
            pytest.fail("the workspace must not be entered")
