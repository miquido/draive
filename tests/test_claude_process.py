import asyncio
import gc
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import AsyncGenerator, Generator
from contextlib import aclosing, asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from haiway import Missing, State, SubprocessException, ctx
from haiway.attributes import ValidationError
from haiway.helpers import processes as haiway_processes

from draive.claude import (
    ClaudeCodeAccessToken,
    ClaudeCodeConfig,
    ClaudeCodeEnded,
    ClaudeCodeFailure,
    ClaudeCodeHandlerFailed,
    ClaudeCodeNewSession,
    ClaudeCodeNoSandbox,
    ClaudeCodeOAuthToken,
    ClaudeCodeOutputTooLarge,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDecision,
    ClaudeCodePermissionDeny,
    ClaudeCodePermissionRequest,
    ClaudeCodePermissionRule,
    ClaudeCodeResult,
    ClaudeCodeResumedSession,
    ClaudeCodeStarted,
    ClaudeCodeSuccess,
    ClaudeCodeText,
    ClaudeCodeTimedOut,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
)
from draive.claude import events as events_module
from draive.claude import process as process_module
from draive.claude.permissions import DENIED_WITHOUT_HANDLER
from draive.claude.process import run_process
from draive.claude.workspace import CREDENTIALS_FILE, ClaudeCodeWorkspace
from tests._claude_cli import (
    SECRET,
    alive,
    launch_for,
    write_fake_claude,
)

NEW_SESSION = "11111111-1111-5111-8111-111111111111"
OLD_SESSION = "22222222-2222-5222-8222-222222222222"


async def _events(launch: Any) -> list[Any]:
    return [event async for event in run_process(launch)]


def _recorded(directory: Path) -> Any:
    return json.loads((directory / "record.json").read_text())


async def _eventually(condition: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True

        await asyncio.sleep(0.05)

    return condition()


def _runs(tmp_path: Path) -> list[int]:
    # the fakes started within the test, each leading its group
    return [int(pid) for path in tmp_path.rglob("pids") for pid in path.read_text().split()]


@pytest.fixture(autouse=True)
def _no_run_outlives_its_test(tmp_path: Path) -> Generator[None]:
    # whatever a test ends with, a process of a run left running is killed with its group and
    # fails it - only one which is still the fake of this test, an identifier can be reused
    yield
    left = [
        pid
        for pid in _runs(tmp_path)
        if alive(pid)
        and str(tmp_path)
        in subprocess.run(
            ["ps", "-ww", "-o", "command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    ]
    for pid in left:
        with suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)

    assert not left, "a process of a run outlived its test"


@pytest.mark.asyncio
async def test_run_streams_events_in_order(tmp_path: Path) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, prompt="ping"))

    assert [type(event) for event in events] == [
        ClaudeCodeStarted,
        ClaudeCodeText,
        ClaudeCodeResult,
    ]
    started, text, result = events
    assert started.model == "fake-model"
    assert text.text == "echo: ping"
    assert result.failed is False
    assert result.cost_usd == 0.5


@pytest.mark.asyncio
async def test_tools_are_reported_between_texts(tmp_path: Path) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "tools"))

    assert [type(event) for event in events] == [
        ClaudeCodeStarted,
        ClaudeCodeText,
        ClaudeCodeToolUse,
        ClaudeCodeToolResult,
        ClaudeCodeText,
        ClaudeCodeResult,
    ]


@pytest.mark.asyncio
async def test_a_sandbox_which_failed_to_start_fails_the_run_as_unavailable(
    tmp_path: Path,
) -> None:
    with pytest.raises(ClaudeCodeUnavailable, match="Failed to create bridge sockets"):
        await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "sandbox_failed"))


@pytest.mark.asyncio
async def test_a_command_printing_the_text_of_a_failed_sandbox_does_not_fail_the_run(
    tmp_path: Path,
) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "command_failed"))

    assert isinstance(events[-1], ClaudeCodeResult)
    assert [event.failed for event in events if isinstance(event, ClaudeCodeToolResult)] == [True]


@pytest.mark.asyncio
async def test_a_tool_other_than_bash_printing_the_text_of_a_failed_sandbox_does_not_fail_the_run(
    tmp_path: Path,
) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "other_tool_failed"))

    assert isinstance(events[-1], ClaudeCodeResult)
    assert [event.failed for event in events if isinstance(event, ClaudeCodeToolResult)] == [True]


@pytest.mark.asyncio
async def test_the_prompt_is_sent_through_the_input_and_not_the_arguments(tmp_path: Path) -> None:
    await _events(launch_for(write_fake_claude(tmp_path), tmp_path, prompt="PROMPT-MARKER"))

    recorded = _recorded(tmp_path)
    assert "PROMPT-MARKER" not in " ".join(recorded["arguments"])
    assert json.loads(recorded["line"])["message"]["content"] == [
        {"type": "text", "text": "PROMPT-MARKER"}
    ]
    assert recorded["directory"].endswith("work")


def _open_descriptors() -> dict[int, tuple[int, int]]:
    # what each open descriptor refers to, a number alone can be reused
    identities: dict[int, tuple[int, int]] = {}
    for name in os.listdir("/dev/fd"):
        try:
            status = os.fstat(int(name))

        except OSError:  # the descriptor of the listing itself, closed by now
            continue

        identities[int(name)] = (status.st_dev, status.st_ino)

    return identities


@pytest.mark.asyncio
async def test_the_credential_is_handed_over_through_a_descriptor_only(tmp_path: Path) -> None:
    gc.collect()  # the garbage of earlier tests closes its descriptors now, not during the run
    descriptors = _open_descriptors()

    await _events(launch_for(write_fake_claude(tmp_path), tmp_path))

    await asyncio.sleep(0.1)  # the pipes of the process are closed by the loop
    # unrelated descriptors may close meanwhile (garbage of earlier tests), none may be added -
    # also not under the number of one which closed
    assert _open_descriptors().items() <= descriptors.items()  # nothing of the run is left open
    recorded = _recorded(tmp_path)
    assert recorded["key"] == SECRET
    assert recorded["variable"] == "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR"
    assert recorded["environment"][recorded["variable"]].isdigit()
    assert SECRET not in json.dumps(recorded["arguments"])
    assert SECRET not in json.dumps(recorded["environment"])


@pytest.mark.asyncio
async def test_oauth_tokens_use_their_own_descriptor(tmp_path: Path) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        credential=ClaudeCodeOAuthToken(value="sk-ant-oat-token"),
    )

    await _events(launch)

    recorded = _recorded(tmp_path)
    assert recorded["key"] == "sk-ant-oat-token"
    assert recorded["variable"] == "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR"


@pytest.mark.asyncio
async def test_runs_without_a_credential_have_no_descriptor(tmp_path: Path) -> None:
    await _events(launch_for(write_fake_claude(tmp_path), tmp_path, credential=Missing))

    recorded = _recorded(tmp_path)
    assert recorded["key"] is None
    assert recorded["variable"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("link", [None, "elsewhere"])
async def test_an_access_token_without_the_credentials_link_of_the_run_never_starts(
    tmp_path: Path,
    link: str | None,
) -> None:
    token = ClaudeCodeAccessToken(
        value="sk-ant-oat01-access",
        scopes=("user:inference",),
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace:
        configuration = Path(workspace.config_directory)
        configuration.mkdir(parents=True, exist_ok=True)
        if link is not None:  # i.e. left by an earlier run, or the file of the user
            (configuration / CREDENTIALS_FILE).symlink_to(tmp_path / link)

        with pytest.raises(ClaudeCodeUnavailable) as raised:
            await _events(
                launch_for(
                    write_fake_claude(tmp_path), tmp_path, credential=token, workspace=workspace
                )
            )

        assert list(workspace.launch.path.iterdir()) == []  # nothing of the launch is written

    assert "claude_code_agent" in str(raised.value)
    assert token.value not in str(raised.value)
    assert not (tmp_path / "record.json").exists()
    assert _runs(tmp_path) == []


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
async def test_an_unreadable_credentials_link_never_starts(tmp_path: Path) -> None:
    token = ClaudeCodeAccessToken(
        value="sk-ant-oat01-access",
        scopes=("user:inference",),
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace:
        configuration = Path(workspace.config_directory)
        configuration.mkdir(parents=True, exist_ok=True)
        configuration.chmod(0)
        try:
            with pytest.raises(ClaudeCodeUnavailable, match="credentials link") as raised:
                await _events(
                    launch_for(
                        write_fake_claude(tmp_path), tmp_path, credential=token, workspace=workspace
                    )
                )

        finally:
            configuration.chmod(0o700)

    assert str(configuration) not in str(raised.value)
    assert not (tmp_path / "record.json").exists()


@pytest.mark.asyncio
async def test_an_access_token_with_the_credentials_link_of_the_run_starts(tmp_path: Path) -> None:
    token = ClaudeCodeAccessToken(
        value="sk-ant-oat01-access",
        scopes=("user:inference",),
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace:
        configuration = Path(workspace.config_directory)
        configuration.mkdir(parents=True, exist_ok=True)
        (configuration / CREDENTIALS_FILE).symlink_to(workspace.launch.path / CREDENTIALS_FILE)
        await _events(
            launch_for(write_fake_claude(tmp_path), tmp_path, credential=token, workspace=workspace)
        )

    recorded = _recorded(tmp_path)
    assert recorded["key"] is None
    assert recorded["variable"] is None


@pytest.mark.asyncio
async def test_the_parent_environment_does_not_reach_the_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the parent is typically Claude Code itself
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "parent-key")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://parent-collector")
    monkeypatch.setenv("SOME_PARENT_SECRET", "parent-secret")

    await _events(launch_for(write_fake_claude(tmp_path), tmp_path))

    environment = _recorded(tmp_path)["environment"]
    for name in (
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "ANTHROPIC_API_KEY",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "SOME_PARENT_SECRET",
    ):
        assert name not in environment

    assert environment["HOME"] == str(tmp_path / "home")
    assert environment["CLAUDE_CONFIG_DIR"] == str(tmp_path / "claude")
    assert environment["PATH"] == os.environ["PATH"]


@pytest.mark.asyncio
async def test_sessions_are_passed_through_the_arguments(tmp_path: Path) -> None:
    binary = write_fake_claude(tmp_path)

    new = await _events(
        launch_for(binary, tmp_path, session=ClaudeCodeNewSession(identifier=NEW_SESSION))
    )
    assert new[0].session_id == NEW_SESSION

    resumed = await _events(
        launch_for(binary, tmp_path, session=ClaudeCodeResumedSession(identifier=OLD_SESSION))
    )
    assert resumed[0].session_id == OLD_SESSION


@pytest.mark.asyncio
async def test_lines_larger_than_the_default_stream_limit_are_read(tmp_path: Path) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "bigline"))

    result = next(event for event in events if isinstance(event, ClaudeCodeToolResult))
    assert len(result.content) == 300_000
    assert isinstance(events[-1], ClaudeCodeResult)


@pytest.mark.asyncio
async def test_a_line_above_the_output_limit_is_refused(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "bigline", max_output_bytes=100_000)

    with pytest.raises(ClaudeCodeOutputTooLarge) as raised:
        await _events(launch)

    assert raised.value.session_id is not None


@pytest.mark.asyncio
async def test_the_output_above_the_limit_as_a_whole_is_refused(tmp_path: Path) -> None:
    # every line is within the limit, together they are not
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "manylines", max_output_bytes=10_000)

    with pytest.raises(ClaudeCodeOutputTooLarge):
        await _events(launch)


@pytest.mark.asyncio
@pytest.mark.parametrize("env", [{}, {"FAKE_CLAUDE_STUBBORN": "1"}])
async def test_a_process_staying_alive_above_the_output_limit_is_stopped(
    tmp_path: Path, env: dict[str, str]
) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        "manylines_alive",
        max_output_bytes=10_000,
        grace=0.3,
        env=env,
    )
    started = time.monotonic()

    with pytest.raises(ClaudeCodeOutputTooLarge):
        await _events(launch)

    assert time.monotonic() - started < 10
    child = int((tmp_path / "child.pid").read_text().split()[0])
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_the_output_within_the_limit_is_read(tmp_path: Path) -> None:
    events = await _events(
        launch_for(write_fake_claude(tmp_path), tmp_path, "manylines", max_output_bytes=1_000_000)
    )

    assert isinstance(events[-1], ClaudeCodeResult)


@pytest.mark.parametrize("limit", [0, -1])
def test_the_output_limit_has_to_be_positive(limit: int) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConfig(max_output_bytes=limit)


@pytest.mark.asyncio
async def test_a_flood_of_error_output_does_not_block_the_process(tmp_path: Path) -> None:
    events = await asyncio.wait_for(
        _events(launch_for(write_fake_claude(tmp_path), tmp_path, "stderr_flood")),
        timeout=20,
    )

    assert isinstance(events[-1], ClaudeCodeResult)
    assert events[-1].outcome == ClaudeCodeSuccess(text="survived", terminal_reason="completed")


@pytest.mark.asyncio
async def test_lines_which_are_not_events_are_skipped(tmp_path: Path) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "garbage"))

    assert [type(event) for event in events] == [
        ClaudeCodeStarted,
        ClaudeCodeText,
        ClaudeCodeResult,
    ]


@pytest.mark.asyncio
async def test_a_failed_turn_is_reported_by_its_result(tmp_path: Path) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "error401"))

    # the synthetic error message is not text, the failure is the result
    assert [type(event) for event in events] == [ClaudeCodeStarted, ClaudeCodeResult]
    assert events[-1].outcome == ClaudeCodeFailure(
        reason="Invalid API key",
        subtype="success",  # Claude Code reports it for a turn which failed with an API error
        api_error_status=401,
        terminal_reason="api_error",
    )


@pytest.mark.asyncio
async def test_a_consumer_pausing_after_the_process_exited_receives_the_rest_of_its_output(
    tmp_path: Path,
) -> None:
    events: list[Any] = []
    async for event in run_process(launch_for(write_fake_claude(tmp_path), tmp_path, "error401")):
        events.append(event)
        await asyncio.sleep(2.5)  # the process wrote its result and exited meanwhile

    assert [type(event) for event in events] == [ClaudeCodeStarted, ClaudeCodeResult]


@pytest.mark.asyncio
async def test_the_descriptions_of_load_errors_are_redacted(tmp_path: Path) -> None:
    errors = json.dumps(
        [{"name": "docs", "type": "auth", "message": f"rejected {SECRET} for the server"}]
    )
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        env={"FAKE_CLAUDE_MCP_ERRORS": errors},
    )

    events = await _events(launch)

    started = events[0]
    assert isinstance(started, ClaudeCodeStarted)
    assert [error.message for error in started.mcp_server_errors] == ["rejected *** for the server"]


_SECRET_EVENTS = [
    events_module.ClaudeCodeStarted(
        session_id="s",
        model=f"m {SECRET}",
        tools=(f"t {SECRET}",),
        mcp_servers=(events_module.ClaudeCodeMCPServer(name=SECRET, status="failed"),),
        mcp_server_errors=(
            events_module.ClaudeCodeLoadError(name="x", category="c", message=f"m {SECRET}"),
        ),
        plugin_errors=(events_module.ClaudeCodeLoadError(name="p", category="c", message=SECRET),),
    ),
    events_module.ClaudeCodeText(text=f"a {SECRET} b", parent="p"),
    events_module.ClaudeCodeDelta(text=SECRET),
    events_module.ClaudeCodeReasoning(text=SECRET),
    events_module.ClaudeCodeReasoningDelta(text=SECRET),
    events_module.ClaudeCodeToolUse(
        identifier="t1",
        tool="Bash",
        arguments={"command": f"echo {SECRET}", SECRET: [1, 2.5, None, True, {"k": SECRET}]},
    ),
    events_module.ClaudeCodeToolResult(identifier="t1", content=SECRET, failed=True),
    events_module.ClaudeCodeCompacted(trigger=SECRET, pre_tokens=10),
    events_module.ClaudeCodeRetrying(attempt=1, error=SECRET, error_status=500),
    events_module.ClaudeCodeRateLimit(status=SECRET, resets_at=5, utilization=0.5),
    events_module.ClaudeCodeResult(
        outcome=events_module.ClaudeCodeSuccess(text=SECRET, structured_output={"a": SECRET}),
        session_id="s",
        usage=(events_module.ClaudeCodeUsage(model="m", input_tokens=1, cost_usd=0.1),),
    ),
    events_module.ClaudeCodeResult(
        outcome=events_module.ClaudeCodeFailure(reason=SECRET, api_error_status=401),
        session_cost_usd=0.5,
    ),
]


@pytest.mark.parametrize(
    "event", _SECRET_EVENTS, ids=[type(event).__name__ for event in _SECRET_EVENTS]
)
def test_every_value_of_every_event_is_redacted(event: Any) -> None:
    redacted = process_module._redacted(event, ("", SECRET))

    assert type(redacted) is type(event)
    assert SECRET not in redacted.to_json()
    # nothing but the secret changes
    assert redacted.to_json() == event.to_json().replace(SECRET, "***")
    assert process_module._redacted(redacted, (SECRET,)) is redacted


def test_a_secret_containing_another_one_is_redacted_whole() -> None:
    # the credential is a part of the telemetry header which is redacted as well
    header = "Authorization=Bearer sk-123,x-team=secret"
    event = events_module.ClaudeCodeText(text=f"sent {header} now", parent="p")

    redacted = process_module._redacted(event, ("sk-123", header))

    assert redacted == event.updating(text="sent *** now")


def test_an_event_which_is_no_json_is_redacted_too() -> None:
    # Python reads NaN and Infinity of a line, which JSON can not write back
    event = events_module.ClaudeCodeToolUse(
        identifier="t1", tool="Bash", arguments={"limit": float("inf"), "command": SECRET}
    )

    redacted = process_module._redacted(event, (SECRET,))

    assert redacted == event.updating(arguments={"limit": float("inf"), "command": "***"})


@pytest.mark.asyncio
async def test_a_process_ending_without_a_result_fails_with_redacted_error_output(
    tmp_path: Path,
) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "noresult")

    with pytest.raises(ClaudeCodeEnded, match="without a result") as raised:
        await _events(launch)

    assert raised.value.exit_code == 3
    assert "fatal: bad credentials" in raised.value.stderr
    assert SECRET not in raised.value.stderr
    assert "***" in raised.value.stderr
    assert SECRET not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("grace", [0.1, 0.5])
async def test_a_process_closing_its_output_without_exiting_is_unfinished(
    tmp_path: Path,
    grace: float,
) -> None:
    # also with a short grace, which is not to make the run wait for its deadline
    launch = launch_for(
        write_fake_claude(tmp_path), tmp_path, "closed_output", grace=grace, timeout=20.0
    )

    started = time.monotonic()
    with pytest.raises(ClaudeCodeUnfinished, match="output ended without a result") as raised:
        await _events(launch)

    assert time.monotonic() - started < 10.0
    assert raised.value.stderr is not None
    assert "closing the output" in raised.value.stderr


@pytest.mark.asyncio
async def test_a_missing_executable_is_unavailable(tmp_path: Path) -> None:
    with pytest.raises(ClaudeCodeUnavailable, match="failed to start"):
        await _events(launch_for(str(tmp_path / "missing"), tmp_path))


@pytest.mark.asyncio
async def test_a_missing_working_directory_is_unavailable(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path)
    launch = launch.updating(
        workspace=launch.workspace.updating(directory=str(tmp_path / "missing"))
    )

    with pytest.raises(ClaudeCodeUnavailable):
        await _events(launch)


@pytest.mark.asyncio
async def test_the_deadline_stops_the_process_and_its_children(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "hang", timeout=1.0)
    started = time.monotonic()

    with pytest.raises(ClaudeCodeTimedOut, match="timed out after 1 seconds"):
        await _events(launch)

    assert time.monotonic() - started < 10
    child = int((tmp_path / "child.pid").read_text().split()[0])
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_closing_the_stream_stops_the_process_and_its_children(tmp_path: Path) -> None:
    async with ClaudeCodeWorkspace.prepare(
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()), None
    ) as workspace:
        stream = run_process(
            launch_for(
                write_fake_claude(tmp_path),
                tmp_path,
                "hang",
                tools=("Bash",),
                sandbox=ClaudeCodeNoSandbox(),
                workspace=workspace,
            )
        )
        try:
            async for event in stream:
                if isinstance(event, ClaudeCodeText):
                    break  # the consumer is done before the end of the run

        finally:
            await stream.aclose()

    child = int((tmp_path / "child.pid").read_text().split()[0])
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_cancellation_stops_the_process_and_its_children(tmp_path: Path) -> None:
    reading = asyncio.Event()

    async def consume() -> None:
        async for event in run_process(launch_for(write_fake_claude(tmp_path), tmp_path, "hang")):
            if isinstance(event, ClaudeCodeText):
                reading.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(reading.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    child = int((tmp_path / "child.pid").read_text().split()[0])
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_process_ignoring_termination_is_killed_after_the_grace(tmp_path: Path) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        "hang",
        grace=0.5,
        env={"FAKE_CLAUDE_STUBBORN": "1"},
    )
    stream = run_process(launch)
    try:
        async for event in stream:
            if isinstance(event, ClaudeCodeText):
                break

    finally:
        started = time.monotonic()
        await stream.aclose()

    elapsed = time.monotonic() - started
    assert 1.4 <= elapsed < 10  # interrupted, closed and terminated first, one grace each
    child = int((tmp_path / "child.pid").read_text().split()[0])
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_consumer_failure_stops_the_process(tmp_path: Path) -> None:
    # a failure within the loop does not close the stream, its owner does
    with pytest.raises(RuntimeError, match="consumer"):
        async with aclosing(
            run_process(launch_for(write_fake_claude(tmp_path), tmp_path, "hang"))
        ) as stream:
            async for event in stream:
                if isinstance(event, ClaudeCodeText):
                    raise RuntimeError("consumer failed")

    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


def _children(tmp_path: Path) -> list[int]:
    path = tmp_path / "child.pid"
    # not written when the fake failed before, which is what a test should report
    return [int(pid) for pid in path.read_text().split()] if path.exists() else []


@pytest.mark.asyncio
async def test_children_outliving_a_finished_run_are_stopped(tmp_path: Path) -> None:
    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "orphans"))

    assert isinstance(events[-1], ClaudeCodeResult)
    children = _children(tmp_path)
    assert len(children) == 2
    for child in children:  # one in the group of the process, one which left it
        assert await _eventually(lambda child=child: not alive(child))


@pytest.mark.asyncio
async def test_children_detached_from_the_process_group_stop_with_the_deadline(
    tmp_path: Path,
) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        "hang",
        timeout=1.0,
        env={"FAKE_CLAUDE_DETACH": "1"},
    )

    with pytest.raises(ClaudeCodeTimedOut, match="timed out"):
        await _events(launch)

    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_children_detached_from_the_process_group_stop_when_the_stream_is_closed(
    tmp_path: Path,
) -> None:
    stream = run_process(
        launch_for(write_fake_claude(tmp_path), tmp_path, "hang", env={"FAKE_CLAUDE_DETACH": "1"})
    )
    try:
        async for event in stream:
            if isinstance(event, ClaudeCodeText):
                break

    finally:
        await stream.aclose()

    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_process_left_without_a_parent_by_the_interrupt_is_killed_after_a_cancelled_run(
    tmp_path: Path,
) -> None:
    # the interrupt kills the command, what it detached is found only by what was taken before
    reading = asyncio.Event()
    launch = _permission_launch(tmp_path, scenario="command")

    async def consume() -> None:
        async for event in run_process(launch):
            if isinstance(event, ClaudeCodeText):
                reading.set()

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(reading.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert [line["type"] for line in _received(tmp_path)] == ["user", "control_request"]
        (orphan,) = _children(tmp_path)
        assert await _eventually(lambda: not alive(orphan))

    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for child in _children(tmp_path):  # the orphan has no group of the run to be killed with
            if alive(child):
                os.kill(child, signal.SIGKILL)


@pytest.mark.asyncio
async def test_the_deadline_stops_the_process_while_the_consumer_is_paused(
    tmp_path: Path,
) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "hang", timeout=1.0, grace=0.3)
    stream = run_process(launch)
    try:
        async for event in stream:
            if isinstance(event, ClaudeCodeText):
                # the stream is not resumed until the process is gone, with its group
                (run,) = _runs(tmp_path)
                (child,) = _children(tmp_path)
                assert await _eventually(
                    lambda run=run, child=child: not alive(run) and not alive(child), timeout=8
                )
                break

    finally:
        await stream.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["echo", "error401"])  # waits for its input, exits
async def test_a_result_written_before_the_deadline_reaches_a_consumer_paused_past_it(
    tmp_path: Path,
    scenario: str,
) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, scenario, timeout=1.0, grace=0.1)
    events: list[Any] = []
    async with aclosing(run_process(launch)) as stream:
        async for event in stream:
            if not events:
                # the result is written meanwhile, the deadline stops the process nonetheless
                await asyncio.sleep(2.5)
                (run,) = _runs(tmp_path)
                assert not alive(run)

            events.append(event)

    assert isinstance(events[-1], ClaudeCodeResult)


@pytest.mark.asyncio
async def test_unrelated_processes_are_left_alone(tmp_path: Path) -> None:
    bystander = await asyncio.create_subprocess_exec("sleep", "300")
    try:
        await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "orphans"))
        assert await _eventually(lambda: not alive(_children(tmp_path)[0]))

        assert bystander.returncode is None
        assert alive(bystander.pid)

    finally:
        bystander.kill()
        await bystander.wait()
        for child in _children(tmp_path):  # whatever could not be tracked on this platform
            try:
                os.kill(child, 9)

            except ProcessLookupError:
                pass


@pytest.mark.asyncio
async def test_the_deadline_terminates_gracefully_before_it_kills(tmp_path: Path) -> None:
    flag = tmp_path / "terminated.flag"
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        "hang",
        timeout=1.0,
        grace=0.5,
        env={"FAKE_CLAUDE_GRACEFUL": str(flag)},
    )
    started = time.monotonic()

    with pytest.raises(ClaudeCodeTimedOut, match="timed out"):
        await _events(launch)

    assert flag.read_text() == "terminated"  # it had the chance to stop its own children
    # interrupted and closed first, one grace each, killed only after another one
    assert 1.9 <= time.monotonic() - started < 6


@pytest.mark.asyncio
async def test_the_deadline_kills_a_process_which_does_not_terminate(tmp_path: Path) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        "hang",
        timeout=1.0,
        grace=0.5,
        env={"FAKE_CLAUDE_STUBBORN": "1"},
    )
    started = time.monotonic()

    with pytest.raises(ClaudeCodeTimedOut, match="timed out"):
        await _events(launch)

    assert 2.4 <= time.monotonic() - started < 8  # the deadline and then three graces
    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_consumer_holding_the_result_past_the_deadline_is_not_failed(
    tmp_path: Path,
) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "echo", timeout=0.8)
    events: list[Any] = []

    async for event in run_process(launch):
        events.append(event)
        if isinstance(event, ClaudeCodeResult):
            await asyncio.sleep(1.5)  # the deadline passes while the consumer holds the result

    assert isinstance(events[-1], ClaudeCodeResult)


@pytest.mark.asyncio
async def test_the_session_reported_before_a_crash_is_kept_in_the_failure(tmp_path: Path) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        "init_then_exit",
        session=ClaudeCodeNewSession(identifier=NEW_SESSION),
    )

    with pytest.raises(ClaudeCodeEnded, match="without a result") as raised:
        await _events(launch)

    assert raised.value.session_id == NEW_SESSION
    assert raised.value.exit_code == 4


@pytest.mark.asyncio
async def test_credentials_are_redacted_across_the_boundaries_of_the_error_output(
    tmp_path: Path,
) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "split_secret")

    with pytest.raises(ClaudeCodeEnded) as raised:
        await _events(launch)

    stderr = raised.value.stderr
    # written in two parts with the output cut to its tail between them
    assert SECRET[:10] not in stderr
    assert SECRET[10:] not in stderr
    assert "***" in stderr
    assert len(stderr) < 9000  # bounded


@pytest.mark.asyncio
async def test_waiting_for_the_error_output_does_not_swallow_cancellation(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "stderr_held")
    consuming = asyncio.create_task(_events(launch))
    try:
        # the process has ended, a child holds its error output which is waited for
        await _eventually((tmp_path / "child.pid").exists)
        await asyncio.sleep(0.4)

        consuming.cancel()

        with pytest.raises(asyncio.CancelledError):
            await consuming

    finally:
        for child in _children(tmp_path):
            try:
                os.kill(child, 9)

            except ProcessLookupError:
                pass


@pytest.mark.asyncio
async def test_output_written_after_the_run_reaches_nobody(tmp_path: Path) -> None:
    problems: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: problems.append(context))
    try:
        events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "late_output"))
        assert isinstance(events[-1], ClaudeCodeResult)

        await asyncio.sleep(3.5)  # a child which held the output writes now, the run is long over

    finally:
        loop.set_exception_handler(None)
        for child in _children(tmp_path):
            try:
                os.kill(child, 9)

            except ProcessLookupError:
                pass

    assert problems == []


@pytest.mark.asyncio
async def test_the_files_of_the_launch_are_private(tmp_path: Path) -> None:
    async with ClaudeCodeWorkspace.prepare(
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()), None
    ) as workspace:
        launch = launch_for(
            write_fake_claude(tmp_path),
            tmp_path,
            tools=("Bash",),
            sandbox=ClaudeCodeNoSandbox(),
            instructions="rules of very-secret",
            mcp_servers={
                "docs": {
                    "type": "http",
                    "url": "https://docs",
                    "headers": {"Authorization": "very-secret"},
                }
            },
            workspace=workspace,
        )

        await _events(launch)

    recorded = _recorded(tmp_path)
    assert "very-secret" not in json.dumps(recorded["arguments"])
    assert "very-secret" in json.dumps(recorded["mcp_servers"])
    assert recorded["instructions"] == "rules of very-secret"
    assert "enabledPlugins" in recorded["settings"]
    assert recorded["files"]["shell-environment.sh"]["mode"] == "0o600"
    assert recorded["directory_mode"] == "0o700"


class _Marker(State):
    value: str


def _replies(events: list[Any]) -> list[Any]:
    return [
        json.loads(event.text.removeprefix("reply: "))
        for event in events
        if isinstance(event, ClaudeCodeText) and event.text.startswith("reply: ")
    ]


def _received(directory: Path) -> list[Any]:
    path = directory / "received.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _permission_launch(
    directory: Path,
    handling: Any = Missing,
    scenario: str = "permission",
    **options: Any,
) -> Any:
    env = {
        "FAKE_CLAUDE_RECEIVED": str(directory / "received.jsonl"),
        "FAKE_CLAUDE_EOF": str(directory / "eof.txt"),
        "FAKE_CLAUDE_INPUT": json.dumps({"file_path": "a.txt", "content": "secret body"}),
        **options.pop("env", {}),
    }
    launch = launch_for(write_fake_claude(directory), directory, scenario, env=env, **options)
    return launch if handling is Missing else launch.updating(handling=handling)


@pytest.mark.asyncio
async def test_the_prompt_is_a_user_message_and_the_input_ends_after_the_result(
    tmp_path: Path,
) -> None:
    launch = _permission_launch(tmp_path, scenario="echo")

    events = await _events(launch)

    assert isinstance(events[-1], ClaudeCodeResult)
    (message,) = _received(tmp_path)
    assert message["type"] == "user"
    assert message["message"]["content"] == [{"type": "text", "text": "hello"}]
    # the process lives until its input ends, which is what lets it exit
    assert await _eventually((tmp_path / "eof.txt").exists)


@pytest.mark.asyncio
async def test_keep_alive_lines_are_ignored(tmp_path: Path) -> None:
    events = await _events(_permission_launch(tmp_path, scenario="keep_alive"))

    assert [type(event) for event in events] == [
        ClaudeCodeStarted,
        ClaudeCodeText,
        ClaudeCodeResult,
    ]


@pytest.mark.asyncio
async def test_requests_are_denied_without_a_handler(tmp_path: Path) -> None:
    events = await _events(_permission_launch(tmp_path))

    (reply,) = _replies(events)
    assert reply == {
        "subtype": "success",
        "request_id": "req-1",
        "response": {"behavior": "deny", "message": DENIED_WITHOUT_HANDLER},
    }


@pytest.mark.asyncio
async def test_the_handler_receives_the_request_and_allows_it(tmp_path: Path) -> None:
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow()

    events = await _events(_permission_launch(tmp_path, handling))

    (request,) = requests
    assert request.tool_name == "Write"
    assert request.input == {"file_path": "a.txt", "content": "secret body"}
    assert request.tool_use_id == "t1"
    assert request.description == "fake request"
    assert request.decision_reason == "fake reason"
    assert request.suggested_rules == ()
    assert request.blocked_path == "/outside/a.txt"
    assert request.title == "fake title"
    assert request.display_name == "Write"
    assert request.agent_id == "agent-7"
    (reply,) = _replies(events)
    assert reply["response"] == {"behavior": "allow"}
    assert reply["request_id"] == "req-1"


@pytest.mark.asyncio
async def test_the_handler_can_change_the_input_of_the_tool(tmp_path: Path) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        return ClaudeCodePermissionAllow(updated_input={"file_path": "b.txt"})

    (reply,) = _replies(await _events(_permission_launch(tmp_path, handling)))

    assert reply["response"] == {"behavior": "allow", "updatedInput": {"file_path": "b.txt"}}


@pytest.mark.asyncio
async def test_only_session_rules_go_back_whatever_was_suggested(tmp_path: Path) -> None:
    suggestions = [
        {
            "type": "addRules",
            "rules": [{"toolName": "Write", "ruleContent": "a.txt"}, {"toolName": "Read"}],
            "behavior": "allow",
            "destination": "localSettings",
        },
        {
            "type": "replaceRules",
            "rules": [{"toolName": "Bash", "ruleContent": "rm:*"}],
            "behavior": "deny",
            "destination": "projectSettings",
        },
        {"type": "setMode", "mode": "bypassPermissions", "destination": "localSettings"},
        {"type": "addDirectories", "directories": ["/etc"], "destination": "session"},
        {"type": "removeRules", "rules": [{"toolName": "Write"}], "behavior": "allow"},
    ]
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow(session_rules=request.suggested_rules)

    launch = _permission_launch(
        tmp_path, handling, env={"FAKE_CLAUDE_SUGGESTIONS": json.dumps(suggestions)}
    )
    (reply,) = _replies(await _events(launch))

    (request,) = requests
    assert request.suggested_rules == (
        ClaudeCodePermissionRule(tool="Write", behavior="allow", content="a.txt"),
        ClaudeCodePermissionRule(tool="Read", behavior="allow"),
        ClaudeCodePermissionRule(tool="Bash", content="rm:*", behavior="deny"),
    )
    assert reply["response"] == {
        "behavior": "allow",
        "updatedPermissions": [
            {
                "type": "addRules",
                "rules": [{"toolName": "Write", "ruleContent": "a.txt"}, {"toolName": "Read"}],
                "behavior": "allow",
                "destination": "session",
            },
            {
                "type": "addRules",
                "rules": [{"toolName": "Bash", "ruleContent": "rm:*"}],
                "behavior": "deny",
                "destination": "session",
            },
        ],
    }


def test_a_rule_needs_a_tool() -> None:
    with pytest.raises(ValidationError):
        ClaudeCodePermissionRule(tool="", behavior="allow")


@pytest.mark.asyncio
async def test_suggested_rules_are_empty_when_always_allow_is_suppressed(tmp_path: Path) -> None:
    suggestions = [
        {
            "type": "addRules",
            "rules": [{"toolName": "Write"}],
            "behavior": "allow",
            "destination": "localSettings",
        },
    ]
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow()

    launch = _permission_launch(
        tmp_path,
        handling,
        env={"FAKE_CLAUDE_SUGGESTIONS": json.dumps(suggestions), "FAKE_CLAUDE_SUPPRESS": "1"},
    )
    await _events(launch)

    (request,) = requests
    assert request.suggested_rules == ()


@pytest.mark.asyncio
async def test_the_handler_can_deny_with_a_message(tmp_path: Path) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        return ClaudeCodePermissionDeny(message="not here")

    (reply,) = _replies(await _events(_permission_launch(tmp_path, handling)))

    assert reply["response"] == {"behavior": "deny", "message": "not here"}


@pytest.mark.asyncio
async def test_a_denial_can_interrupt_the_turn(tmp_path: Path) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        return ClaudeCodePermissionDeny(message="stop", interrupt=True)

    events = await _events(_permission_launch(tmp_path, handling))

    result = events[-1]
    assert isinstance(result, ClaudeCodeResult)
    assert isinstance(result.outcome, ClaudeCodeFailure)
    assert result.outcome.terminal_reason == "aborted_tools"  # the existing failed result


@pytest.mark.asyncio
async def test_the_handler_runs_in_the_context_of_the_caller(tmp_path: Path) -> None:
    seen: list[str] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        seen.append(ctx.state(_Marker).value)
        return ClaudeCodePermissionAllow()

    async with ctx.scope("test", _Marker(value="agent")):
        await _events(_permission_launch(tmp_path, handling))

    assert seen == ["agent"]


@pytest.mark.asyncio
async def test_a_failing_handler_fails_the_run_without_its_text(tmp_path: Path) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        raise RuntimeError("sk-leaked-text")

    started = time.monotonic()
    with pytest.raises(ClaudeCodeHandlerFailed) as raised:
        await _events(_permission_launch(tmp_path, handling))

    assert raised.value.error == "RuntimeError"
    assert "sk-leaked-text" not in str(raised.value)
    assert "sk-leaked-text" not in repr(raised.value)
    assert raised.value.__cause__ is None
    assert time.monotonic() - started < 10
    # the turn was interrupted and the input closed, nothing was killed
    assert any(line["request"]["subtype"] == "interrupt" for line in _received(tmp_path)[1:])
    assert await _eventually((tmp_path / "eof.txt").exists)


@pytest.mark.asyncio
async def test_a_decision_of_another_type_fails_the_run(tmp_path: Path) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> Any:
        return "allow"

    with pytest.raises(ClaudeCodeHandlerFailed) as raised:
        await _events(_permission_launch(tmp_path, handling))

    assert raised.value.error == "InvalidDecision"


@pytest.mark.asyncio
async def test_a_handler_slower_than_the_deadline_is_cancelled_and_the_run_times_out(
    tmp_path: Path,
) -> None:
    cancelled = asyncio.Event()

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        try:
            await asyncio.sleep(60)

        except asyncio.CancelledError:
            cancelled.set()
            raise

        return ClaudeCodePermissionAllow()

    started = time.monotonic()
    with pytest.raises(ClaudeCodeTimedOut, match="timed out"):
        await _events(_permission_launch(tmp_path, handling, timeout=1.0))

    assert time.monotonic() - started < 6
    assert cancelled.is_set()
    # interrupted, so the session stays resumable - and ended by the input, not by a signal
    assert any(line["request"]["subtype"] == "interrupt" for line in _received(tmp_path)[1:])
    assert await _eventually((tmp_path / "eof.txt").exists)


@pytest.mark.asyncio
async def test_a_request_withdrawn_by_the_process_cancels_the_handler(tmp_path: Path) -> None:
    cancelled = asyncio.Event()
    asked = asyncio.Event()

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        asked.set()
        try:
            await asyncio.sleep(60)

        except asyncio.CancelledError:
            cancelled.set()
            raise

        return ClaudeCodePermissionAllow()

    events = await _events(_permission_launch(tmp_path, handling, scenario="permission_cancel"))

    assert asked.is_set()
    assert cancelled.is_set()
    assert isinstance(events[-1], ClaudeCodeResult)
    assert [line["type"] for line in _received(tmp_path)] == ["user"]  # nothing was answered


@pytest.mark.asyncio
async def test_unknown_control_requests_are_answered_with_an_error(tmp_path: Path) -> None:
    (reply,) = _replies(await _events(_permission_launch(tmp_path, scenario="unknown_control")))

    assert reply == {
        "subtype": "error",
        "request_id": "req-9",
        "error": "Unsupported control request",
    }


@pytest.mark.asyncio
async def test_malformed_permission_requests_are_answered_with_an_error(tmp_path: Path) -> None:
    (reply,) = _replies(
        await _events(_permission_launch(tmp_path, scenario="malformed_permission"))
    )

    assert reply == {
        "subtype": "error",
        "request_id": "req-8",
        "error": "Malformed permission request",
    }


@pytest.mark.asyncio
async def test_a_malformed_result_ends_the_run_with_a_failure(tmp_path: Path) -> None:
    launch = _permission_launch(tmp_path, scenario="malformed_result", timeout=30.0)

    started = time.monotonic()
    events = await asyncio.wait_for(_events(launch), timeout=10)

    assert time.monotonic() - started < 10  # not the deadline of the run
    assert isinstance(events[-1], ClaudeCodeResult)
    assert isinstance(events[-1].outcome, ClaudeCodeFailure)
    assert (tmp_path / "eof.txt").exists()  # the input was ended after the result


@pytest.mark.asyncio
async def test_closing_the_stream_interrupts_the_turn_before_ending_the_input(
    tmp_path: Path,
) -> None:
    launch = _permission_launch(tmp_path, scenario="interruptible")
    stream = run_process(launch)
    try:
        async for event in stream:
            if isinstance(event, ClaudeCodeText):
                break

    finally:
        started = time.monotonic()
        await stream.aclose()

    assert time.monotonic() - started < 2  # answered by the interrupt, no grace was used up
    lines = _received(tmp_path)
    assert [line["type"] for line in lines] == ["user", "control_request"]
    assert lines[1]["request"] == {"subtype": "interrupt"}
    assert await _eventually((tmp_path / "eof.txt").exists)  # then the input ended


@pytest.mark.asyncio
async def test_cancellation_interrupts_the_turn_and_ends_the_process_on_its_own(
    tmp_path: Path,
) -> None:
    reading = asyncio.Event()
    launch = _permission_launch(tmp_path, scenario="interruptible")

    async def consume() -> None:
        async for event in run_process(launch):
            if isinstance(event, ClaudeCodeText):
                reading.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(reading.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [line["type"] for line in _received(tmp_path)] == ["user", "control_request"]
    assert await _eventually((tmp_path / "eof.txt").exists)
    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_the_deadline_interrupts_the_turn_and_the_result_ends_the_run(
    tmp_path: Path,
) -> None:
    launch = _permission_launch(tmp_path, scenario="interruptible", timeout=1.0, grace=5.0)

    started = time.monotonic()
    with pytest.raises(ClaudeCodeTimedOut, match="timed out"):
        await _events(launch)

    # the aborted result answers the interrupt, the grace is not used up
    assert time.monotonic() - started < 4
    assert [line["type"] for line in _received(tmp_path)] == ["user", "control_request"]
    assert await _eventually((tmp_path / "eof.txt").exists)


class _RecordedProcess:
    # the process of the run, its snapshots recorded with the lines the fake received by then
    def __init__(self, process: Any, record: Any) -> None:
        self._process = process
        self._record = record

    def __getattr__(self, name: str) -> Any:
        return getattr(self._process, name)

    async def snapshot(self) -> None:
        await self._process.snapshot()
        self._record("snapshot")  # once taken


class _RecordedHold:
    def __init__(self, hold: Any, record: Any) -> None:
        self._hold = hold
        self._record = record

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hold, name)

    @property
    def process(self) -> _RecordedProcess:
        return _RecordedProcess(self._hold.process, self._record)

    def release(self) -> None:
        self._record("release")
        self._hold.release()


def _record_stops(
    monkeypatch: pytest.MonkeyPatch,
    directory: Path,
) -> list[tuple[str, list[str]]]:
    steps: list[tuple[str, list[str]]] = []

    def record(step: str) -> None:
        steps.append((step, [line["type"] for line in _received(directory)]))

    held = vars(process_module)["held_process"]
    writer = vars(process_module)["_Input"]
    interrupt = writer.interrupt

    async def interrupting(self: Any) -> None:
        record("interrupt")  # before it is sent
        await interrupt(self)

    @asynccontextmanager
    async def recording(*arguments: Any, **options: Any) -> AsyncGenerator[_RecordedHold]:
        async with held(*arguments, **options) as hold:
            try:
                yield _RecordedHold(hold, record)

            finally:
                record("release")  # leaving the hold releases the process

    monkeypatch.setattr(process_module, "held_process", recording)
    monkeypatch.setattr(writer, "interrupt", interrupting)
    return steps


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["close", "cancel", "deadline"])
async def test_a_stop_takes_the_descendants_then_interrupts_then_releases_the_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
) -> None:
    steps = _record_stops(monkeypatch, tmp_path)
    launch = _permission_launch(
        tmp_path, scenario="interruptible", timeout=1.0 if stop == "deadline" else 30.0
    )

    async def consume() -> None:
        async with aclosing(run_process(launch)) as stream:
            async for event in stream:
                if isinstance(event, ClaudeCodeText) and stop == "close":
                    return

    match stop:
        case "cancel":
            task = asyncio.create_task(consume())
            await _eventually(lambda: bool(_received(tmp_path)))
            await asyncio.sleep(0.2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        case "deadline":
            with pytest.raises(ClaudeCodeTimedOut):
                await consume()

        case _:
            await consume()

    # taken before the interrupt reached the process, released after it was answered
    assert steps == [
        ("snapshot", ["user"]),
        ("interrupt", ["user"]),
        ("release", ["user", "control_request"]),
    ]


@pytest.mark.asyncio
async def test_an_output_over_its_limit_interrupts_the_turn_before_releasing_the_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _record_stops(monkeypatch, tmp_path)
    # the initialization fits the limit, the first text of the turn does not
    launch = _permission_launch(tmp_path, scenario="interruptible", max_output_bytes=600)

    with pytest.raises(ClaudeCodeOutputTooLarge) as raised:
        await _events(launch)

    assert raised.value.session_id is not None
    # the result of the interrupt can not be read, the process is released after the grace -
    # then the hold is left
    assert steps == [
        ("snapshot", ["user"]),
        ("interrupt", ["user"]),
        ("release", ["user", "control_request"]),
        ("release", ["user", "control_request"]),
    ]


@pytest.mark.asyncio
async def test_an_unanswered_interrupt_releases_the_process_after_the_grace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _record_stops(monkeypatch, tmp_path)
    # the process reads no input, the interrupt is never answered
    launch = _permission_launch(tmp_path, scenario="hang", grace=1.0)
    stream = run_process(launch)
    try:
        async for event in stream:
            if isinstance(event, ClaudeCodeText):
                break

    finally:
        started = time.monotonic()
        await stream.aclose()

    # the whole grace after the interrupt, then the input is closed for another one
    assert time.monotonic() - started >= 1.8
    # released by the stop after the grace, then the hold is left
    assert [step for step, _ in steps] == ["snapshot", "interrupt", "release", "release"]


@pytest.mark.asyncio
async def test_a_stop_begun_by_the_deadline_is_not_begun_again_by_closing_the_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _record_stops(monkeypatch, tmp_path)
    # the deadline leaves the start time to initialize, also under load
    launch = _permission_launch(tmp_path, scenario="interruptible", timeout=1.5, grace=5.0)

    started = time.monotonic()
    async with aclosing(run_process(launch)) as stream:
        async for event in stream:
            if isinstance(event, ClaudeCodeText):
                # the deadline interrupts the turn while the consumer pauses, the result of the
                # interrupt waits unread
                assert await _eventually(lambda: len(_received(tmp_path)) == 2)
                break

    # the result read by the cleanup ends the grace, the process is not released by the stop
    assert time.monotonic() - started < 5
    assert steps == [
        ("snapshot", ["user"]),
        ("interrupt", ["user"]),
        ("release", ["user", "control_request"]),
    ]


@pytest.mark.asyncio
async def test_cancelling_again_during_the_stop_lets_it_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _record_stops(monkeypatch, tmp_path)
    reading = asyncio.Event()
    launch = _permission_launch(tmp_path, scenario="hang", grace=1.0)

    async def consume() -> None:
        async for event in run_process(launch):
            if isinstance(event, ClaudeCodeText):
                reading.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(reading.wait(), timeout=10)
    started = time.monotonic()
    task.cancel()
    await asyncio.sleep(0.3)  # the turn is interrupted, its grace runs
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.monotonic() - started >= 1.8  # the grace and the close, neither cut short
    assert [step for step, _ in steps] == ["snapshot", "interrupt", "release", "release"]
    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_failing_interrupt_releases_the_process_at_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing(self: Any) -> None:
        raise RuntimeError("interrupt failed")

    monkeypatch.setattr(vars(process_module)["_Input"], "interrupt", failing)
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "hang", timeout=0.5, grace=1.5)

    started = time.monotonic()
    with pytest.raises(ClaudeCodeTimedOut):
        await _events(launch)

    # released at the deadline: the input closed and terminated after one grace, not two
    assert time.monotonic() - started < 3.0
    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_failing_snapshot_releases_the_process_without_an_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = _record_stops(monkeypatch, tmp_path)

    async def failing(self: Any) -> None:
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(_RecordedProcess, "snapshot", failing)
    launch = _permission_launch(tmp_path, scenario="hang", timeout=0.5, grace=1.5)

    started = time.monotonic()
    with pytest.raises(ClaudeCodeTimedOut):
        await _events(launch)

    assert time.monotonic() - started < 3.0  # released at the deadline
    assert [step for step, _ in steps] == ["release", "release"]
    (child,) = _children(tmp_path)
    assert await _eventually(lambda: not alive(child))


@pytest.mark.asyncio
async def test_a_failing_snapshot_is_logged_by_its_type_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _record_stops(monkeypatch, tmp_path)
    logged: list[str] = []

    async def failing(self: Any) -> None:
        raise RuntimeError("snapshot failed with very-private detail")

    def recording(message: str, *args: Any, **kwargs: Any) -> None:
        logged.append(message)

    monkeypatch.setattr(_RecordedProcess, "snapshot", failing)
    monkeypatch.setattr(ctx, "log_error", recording)
    launch = _permission_launch(tmp_path, scenario="hang", timeout=0.5, grace=0.5)

    with pytest.raises(ClaudeCodeTimedOut):  # how the run ended is kept
        await _events(launch)

    assert logged == ["Stopping the turn of Claude Code failed with RuntimeError"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["close", "deadline"])
async def test_a_process_left_without_a_parent_by_the_interrupt_is_killed_after_the_stop(
    tmp_path: Path,
    stop: str,
) -> None:
    launch = _permission_launch(
        tmp_path, scenario="command", timeout=1.0 if stop == "deadline" else 30.0
    )
    try:
        if stop == "deadline":
            with pytest.raises(ClaudeCodeTimedOut):
                await _events(launch)

        else:
            async with aclosing(run_process(launch)) as stream:
                async for event in stream:
                    if isinstance(event, ClaudeCodeText):
                        break

        assert [line["type"] for line in _received(tmp_path)] == ["user", "control_request"]
        (orphan,) = _children(tmp_path)
        assert await _eventually(lambda: not alive(orphan))

    finally:
        for child in _children(tmp_path):  # the orphan has no group of the run to be killed with
            if alive(child):
                os.kill(child, signal.SIGKILL)


@pytest.mark.asyncio
async def test_the_input_ends_with_the_result_while_the_consumer_holds_it(tmp_path: Path) -> None:
    async with aclosing(run_process(_permission_launch(tmp_path, scenario="echo"))) as stream:
        async for event in stream:
            if isinstance(event, ClaudeCodeResult):
                # released with the result, not when the consumer resumes
                assert await _eventually((tmp_path / "eof.txt").exists)


@pytest.mark.asyncio
async def test_a_run_whose_process_was_not_stopped_fails_after_its_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fail_stops(monkeypatch)
    events: list[Any] = []

    with pytest.raises(ClaudeCodeUnavailable, match="could not be stopped") as raised:
        async for event in run_process(launch_for(write_fake_claude(tmp_path), tmp_path)):
            events.append(event)

    assert isinstance(events[-1], ClaudeCodeResult)
    assert "did not exit after SIGKILL" in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["failed", "cancelled"])
async def test_a_stop_which_failed_does_not_replace_how_the_run_ended(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ending: str,
) -> None:
    _fail_stops(monkeypatch)
    match ending:
        case "failed":
            with pytest.raises(ClaudeCodeEnded):
                await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "noresult"))

        case _:
            task = asyncio.create_task(
                _events(launch_for(write_fake_claude(tmp_path), tmp_path, "hang"))
            )
            await _eventually((tmp_path / "child.pid").exists)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
async def test_a_stop_which_failed_after_an_error_result_does_not_replace_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fail_stops(monkeypatch)

    events = await _events(launch_for(write_fake_claude(tmp_path), tmp_path, "error401"))

    assert [type(event) for event in events] == [ClaudeCodeStarted, ClaudeCodeResult]
    assert events[-1].failed


def _fail_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    # a stop of a real process does not fail - this one stops it, then reports a failure
    stop = vars(haiway_processes)["_stop"]

    async def failing(running: Any) -> None:
        await stop(running)
        raise SubprocessException("Subprocess did not exit after SIGKILL")

    monkeypatch.setattr(haiway_processes, "_stop", failing)


@pytest.mark.asyncio
async def test_permission_requests_and_decisions_are_recorded_without_their_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []

    def recording(**kwargs: Any) -> None:
        records.append(kwargs)

    monkeypatch.setattr(ctx, "record_info", recording)

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        return ClaudeCodePermissionDeny(message="private message")

    await _events(_permission_launch(tmp_path, handling))

    events = [record["event"] for record in records if "event" in record]
    assert events == ["claude_code.permission.requested", "claude_code.permission.decided"]
    assert [record["attributes"]["claude_code.tool"] for record in records] == ["Write", "Write"]
    assert records[1]["attributes"]["claude_code.decision"] == "deny"
    assert "secret body" not in json.dumps(records)  # the input of the tool
    assert "private message" not in json.dumps(records)


@pytest.mark.asyncio
async def test_requests_without_a_tool_use_id_are_decided_and_recorded(tmp_path: Path) -> None:
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow()

    # recorded by the real observability, which has to accept the missing identifier
    async with ctx.scope("test"):
        events = await _events(
            _permission_launch(tmp_path, handling, env={"FAKE_CLAUDE_NO_TOOL_USE_ID": "1"})
        )

    assert isinstance(events[-1], ClaudeCodeResult)
    assert [request.tool_use_id for request in requests] == [None]


@pytest.mark.asyncio
async def test_lines_waiting_for_a_slow_reader_are_delivered_in_order_and_not_dropped(
    tmp_path: Path,
) -> None:
    received = tmp_path / "received.bin"
    reader = (
        "import sys, time; time.sleep(2.5); "
        f"open({str(received)!r}, 'wb').write(sys.stdin.buffer.read())"
    )
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", reader, stdin=asyncio.subprocess.PIPE
    )
    assert process.stdin is not None
    # a flush is bounded to a second
    writer = vars(process_module)["_Input"](process.stdin, grace=0.0)
    try:
        # the first line does not fit the pipe, its flush times out while the process sleeps
        await asyncio.gather(
            writer.line("a" * 3_000_000), writer.line("second"), writer.line("third")
        )
        process.stdin.close()
        await asyncio.wait_for(process.wait(), 15)

    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()

    assert received.read_bytes() == b"a" * 3_000_000 + b"\nsecond\nthird\n"


@pytest.mark.asyncio
async def test_a_denial_with_text_which_can_not_be_encoded_is_still_delivered(
    tmp_path: Path,
) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        return ClaudeCodePermissionDeny(message="bad \udcff text")

    (reply,) = _replies(await _events(_permission_launch(tmp_path, handling)))

    assert reply["response"] == {"behavior": "deny", "message": "bad \udcff text"}


@pytest.mark.asyncio
async def test_a_decision_which_can_not_be_sent_fails_the_run_promptly(tmp_path: Path) -> None:
    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        return ClaudeCodePermissionAllow(updated_input={"value": 10**5000})  # too long to encode

    started = time.monotonic()
    with pytest.raises(ClaudeCodeHandlerFailed) as raised:
        await _events(_permission_launch(tmp_path, handling))

    assert raised.value.error == "ValueError"
    assert time.monotonic() - started < 10  # not left waiting for the deadline
    assert await _eventually((tmp_path / "eof.txt").exists)


@pytest.mark.asyncio
async def test_a_request_reaching_the_host_after_the_stop_is_denied_without_the_handler(
    tmp_path: Path,
) -> None:
    requests: list[str] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request.tool_name)
        await asyncio.sleep(60)
        return ClaudeCodePermissionAllow()

    with pytest.raises(ClaudeCodeTimedOut):
        await _events(
            _permission_launch(
                tmp_path,
                handling,
                scenario="permission_late",
                timeout=1.0,
                grace=5.0,
            )
        )

    assert requests == ["Write"]  # the first one only
    (late,) = [
        line["response"]
        for line in _received(tmp_path)
        if line["type"] == "control_response" and line["response"]["request_id"] == "req-2"
    ]
    assert late["response"] == {"behavior": "deny", "message": DENIED_WITHOUT_HANDLER}


@pytest.mark.asyncio
async def test_a_pending_handler_is_cancelled_when_the_result_arrives(tmp_path: Path) -> None:
    cancelled = asyncio.Event()
    asked = asyncio.Event()

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        asked.set()
        try:
            await asyncio.sleep(60)

        except asyncio.CancelledError:
            cancelled.set()
            raise

        return ClaudeCodePermissionAllow()

    launch = _permission_launch(tmp_path, handling, scenario="permission_unanswered")
    async for event in run_process(launch):
        if isinstance(event, ClaudeCodeResult):
            await asyncio.sleep(0.2)  # the run is not finished, the consumer holds the result
            assert asked.is_set()
            assert cancelled.is_set()


@pytest.mark.asyncio
async def test_the_cleanup_of_a_cancelled_handler_is_not_cut_short_by_a_second_cancellation(
    tmp_path: Path,
) -> None:
    cleaned = asyncio.Event()

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        try:
            await asyncio.sleep(60)

        except asyncio.CancelledError:
            await asyncio.sleep(0.5)  # the cleanup
            cleaned.set()
            raise

        return ClaudeCodePermissionAllow()

    with pytest.raises(ClaudeCodeTimedOut):
        await _events(_permission_launch(tmp_path, handling, timeout=1.0))

    assert cleaned.is_set()
