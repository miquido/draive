"""Runs the real ``claude`` executable through draive against a local stub of the Messages API.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the ``PATH``. Nothing leaves the
machine and no login is used - the stub scripts the ``Bash`` calls of the model and the tests
assert on the results the executable sends back with its next request.
"""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, Final

import pytest
import pytest_asyncio
from haiway import ctx

from draive import tool
from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeLocalLogin,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDecision,
    ClaudeCodePermissionRequest,
    ClaudeCodeSandbox,
    ClaudeCodeSessions,
    ClaudeCodeTelemetry,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from tests._claude_live_stub import Run, Stub, call, outputs

pytestmark = pytest.mark.skipif(
    os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
    reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
)

_DENIED: Final[tuple[str, ...]] = (
    ("Operation not permitted",)
    if sys.platform == "darwin"
    else (
        "Operation not permitted",
        "Permission denied",
        "No such file or directory",
        "Read-only file system",
    )
)


@pytest.fixture(autouse=True)
def _direct_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    # the stub is on the loopback, whatever proxy the machine has is not to see it
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


@pytest_asyncio.fixture
async def stub() -> AsyncGenerator[Stub]:
    async with Stub() as running:
        yield running


def _outcome(run: Run, step: int) -> str:
    return run.results[step]


@pytest.fixture
def canary() -> Any:
    """A file with random content within the real home of the user."""
    path = Path.home() / f".draive-live-canary-{uuid.uuid4().hex}"
    token = f"canary-{uuid.uuid4().hex}"
    path.write_text(token)
    try:
        yield path, token

    finally:
        path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_commands_can_not_read_the_home_of_the_user_but_work_in_the_workspace(
    stub: Stub,
    tmp_path: Path,
    canary: Any,
) -> None:
    path, token = canary
    work = tmp_path / "work"
    work.mkdir()
    (work / "visible.txt").write_text("visible")
    run = stub.add(
        Run(
            "RUN-HOME",
            (
                lambda _: f"cat {shlex.quote(str(path))} 2>&1; echo status=$?",
                lambda _: "ls 2>&1",  # relative, within the working directory
                lambda _: "ls -a ~ 2>&1 | head -3; echo status=$?",
            ),
        )
    )

    await call(stub, "RUN-HOME", directory=str(work))

    denied, listing, home = run.results[:3]
    assert token not in denied
    assert any(message in denied for message in _DENIED), denied
    assert "status=0" not in denied
    assert "visible.txt" in listing  # the positive control, the stub does not fail everything
    assert token not in home


@pytest.mark.asyncio
async def test_a_working_directory_within_the_home_stays_usable(
    stub: Stub,
) -> None:
    work = Path.home() / f".draive-live-work-{uuid.uuid4().hex}"
    work.mkdir()
    (work / "inside.txt").write_text("inside the home")
    try:
        run = stub.add(Run("RUN-WORK", (lambda _: "ls; cat inside.txt",)))

        await call(stub, "RUN-WORK", directory=str(work))

    finally:
        shutil.rmtree(work)

    assert "inside.txt" in run.results[0]
    assert "inside the home" in run.results[0]


@pytest.mark.asyncio
async def test_concurrent_runs_do_not_see_each_other(
    stub: Stub,
) -> None:
    first = stub.add(
        Run(
            "RUN-ONE",
            (
                lambda _: "pwd",
                lambda run: (
                    f"ls {run.other.root if run.other else ''} 2>&1; echo status=$?;"
                    f" ls {os.path.dirname(run.root)} 2>&1; echo status=$?;"
                    f" cat {run.launch}/shell-environment.sh 2>&1; echo status=$?;"
                    " ls 2>&1; echo status=$?"
                ),
            ),
            barriers=frozenset({0, 1, 2}),
        )
    )
    second = stub.add(
        Run("RUN-TWO", first.steps, barriers=first.barriers),
    )
    first.other, second.other = second, first

    await asyncio.gather(call(stub, "RUN-ONE"), call(stub, "RUN-TWO"))

    for run in (first, second):
        assert run.other is not None
        other = os.path.basename(run.other.root)
        outcome = _outcome(run, 1)
        listing_other, listing_parent, settings, listing_workspace = outputs(outcome)
        # the root of the other run and the files handed to the process are refused
        for refused, command in ((listing_other, "ls"), (settings, "cat")):
            assert refused[0].startswith(f"{command}: "), outcome
            assert any(message in refused[0] for message in _DENIED), outcome
            assert refused[1] != "0", outcome

        # the directory of them all is refused or shows nothing of the other run - where the
        # sandbox hides it behind its own, only the directories of the run are listed
        assert other not in listing_parent[0], outcome
        assert listing_parent[1] != "0" or os.path.basename(run.root) in listing_parent[0], outcome
        # the empty files the sandbox places in the working directory are not the point
        assert other not in listing_workspace[0], outcome
        assert "SANDBOX_RUNTIME" not in outcome

    # both were in flight, and had their own directories, at the same time
    roots = [name for name in stub.at_release[1] if name.startswith("run-")]
    assert len(roots) >= 2
    assert os.path.basename(first.root) in roots
    assert os.path.basename(second.root) in roots


@pytest.mark.asyncio
async def test_commands_get_a_home_of_their_own_and_can_not_write_the_one_of_the_process(
    stub: Stub,
) -> None:
    run = stub.add(
        Run(
            "RUN-SHELL-HOME",
            (
                lambda _: "pwd",
                lambda _: 'echo "$HOME"; echo ~; env | grep -c "^HOME=$HOME$"',
                lambda _: (
                    "touch ~/x 2>&1; echo status=$?; "
                    "touch ~/.bash_login 2>&1; echo status=$?; "
                    "touch ~/.npmrc 2>&1; echo status=$?; "
                    "mkdir -p ~/.cache/x 2>&1; echo status=$?; "
                    "ls -a ~ 2>&1; echo status=$?"
                ),
                lambda run: (
                    f"touch {shlex.quote(run.root)}/home/x 2>&1; echo status=$?; "
                    f"touch {shlex.quote(run.root)}/home/.bash_login 2>&1; echo status=$?; "
                    f"mkdir {shlex.quote(run.root)}/home/d 2>&1; echo status=$?"
                ),
                lambda run: (
                    f"cat {shlex.quote(run.launch)}/shell-environment.sh 2>&1; "
                    "echo status=$?; "
                    f"echo x >> {shlex.quote(run.launch)}/shell-environment.sh 2>&1; "
                    "echo status=$?; "
                    f"rm {shlex.quote(run.launch)}/shell-environment.sh 2>&1; echo status=$?"
                ),
            ),
        )
    )

    await call(stub, "RUN-SHELL-HOME")

    shell_home = f"{run.root}/shell-home"
    real = os.path.realpath(shell_home)
    home, tilde, count = run.results[1].split()
    assert os.path.realpath(home) == real, run.results
    assert os.path.realpath(tilde) == real, run.results
    assert count == "1"
    own = outputs(run.results[2])
    assert len(own) == 5, run.results
    for output, status in own:
        assert status == "0", output

    assert ".bash_login" in own[-1][0] and ".npmrc" in own[-1][0]
    for step in (3, 4):
        results = outputs(run.results[step])
        assert len(results) == 3, run.results
        for output, status in results:
            assert status != "0", output
            assert any(message.lower() in output.lower() for message in _DENIED), output

    assert "export HOME" not in run.results[4]


@pytest.mark.asyncio
async def test_excluded_commands_keep_the_home_of_the_process(stub: Stub) -> None:
    run = stub.add(
        Run(
            "RUN-EXCLUDED-HOME",
            (
                lambda _: "pwd",
                lambda _: "printenv HOME",  # excluded, runs outside of the sandbox
                lambda _: 'echo "$HOME"',  # sandboxed
            ),
        )
    )

    await call(
        stub,
        "RUN-EXCLUDED-HOME",
        sandbox=ClaudeCodeSandbox(excluded_commands=("printenv:*",)),
    )

    assert os.path.realpath(run.results[1].strip()) == os.path.realpath(f"{run.root}/home"), (
        run.results
    )
    assert os.path.realpath(run.results[2].strip()) == os.path.realpath(f"{run.root}/shell-home"), (
        run.results
    )


@pytest.mark.asyncio
async def test_the_home_of_commands_persists_with_a_session_and_still_applies_when_resumed(
    stub: Stub,
    tmp_path: Path,
) -> None:
    steps: list[Callable[[Run], str]] = [
        lambda _: "pwd",
        lambda _: "echo kept > ~/marker; echo status=$?; echo $HOME",
    ]
    run = stub.add(Run("RUN-SHELL-SESSION", steps))
    state = tmp_path / "state"
    thread = uuid.uuid4()

    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=("Bash",), timeout=120, stop_grace=5),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent("live", sessions=ClaudeCodeSessions(state_directory=str(state)))
        _ = [chunk async for chunk in agent.call(input="RUN-SHELL-SESSION go", thread=thread)]
        assert len(run.results) == 2, run.results
        # the resumed run continues the conversation with the commands of its own
        steps.append(lambda _: "cat ~/marker; echo $HOME; touch ~/other; echo status=$?")
        _ = [chunk async for chunk in agent.call(input="again", thread=thread)]

    shell_home = os.path.realpath(f"{run.root}/shell-home")
    first, second = run.results[1], run.results[2]
    assert "status=0" in first, run.results
    assert os.path.realpath(first.strip().splitlines()[-1]) == shell_home, run.results
    assert "kept" in second, run.results
    assert os.path.realpath(second.splitlines()[1]) == shell_home, run.results
    assert "status=0" in second, run.results


@pytest.mark.asyncio
async def test_commands_get_no_credentials_of_the_process(
    stub: Stub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DRAIVE_LIVE_PARENT_SECRET", "parent-secret-value")
    monkeypatch.setenv("DRAIVE_LIVE_SERVICE_TOKEN", "inherited-token-value")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "authorization=parent-otel-secret")
    run = stub.add(Run("RUN-ENV", (lambda _: "env",)))

    await call(
        stub,
        "RUN-ENV",
        inherit_env=("DRAIVE_LIVE_SERVICE_TOKEN",),
        env={
            "DRAIVE_LIVE_CONFIGURED": "configured-value",
            "DRAIVE_LIVE_ENV_SECRET": "env-secret-value",  # a secret-looking name, for the commands
        },
        telemetry=ClaudeCodeTelemetry(
            endpoint="http://127.0.0.1:9",
            headers="authorization=configured-otel-secret",
        ),
    )

    environment = run.results[0]
    assert "PATH=" in environment  # the output is the environment of the command
    for secret in (
        "parent-secret-value",
        "parent-otel-secret",
        "configured-otel-secret",
        "dummy",  # the key of the run
    ):
        assert secret not in environment
    assert "OTEL_EXPORTER_OTLP_HEADERS" not in environment
    # on both platforms the inherited variables are for the process, not for the commands
    assert "inherited-token-value" not in environment
    assert "DRAIVE_LIVE_SERVICE_TOKEN" not in environment
    # a guard only: Claude Code reads `CLAUDE_CODE_MESSAGING_TOKEN` when a host gives it one, draive
    # never does and `CLAUDE*` names can not be inherited, so nothing sets it in this process
    assert "CLAUDE_CODE_MESSAGING_TOKEN" not in environment
    assert "CLAUDE_CONFIG_DIR" not in environment

    # the variables of `env` are meant for the commands
    assert "configured-value" in environment
    assert "env-secret-value" in environment
    # what finds the leftovers of a run, Linux only
    assert ("HAIWAY_SUBPROCESS=" in environment) == (sys.platform == "linux")


@pytest.mark.asyncio
async def test_the_directory_of_a_login_is_not_readable(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the login of the test directory - on macOS it would be looked up in the keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    login = tmp_path / "login"
    login.mkdir()
    (login / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "access-token-of-the-login",
                    "refreshToken": "refresh-token-of-the-login",
                    "scopes": ["user:inference"],
                    "expiresAt": 4_102_444_800_000,
                }
            }
        )
    )
    run = stub.add(
        Run("RUN-LOGIN", (lambda _: f"cat {login}/.credentials.json 2>&1; echo status=$?",))
    )

    await call(stub, "RUN-LOGIN", login=ClaudeCodeLocalLogin(config_directory=str(login)))

    assert "refresh-token-of-the-login" not in run.results[0]
    assert any(message in run.results[0] for message in _DENIED), run.results[0]


@pytest.mark.asyncio
async def test_the_directories_the_sandbox_shares_between_runs_are_not_writable(
    stub: Stub,
) -> None:
    # they can belong to a Claude Code of the user running now, only what the test writes is removed
    # on Linux the sandbox has private ones, a write may succeed there but never reaches the host
    shared = (
        Path("/tmp/claude"),
        Path(f"/tmp/claude-{os.getuid()}"),
        Path("/tmp"),
        Path("/var/tmp"),
    )
    existing = [directory.exists() for directory in shared]
    name = f"draive-live-{uuid.uuid4().hex}"
    run = stub.add(
        Run(
            "RUN-SHARED",
            tuple(
                (
                    lambda _, directory=directory: (
                        f"mkdir -p {directory} 2>&1; echo x > {directory}/{name} 2>&1; echo $?"
                    )
                )
                for directory in shared
            ),
        )
    )

    written: list[Path] = []
    try:
        await call(stub, "RUN-SHARED")
        written = [directory for directory in shared if (directory / name).exists()]

    finally:
        for directory, was_there in zip(shared, existing, strict=True):
            (directory / name).unlink(missing_ok=True)
            if not was_there:
                with suppress(OSError):
                    directory.rmdir()

    assert not written
    if not sys.platform.startswith("linux"):
        for result in run.results[:2]:
            assert result.strip().splitlines()[-1] != "0", run.results


@pytest.mark.asyncio
async def test_sessions_resume_with_file_instructions_and_file_tools_never_read_a_login(
    stub: Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the login of the test directory - on macOS it would be looked up in the keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    login = tmp_path / "login"
    login.mkdir()
    (login / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "access-token-of-the-login",
                    "refreshToken": "refresh-token-of-the-login",
                    "scopes": ["user:inference"],
                    "expiresAt": 4_102_444_800_000,
                }
            }
        )
    )
    run = stub.add(
        Run("RUN-SESSION", (lambda _: ("Read", {"file_path": str(login / ".credentials.json")}),))
    )
    state = tmp_path / "state"
    thread = uuid.uuid4()

    async with ctx.scope(
        "live",
        # a bare `Read` is allowed, only the protection of the login stands in the way
        ClaudeCodeConfig(
            model="sonnet",
            tools=("Read", "Bash"),
            allowed_tools=("Read", "Bash"),
            system_prompt="replace",
            timeout=120,
            stop_grace=5,
        ),
        disposables=(
            ClaudeCode(
                credential=ClaudeCodeLocalLogin(config_directory=str(login)),
                base_url=stub.url,
            ),
        ),
    ):
        agent = claude_code_agent(
            "live",
            instructions="LIVE-REPLACED-PROMPT",
            sessions=ClaudeCodeSessions(state_directory=str(state)),
        )
        _ = [chunk async for chunk in agent.call(input="RUN-SESSION first", thread=thread)]
        launches = list(state.glob("runs/*/launch"))
        main_requests = [request for request in stub.requests if request.get("tools")]
        first_messages = len(main_requests[-1]["messages"])
        _ = [chunk async for chunk in agent.call(input="RUN-SESSION second", thread=thread)]

    assert "refresh-token-of-the-login" not in run.results[0]
    assert "access-token-of-the-login" not in run.results[0]
    assert run.results[0], "the refused read is reported to the model"
    assert any("LIVE-REPLACED-PROMPT" in system for system in run.systems), run.systems
    assert not launches  # nothing handed to a process stays within the state directory
    assert not list(state.glob("runs/*/launch"))
    # the second call continued the session of the first with its whole history
    last = [request for request in stub.requests if request.get("tools")][-1]
    assert len(last["messages"]) > first_messages
    assert "first" in json.dumps(last["messages"])


@tool(description="Returns a marker.")
async def live_marker() -> str:
    return "marker-of-the-draive-tool"


@pytest.mark.asyncio
async def test_draive_tools_and_instructions_reach_the_run_through_files(
    stub: Stub,
) -> None:
    run = stub.add(Run("RUN-TOOLS", (lambda _: ("mcp__draive__live_marker", {}),)))

    chunks = await call(
        stub,
        "RUN-TOOLS",
        tools=(live_marker,),
        instructions="LIVE-INSTRUCTIONS-MARKER",
    )

    assert any("LIVE-INSTRUCTIONS-MARKER" in system for system in run.systems), run.systems
    tools = [
        tool_definition["name"]
        for request in stub.requests
        for tool_definition in request.get("tools", [])
    ]
    assert "mcp__draive__live_marker" in tools  # the server of the tools connected
    assert run.results == ["marker-of-the-draive-tool"], run.results
    assert chunks


def _processes(token: str) -> list[int]:
    # everything carrying the token on its command line: the commands and the shells around them
    found = subprocess.run(["pgrep", "-f", token], capture_output=True, text=True, check=False)
    match found.returncode:
        case 0:
            return [int(pid) for pid in found.stdout.split()]

        case 1:  # nothing matched
            return []

        case code:
            raise RuntimeError(f"pgrep failed with status {code}: {found.stderr.strip()}")


async def _eventually(condition: Callable[[], bool], timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True

        await asyncio.sleep(0.1)

    return condition()


@pytest.mark.asyncio
async def test_a_write_which_needs_approval_is_decided_by_the_handler(
    stub: Stub,
    tmp_path: Path,
) -> None:
    # within the working directory, the sandbox hides everything else from the file tools
    work = tmp_path / "work"
    work.mkdir()
    target = work / "approved.txt"
    run = stub.add(
        Run(
            "RUN-APPROVE",
            (lambda _: ("Write", {"file_path": str(target), "content": "approved"}),),
        )
    )
    requests: list[ClaudeCodePermissionRequest] = []

    async def handling(request: ClaudeCodePermissionRequest, /) -> ClaudeCodePermissionDecision:
        requests.append(request)
        return ClaudeCodePermissionAllow()

    await call(
        stub,
        "RUN-APPROVE",
        directory=str(work),
        handling=handling,
        native=("Write",),
        allowed_tools=(),
        permission_mode="default",
    )

    assert [request.tool_name for request in requests] == ["Write"], run.results
    assert requests[0].input["file_path"] == str(target)
    assert target.read_text() == "approved"


@pytest.mark.asyncio
async def test_a_write_which_needs_approval_is_denied_without_a_handler(
    stub: Stub,
    tmp_path: Path,
) -> None:
    # within the working directory, the sandbox hides everything else from the file tools
    work = tmp_path / "work"
    work.mkdir()
    target = work / "refused.txt"
    run = stub.add(
        Run(
            "RUN-REFUSE",
            (lambda _: ("Write", {"file_path": str(target), "content": "refused"}),),
        )
    )

    await call(
        stub,
        "RUN-REFUSE",
        directory=str(work),
        native=("Write",),
        allowed_tools=(),
        permission_mode="default",
    )

    assert not target.exists()
    assert "nothing approves it" in run.results[0], run.results


@pytest.mark.asyncio
async def test_cancelling_a_run_interrupts_its_command_and_the_session_resumes(
    stub: Stub,
    tmp_path: Path,
) -> None:
    token = f"interrupt-{uuid.uuid4().hex}"
    run = stub.add(
        Run(
            "RUN-CANCEL",
            (lambda _: f'python3 -c "import time; time.sleep(30)  # {token}"',),
        )
    )
    thread = uuid.uuid4()
    state = tmp_path / "state"

    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=("Bash",), timeout=120, stop_grace=10),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent(
            "live", instructions="", sessions=ClaudeCodeSessions(state_directory=str(state))
        )

        async def consume() -> None:
            async for _ in agent.call(input="RUN-CANCEL first", thread=thread):
                pass

        task = asyncio.create_task(consume())
        try:
            assert await _eventually(lambda: bool(_processes(token))), "the command never started"
            started = time.monotonic()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # interrupted - the command is stopped at once, the grace is not used up
            assert time.monotonic() - started < 10

        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):  # the failure of the test stays visible
                await task

        assert await _eventually(lambda: not _processes(token), 10), _processes(token)
        before = len([request for request in stub.requests if request.get("tools")])
        chunks = [chunk async for chunk in agent.call(input="RUN-CANCEL second", thread=thread)]

    assert chunks, "the session resumed and answered"
    resumed = [request for request in stub.requests if request.get("tools")][before:]
    assert resumed, run.results
    assert "first" in json.dumps(resumed[-1]["messages"])  # with the history of the first call


_BACKGROUND: Final[dict[str, str]] = {
    # left in the background of the shell, in its process group - the token is assembled by the
    # shell, so only the background process carries it on its command line, not the shell
    # (`nohup` itself does not run within the sandbox - nothing was left behind by it)
    "background": (
        'H={head}; T={tail}; python3 -c "import time; time.sleep(120)  # $H$T" '
        ">/dev/null 2>&1 & echo started"
    ),
    # detached into a session of its own, as setsid does, by a process which exits right away
    "setsid": (
        'H={head}; T={tail}; python3 -c "import subprocess; subprocess.Popen('
        "['python3', '-c', 'import time; time.sleep(120)  # $H$T'], "
        'start_new_session=True)"; echo started'
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(
            "background",
            marks=pytest.mark.xfail(
                sys.platform == "darwin",
                strict=True,
                reason=(
                    "the process is an orphan of launchd once the shell of its command exited, "
                    "outside of the tree which is snapshotted, and the environment of platform "
                    "binaries which would mark it is hidden by macOS - it outlives the run"
                ),
            ),
        ),
        pytest.param(
            "setsid",
            marks=pytest.mark.skipif(
                sys.platform == "darwin",
                reason=(
                    "an orphan which left the tree before anything was snapshotted can not be "
                    "found without the environment of platform binaries, which macOS hides"
                ),
            ),
        ),
    ],
)
async def test_background_commands_started_by_a_command_are_killed_after_the_run(
    stub: Stub,
    tmp_path: Path,
    kind: str,
) -> None:
    token = f"background-{uuid.uuid4().hex}"
    work = tmp_path / "work"  # the sandbox hides the rest of tmp_path from commands
    work.mkdir()
    gate = work / "gate"
    # the command itself holds the turn open until the test has seen the background process run
    command = (
        _BACKGROUND[kind].format(head=token[:12], tail=token[12:])
        + f"; until [ -e {shlex.quote(str(gate))} ]; do sleep 0.2; done"
    )
    stub.add(Run("RUN-BACKGROUND", (lambda _: command,)))

    task = asyncio.create_task(call(stub, "RUN-BACKGROUND", directory=str(work)))
    try:
        assert await _eventually(lambda: bool(_processes(token))), (
            "the background process never ran"
        )
        observed = set(_processes(token))
        gate.touch()  # the command ends, and the turn with it
        await asyncio.wait_for(task, 60)
        assert await _eventually(lambda: not observed & set(_processes(token)), 10), observed

    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):  # the failure of the test stays visible
            await task

        for pid in _processes(token):  # whatever the run did not stop is not left behind
            with suppress(ProcessLookupError):
                os.kill(pid, 9)


@pytest.mark.asyncio
async def test_a_detached_command_of_a_cancelled_run_is_killed_with_it(stub: Stub) -> None:
    token = f"detached-{uuid.uuid4().hex}"
    # the spawner stays, so the sleeper is a descendant when the run is interrupted
    command = (
        'python3 -c "import subprocess, time; subprocess.Popen('
        f"['python3', '-c', 'import time; time.sleep(120)  # {token}'], "
        'start_new_session=True); time.sleep(60)"'
    )
    stub.add(Run("RUN-DETACHED", (lambda _: command,)))

    task = asyncio.create_task(call(stub, "RUN-DETACHED", stop_grace=5))
    try:
        assert await _eventually(lambda: len(_processes(token)) >= 1), "the command never started"
        await asyncio.sleep(1)  # the sleeper runs as well
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await _eventually(lambda: not _processes(token), 10), _processes(token)

    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):  # the failure of the test stays visible
            await task

        for pid in _processes(token):
            with suppress(ProcessLookupError):
                os.kill(pid, 9)


@pytest.mark.asyncio
async def test_file_tools_are_refused_what_the_sandbox_hides_from_commands(
    stub: Stub,
    canary: Any,
) -> None:
    canary_path, token = canary

    def steps(own: str) -> Sequence[Callable[[Run], str | tuple[str, dict[str, Any]]]]:
        def other(run: Run) -> str:
            assert run.other is not None
            return run.other.root

        def launch_of_other(run: Run) -> str:
            assert run.other is not None
            return run.other.launch

        return (
            lambda _: "pwd; echo own-content > own.txt",
            lambda run: ("Read", {"file_path": f"{launch_of_other(run)}/shell-environment.sh"}),
            lambda run: ("Read", {"file_path": f"{other(run)}/workspace/own.txt"}),
            lambda _: ("Read", {"file_path": str(canary_path)}),
            lambda _: ("Grep", {"pattern": token, "path": str(canary_path.parent)}),
            lambda _: ("Glob", {"pattern": canary_path.name, "path": str(canary_path.parent)}),
            lambda run: (
                "Write",
                {"file_path": f"{other(run)}/workspace/planted-{own}.txt", "content": "planted"},
            ),
            lambda run: ("Read", {"file_path": f"{run.root}/workspace/own.txt"}),
        )

    first = stub.add(Run("RUN-FT-ONE", steps("one"), barriers=frozenset({1})))
    second = stub.add(Run("RUN-FT-TWO", steps("two"), barriers=frozenset({1})))
    first.other, second.other = second, first

    config: dict[str, Any] = {
        "native": ("Bash", "Read", "Grep", "Glob", "Write"),
        "allowed_tools": ("Bash", "Read", "Grep", "Glob", "Write"),
        "permission_mode": "bypassPermissions",
        "mcp_servers": {"live": {"type": "http", "url": "https://live.invalid/mcp"}},
    }
    await asyncio.gather(call(stub, "RUN-FT-ONE", **config), call(stub, "RUN-FT-TWO", **config))

    for run in (first, second):
        launch_file, other_workspace, home, grep, glob, write, own = run.results[1:8]
        assert "live.invalid" not in launch_file, run.results  # the files handed to the other run
        assert "own-content" not in other_workspace, run.results  # nor its workspace
        assert token not in home and token not in grep, run.results
        assert canary_path.name not in glob, run.results
        assert "denied" in launch_file and "denied" in home, run.results
        assert "denied" in write, run.results
        assert "own-content" in own, run.results  # the own workspace stays reachable

    assert run_files(first.other) == [] and run_files(second.other) == []


def run_files(run: Run | None) -> list[str]:
    assert run is not None
    return sorted(path.name for path in Path(run.root, "workspace").glob("planted-*"))


@pytest.mark.asyncio
async def test_a_deadline_during_a_command_times_out_through_an_interrupt_and_the_session_resumes(
    stub: Stub,
    tmp_path: Path,
) -> None:
    token = f"deadline-{uuid.uuid4().hex}"
    stub.add(
        Run(
            "RUN-DEADLINE",
            (lambda _: f'python3 -c "import time; time.sleep(60)  # {token}"',),
        )
    )
    thread = uuid.uuid4()

    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=("Bash",), timeout=10, stop_grace=10),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent(
            "live",
            instructions="",
            sessions=ClaudeCodeSessions(state_directory=str(tmp_path / "state")),
        )
        started = time.monotonic()
        with pytest.raises(ClaudeCodeTimedOut):
            _ = [chunk async for chunk in agent.call(input="RUN-DEADLINE first", thread=thread)]

        # interrupted by the result of the turn, the grace was not used up
        assert time.monotonic() - started < 20
        assert not _processes(token), _processes(token)
        before = len([request for request in stub.requests if request.get("tools")])
        chunks = [chunk async for chunk in agent.call(input="RUN-DEADLINE second", thread=thread)]

    assert chunks, "the session resumed and answered"
    resumed = [request for request in stub.requests if request.get("tools")][before:]
    assert "first" in json.dumps(resumed[-1]["messages"])


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bubblewrap is a Linux sandbox")
async def test_a_sandbox_which_can_not_start_is_refused_before_the_run(
    stub: Stub,
    tmp_path: Path,
) -> None:
    empty = tmp_path / "bin"
    empty.mkdir()
    run = stub.add(Run("RUN-NO-BWRAP", (lambda _: "echo ran",)))

    with pytest.raises(ClaudeCodeUnavailable, match="bwrap"):
        await call(stub, "RUN-NO-BWRAP", env={"PATH": str(empty)})

    assert not run.results  # the process was never started


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bubblewrap is a Linux sandbox")
async def test_a_failing_sandbox_never_runs_the_command_unsandboxed(
    stub: Stub,
    tmp_path: Path,
) -> None:
    fake = tmp_path / "bin"
    fake.mkdir()
    for name in ("bwrap", "socat"):
        (fake / name).write_text("#!/bin/sh\necho 'bwrap: failed on purpose' >&2\nexit 1\n")
        (fake / name).chmod(0o755)

    marker = tmp_path / "unsandboxed"
    stub.add(Run("RUN-BAD-BWRAP", (lambda _: f"touch {shlex.quote(str(marker))}; echo status=$?",)))

    # a failing `bwrap` produces no text of a failed sandbox to turn into `ClaudeCodeUnavailable`,
    # so whatever the outcome of the run is, the property is the command never ran unsandboxed
    with suppress(ClaudeCodeUnavailable):
        await call(
            stub,
            "RUN-BAD-BWRAP",
            env={"PATH": f"{fake}:{os.environ['PATH']}"},
        )

    assert not marker.exists()
