import asyncio
import hashlib
import json
import os
import shlex
import stat
import sys
import time
import traceback
from collections.abc import AsyncGenerator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from haiway import ValidationError, ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeAccessToken,
    ClaudeCodeAccountConnectors,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeConnectorsAt,
    ClaudeCodeEvent,
    ClaudeCodeLaunch,
    ClaudeCodeLocalLogin,
    ClaudeCodeLoginUnusable,
    ClaudeCodeNoSandbox,
    ClaudeCodeOAuthToken,
    ClaudeCodeResult,
    ClaudeCodeRetrying,
    ClaudeCodeRunner,
    ClaudeCodeSessions,
    ClaudeCodeStarted,
    ClaudeCodeSuccess,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude._settings import file_tool_denials
from draive.claude.login import (
    ClaudeCodeLoginFile,
    _service,  # pyright: ignore[reportPrivateUsage]
)
from draive.claude.workspace import ClaudeCodeWorkspace
from tests._claude_cli import alive, write_fake_claude

TOKEN = "sk-ant-oat01-login-access-token"
RENEWED = "sk-ant-oat01-login-renewed-token"
REFRESH_TOKEN = "sk-ant-ort01-never-in-a-run"
HOUR_MS = 3_600_000
SCOPES = ("user:inference", "user:mcp_servers")

# a fake `/usr/bin/security` - records its invocations, prints the item of FAKE_SECURITY_ITEM the
# way `find-generic-password -w` does, FAKE_SECURITY_MODE selects another outcome
_FAKE_SECURITY = """\
import json, os, sys, time

with open(os.environ["FAKE_SECURITY_CALLS"], "a") as file:
    file.write(json.dumps({"arguments": sys.argv[1:], "pid": os.getpid()}) + "\\n")
mode = os.environ.get("FAKE_SECURITY_MODE", "found")
if mode == "missing":
    sys.stderr.write("security: The specified item could not be found in the keychain.\\n")
    sys.exit(44)
if mode == "failing":
    sys.exit(51)
if mode == "hang":
    time.sleep(60)
with open(os.environ["FAKE_SECURITY_ITEM"], "rb") as file:
    sys.stdout.buffer.write(file.read() + b"\\n")
"""


@pytest.fixture(autouse=True)
def _isolated_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # never the login of the user - the file store of a test directory, no keychain, nothing of
    # the configuration of the environment
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    monkeypatch.setattr("draive.claude.login._SECURITY", str(tmp_path / "no-security"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _content(
    *,
    token: str = TOKEN,
    expires_in_ms: int = 3 * HOUR_MS,
    scopes: Any = SCOPES,
) -> dict[str, Any]:
    return {
        "claudeAiOauth": {
            "accessToken": token,
            "refreshToken": REFRESH_TOKEN,
            "expiresAt": int(time.time() * 1000) + expires_in_ms,
            "scopes": list(scopes),
            "subscriptionType": "max",
        }
    }


def _store(path: Path, content: dict[str, Any] | bytes) -> None:
    # replaced at once, as Claude Code does - a reader never sees a part of it
    temporary = path.with_name(f".{uuid4().hex}")
    temporary.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    temporary.replace(path)


def _login_directory(root: Path, *, name: str = "login", **content: Any) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    _store(directory / ".credentials.json", _content(**content))
    return directory


def _login(directory: Path) -> ClaudeCodeLocalLogin:
    return ClaudeCodeLocalLogin(config_directory=str(directory))


def _link(workspace: ClaudeCodeWorkspace) -> Path:
    return Path(workspace.config_directory) / ".credentials.json"


def _target(workspace: ClaudeCodeWorkspace) -> Path:
    return workspace.launch.path / ".credentials.json"


def _written(workspace: ClaudeCodeWorkspace) -> dict[str, Any]:
    return json.loads(_link(workspace).read_text())["claudeAiOauth"]


async def _until(condition: Callable[[], bool], seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not met"
        await asyncio.sleep(0.02)


def _captured(monkeypatch: pytest.MonkeyPatch, level: str) -> list[str]:
    messages: list[str] = []

    def log(message: str, *_: Any, **__: Any) -> None:
        messages.append(message)

    monkeypatch.setattr(ctx, f"log_{level}", log)
    return messages


def _counted_reads(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    import draive.claude.login as login_module

    reads: list[float] = []
    original = login_module._stored  # pyright: ignore[reportPrivateUsage]

    async def counting(login: ClaudeCodeLocalLogin, /) -> ClaudeCodeAccessToken | str:
        reads.append(time.monotonic())
        return await original(login)

    monkeypatch.setattr(login_module, "_stored", counting)
    return reads


@pytest.mark.asyncio
async def test_the_run_gets_a_private_file_with_the_access_token_only(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)
    stored = json.loads((directory / ".credentials.json").read_text())["claudeAiOauth"]

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace) as login,
    ):
        link = _link(workspace)
        assert link.is_symlink()
        assert os.readlink(link) == str(_target(workspace))
        assert stat.S_IMODE(_target(workspace).stat().st_mode) == 0o600
        # exactly these fields, the expiry to the millisecond - never the refresh token
        assert _written(workspace) == {
            "accessToken": TOKEN,
            "expiresAt": stored["expiresAt"],
            "scopes": list(SCOPES),
        }
        assert REFRESH_TOKEN not in link.read_text()
        assert login.token.value == TOKEN
        assert tuple(login.token.scopes) == SCOPES
        # nothing temporary is left of the writing
        assert os.listdir(workspace.launch.path) == [".credentials.json"]
        assert [
            name for name in os.listdir(workspace.config_directory) if name.startswith(".cred")
        ] == [".credentials.json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("leftover", ["file", "dangling link", "link elsewhere"])
async def test_a_leftover_in_the_configuration_directory_is_replaced(
    tmp_path: Path,
    leftover: str,
) -> None:
    directory = _login_directory(tmp_path)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("untouched")

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):
        link = _link(workspace)
        match leftover:
            case "file":
                link.write_text("left by an earlier run")

            case "dangling link":
                link.symlink_to(tmp_path / "gone" / ".credentials.json")

            case _:
                link.symlink_to(elsewhere)

        async with ClaudeCodeLoginFile.held(_login(directory), workspace):
            assert os.readlink(link) == str(_target(workspace))
            assert _written(workspace)["accessToken"] == TOKEN

    assert elsewhere.read_text() == "untouched"


@pytest.mark.asyncio
async def test_a_renewed_login_is_rewritten_atomically_behind_the_same_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    directory = _login_directory(tmp_path)
    renewals = [f"{RENEWED}-{index}" for index in range(20)]
    seen: list[str] = []

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace),
    ):
        link = _link(workspace)
        stop = asyncio.Event()

        async def reading() -> None:
            # a reader of the link always gets a whole file, the old one or the new one
            while not stop.is_set():
                seen.append(_written(workspace)["accessToken"])
                await asyncio.sleep(0)

        reader = asyncio.create_task(reading())
        for renewal in renewals:
            _store(directory / ".credentials.json", _content(token=renewal))
            await _until(lambda renewal=renewal: _written(workspace)["accessToken"] == renewal)

        stop.set()
        await reader
        assert os.readlink(link) == str(_target(workspace))
        assert stat.S_IMODE(_target(workspace).stat().st_mode) == 0o600
        assert set(_written(workspace)) == {"accessToken", "expiresAt", "scopes"}
        assert os.listdir(workspace.launch.path) == [".credentials.json"]

    assert set(seen) <= {TOKEN, *renewals}


@pytest.mark.asyncio
async def test_an_unchanged_login_is_not_rewritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    reads = _counted_reads(monkeypatch)
    directory = _login_directory(tmp_path)

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace),
    ):
        written = _target(workspace).stat()
        await _until(lambda: len(reads) > 5)
        assert _target(workspace).stat().st_ino == written.st_ino


@pytest.mark.asyncio
async def test_a_login_with_other_scopes_only_is_rewritten(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    directory = _login_directory(tmp_path)
    stored = json.loads((directory / ".credentials.json").read_text())
    stored["claudeAiOauth"]["scopes"] = ["user:inference"]  # the same token and expiry

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace),
    ):
        assert _written(workspace)["scopes"] == list(SCOPES)
        _store(directory / ".credentials.json", stored)
        await _until(lambda: _written(workspace)["scopes"] == ["user:inference"], seconds=2)
        assert _written(workspace)["accessToken"] == TOKEN


@pytest.mark.asyncio
async def test_waking_reads_the_login_at_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 600.0)
    directory = _login_directory(tmp_path)

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace) as login,
    ):
        _store(directory / ".credentials.json", _content(token=RENEWED))
        await asyncio.sleep(0.2)
        assert _written(workspace)["accessToken"] == TOKEN  # not before it is woken

        login.wake()
        await _until(lambda: _written(workspace)["accessToken"] == RENEWED, seconds=2)


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "woken"), [(401, True), (529, False), (None, False)])
async def test_a_rejected_token_wakes_the_login_of_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int | None,
    woken: bool,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 600.0)
    directory = _login_directory(tmp_path)
    seen: list[str] = []

    async def running(launch: ClaudeCodeLaunch) -> AsyncGenerator[ClaudeCodeEvent]:
        credentials = Path(launch.workspace.config_directory) / ".credentials.json"
        yield ClaudeCodeStarted(session_id="s", api_key_source="none")
        _store(directory / ".credentials.json", _content(token=RENEWED))
        yield ClaudeCodeRetrying(
            attempt=1, max_retries=10, delay_ms=500, error_status=status, error="failed"
        )
        # Claude Code reads its credentials again after the delay of the retry
        deadline = time.monotonic() + (2 if woken else 0.3)
        while RENEWED not in credentials.read_text() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)

        seen.append(json.loads(credentials.read_text())["claudeAiOauth"]["accessToken"])
        yield ClaudeCodeResult(session_id="s", outcome=ClaudeCodeSuccess(text="ok"), turns=1)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(),
        ClaudeCodeRunner(binary="/fake", running=running, credential=_login(directory)),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    assert seen == [RENEWED if woken else TOKEN]


@pytest.mark.asyncio
async def test_an_expired_login_is_refused_with_how_to_renew_it(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, expires_in_ms=-60_000)

    with pytest.raises(ClaudeCodeLoginUnusable) as verified:
        await ClaudeCodeLoginFile.verify(_login(directory))

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):
        with pytest.raises(ClaudeCodeLoginUnusable) as held:
            async with ClaudeCodeLoginFile.held(_login(directory), workspace):
                pass

        assert not os.path.lexists(_link(workspace))
        assert os.listdir(workspace.launch.path) == []

    for failure in (verified.value, held.value):
        assert "has expired" in failure.reason
        assert "claude /login" in failure.reason
        assert "open Claude Code" in failure.reason
        assert not _holds(failure, TOKEN)
        assert not _holds(failure, REFRESH_TOKEN)


@pytest.mark.asyncio
async def test_a_login_expired_since_the_scope_was_entered_fails_the_run(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)

    async def running(launch: ClaudeCodeLaunch) -> AsyncGenerator[ClaudeCodeEvent]:
        raise AssertionError("not expected to run")
        yield  # pragma: no cover

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(),
        disposables=(ClaudeCode(binary=write_fake_claude(tmp_path), credential=_login(directory)),),
    ):
        _store(directory / ".credentials.json", _content(expires_in_ms=-1))
        runner = ctx.state(ClaudeCodeRunner)
        async with ctx.scope("fake", runner.updating(running=running)):
            with pytest.raises(ClaudeCodeLoginUnusable, match="claude /login"):
                _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
async def test_a_failed_read_while_watching_keeps_the_file_and_is_warned_about_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    warnings = _captured(monkeypatch, "warning")
    reads = _counted_reads(monkeypatch)
    directory = _login_directory(tmp_path)

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace),
    ):
        _store(directory / ".credentials.json", b"not json " + REFRESH_TOKEN.encode())
        count = len(reads)
        await _until(lambda: len(reads) > count + 10)
        assert _written(workspace)["accessToken"] == TOKEN
        (warning,) = warnings
        assert "could not be read" in warning
        assert "malformed" in warning
        assert REFRESH_TOKEN not in warning

        # readable again, the renewed login is written and a later failure is reported again
        _store(directory / ".credentials.json", _content(token=RENEWED))
        await _until(lambda: _written(workspace)["accessToken"] == RENEWED)
        (directory / ".credentials.json").unlink()
        await _until(lambda: len(warnings) == 2)
        assert "no credentials file" in warnings[1]
        assert _written(workspace)["accessToken"] == RENEWED


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root writes to read-only directories")
async def test_a_failed_rewrite_keeps_the_file_and_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    warnings = _captured(monkeypatch, "warning")
    directory = _login_directory(tmp_path)

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(_login(directory), workspace),
    ):
        workspace.launch.path.chmod(0o500)
        try:
            _store(directory / ".credentials.json", _content(token=RENEWED))
            await _until(lambda: bool(warnings))
            await asyncio.sleep(0.1)
            (warning,) = warnings
            assert "could not be rewritten" in warning
            assert "Permission denied" in warning
            assert _written(workspace)["accessToken"] == TOKEN

        finally:
            workspace.launch.path.chmod(0o700)

        await _until(lambda: _written(workspace)["accessToken"] == RENEWED)


@pytest.mark.asyncio
async def test_exiting_removes_the_link_and_stops_watching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    reads = _counted_reads(monkeypatch)
    directory = _login_directory(tmp_path)

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):
        async with ClaudeCodeLoginFile.held(_login(directory), workspace):
            await _until(lambda: len(reads) > 3)

        assert not os.path.lexists(_link(workspace))
        count = len(reads)
        await asyncio.sleep(0.2)
        assert len(reads) == count


@pytest.mark.asyncio
async def test_a_cancelled_run_removes_the_link_and_stops_watching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    reads = _counted_reads(monkeypatch)
    directory = _login_directory(tmp_path)
    entered = asyncio.Event()

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):

        async def holding() -> None:
            async with ClaudeCodeLoginFile.held(_login(directory), workspace):
                entered.set()
                await asyncio.sleep(60)

        task = asyncio.create_task(holding())
        await entered.wait()
        await _until(lambda: len(reads) > 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not os.path.lexists(_link(workspace))
        count = len(reads)
        await asyncio.sleep(0.2)
        assert len(reads) == count


@pytest.mark.asyncio
async def test_exiting_leaves_a_link_which_is_not_its_own(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)
    other = tmp_path / "other.json"

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):
        async with ClaudeCodeLoginFile.held(_login(directory), workspace):
            _link(workspace).unlink()
            _link(workspace).symlink_to(other)

        assert os.readlink(_link(workspace)) == str(other)


@pytest.mark.asyncio
async def test_a_session_root_keeps_no_link_after_the_run(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)
    record = tmp_path / "record.json"
    sessions = ClaudeCodeSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(timeout=30, stop_grace=2, env={"FAKE_CLAUDE_RECORD": str(record)}),
        disposables=(ClaudeCode(binary=write_fake_claude(tmp_path), credential=_login(directory)),),
    ):
        agent = claude_code_agent("coder", sessions=sessions)
        _ = [chunk async for chunk in agent.call(input="hello", thread=thread)]

    configuration = sessions.root(agent.identity.uri, thread).directory / "claude"
    assert json.loads(record.read_text())["credentials_link"] is not None
    assert configuration.is_dir()
    assert not os.path.lexists(configuration / ".credentials.json")


@pytest.mark.asyncio
async def test_a_run_reads_the_credentials_file_and_gets_no_descriptor(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path)
    record = tmp_path / "record.json"
    config = ClaudeCodeConfig(
        timeout=30,
        stop_grace=2,
        connectors=ClaudeCodeAccountConnectors(),
        env={"FAKE_CLAUDE_RECORD": str(record)},
    )

    async with ctx.scope(
        "test",
        config,
        disposables=(ClaudeCode(binary=write_fake_claude(tmp_path), credential=_login(directory)),),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    recorded = json.loads(record.read_text())
    assert recorded["variable"] is None
    assert recorded["key"] is None
    assert Path(recorded["credentials_link"]).name == ".credentials.json"
    assert recorded["credentials_link"] != recorded["environment"]["CLAUDE_CONFIG_DIR"]
    credentials = json.loads(recorded["credentials"])["claudeAiOauth"]
    assert credentials["accessToken"] == TOKEN
    assert set(credentials) == {"accessToken", "expiresAt", "scopes"}
    assert "CLAUDE_CODE_OAUTH_SCOPES" not in recorded["environment"]
    assert recorded["environment"]["MCP_CONNECTION_NONBLOCKING"] == "0"
    assert recorded["environment"]["CLAUDE_CONFIG_DIR"] != str(directory)
    assert "--strict-mcp-config" not in recorded["arguments"]
    assert TOKEN not in json.dumps(recorded["arguments"])
    assert REFRESH_TOKEN not in json.dumps(recorded)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credential", "variable"),
    [
        (ClaudeCodeApiKey(value="sk-ant-api03-key"), "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR"),
        (
            ClaudeCodeOAuthToken(value="sk-ant-oat01-token"),
            "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR",
        ),
    ],
)
async def test_static_credentials_keep_their_descriptor_and_get_no_file(
    tmp_path: Path,
    credential: ClaudeCodeApiKey | ClaudeCodeOAuthToken,
    variable: str,
) -> None:
    record = tmp_path / "record.json"

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(timeout=30, stop_grace=2, env={"FAKE_CLAUDE_RECORD": str(record)}),
        disposables=(ClaudeCode(binary=write_fake_claude(tmp_path), credential=credential),),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    recorded = json.loads(record.read_text())
    assert recorded["variable"] == variable
    assert recorded["key"] == credential.value
    assert recorded["credentials"] is None
    assert "CLAUDE_CODE_OAUTH_SCOPES" not in recorded["environment"]


@pytest.mark.asyncio
async def test_the_file_tools_never_reach_the_credentials_file_of_the_run() -> None:
    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):
        denied = file_tool_denials(ClaudeCodeConfig(), workspace)

    path = f"//{Path(workspace.config_directory).as_posix().lstrip('/')}/.credentials.json"
    assert f"Read({path})" in denied
    assert f"Edit({path})" in denied


@pytest.mark.asyncio
async def test_the_file_tools_never_reach_a_launch_directory_without_a_sandbox() -> None:
    config = ClaudeCodeConfig(sandbox=ClaudeCodeNoSandbox())
    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(config, None) as workspace,
        ClaudeCodeWorkspace.prepare(config, None) as other,
    ):
        denied = file_tool_denials(config, workspace)

    # the credentials file of a local login is within it - of this run and of any other one.
    # Rules are gitignore patterns, whose `*` stays within one name
    for tool in ("Read", "Edit"):
        rules = _rule_patterns(denied, tool)
        for launch in (workspace.launch_directory, other.launch_directory):
            for spelling in {launch, os.path.realpath(launch)}:
                assert rules.match_file(f"{spelling.lstrip('/')}/.credentials.json"), (
                    tool,
                    spelling,
                    denied,
                )

        # the root of the run stays readable
        assert not rules.match_file(f"{workspace.directory.lstrip('/')}/file"), denied


def _rule_patterns(
    rules: Sequence[str],
    tool: str,
) -> Any:
    pathspec = pytest.importorskip("pathspec")
    # absolute paths of rules are written with a double slash, of gitignore patterns with one
    return pathspec.GitIgnoreSpec.from_lines(
        [rule[len(tool) + 2 : -1] for rule in rules if rule.startswith(f"{tool}(//")]
    )


def test_the_directory_of_a_login_is_the_one_claude_code_uses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ClaudeCodeLoginFile.directory(ClaudeCodeLocalLogin()) == str(
        tmp_path / "home" / ".claude"
    )
    assert ClaudeCodeLoginFile.directory(_login(Path("~/work"))) == str(tmp_path / "home" / "work")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "configured"))
    assert ClaudeCodeLoginFile.directory(ClaudeCodeLocalLogin()) == str(tmp_path / "configured")
    # an explicit directory wins over the environment
    assert ClaudeCodeLoginFile.directory(_login(tmp_path / "explicit")) == str(
        tmp_path / "explicit"
    )
    # an empty variable is unset for Claude Code, as verified with 2.1.346
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "")
    assert ClaudeCodeLoginFile.directory(ClaudeCodeLocalLogin()) == str(
        tmp_path / "home" / ".claude"
    )
    assert _service(ClaudeCodeLocalLogin()) == "Claude Code-credentials"
    # never empty - None is the default directory
    with pytest.raises(ValidationError):
        ClaudeCodeLocalLogin(config_directory="")


@pytest.mark.asyncio
async def test_the_file_store_is_found_with_and_without_the_configured_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ClaudeCodeLoginUnusable, match="no credentials file"):
        await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())

    _login_directory(tmp_path / "home", name=".claude")
    await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())

    configured = tmp_path / "configured"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(configured))
    with pytest.raises(ClaudeCodeLoginUnusable, match=str(configured)):
        await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())

    _login_directory(tmp_path, name="configured")
    await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())


def _hashed(directory: str) -> str:
    return f"Claude Code-credentials-{hashlib.sha256(directory.encode()).hexdigest()[:8]}"


def test_the_keychain_item_is_named_after_the_configuration_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the default login of Claude Code, no directory of its own
    assert _service(ClaudeCodeLocalLogin()) == "Claude Code-credentials"
    # pinned by a value of Claude Code - the first 8 hex digits of the sha256 of the string
    assert _service(_login(Path("/Users/tester/.claude-work"))) == (
        "Claude Code-credentials-c4394a73"
    )
    # the string as it is given, after `~` expansion only - no normalization
    assert _service(ClaudeCodeLocalLogin(config_directory="~/.claude")) == _hashed(
        str(tmp_path / "home" / ".claude")
    )
    assert _service(ClaudeCodeLocalLogin(config_directory="/x/y/")) == _hashed("/x/y/")
    assert _service(ClaudeCodeLocalLogin(config_directory="/x/y/")) != _service(
        ClaudeCodeLocalLogin(config_directory="/x/y")
    )
    # the directory of the environment, the one the Claude Code of the user gets
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "~/raw")
    assert _service(ClaudeCodeLocalLogin()) == _hashed("~/raw")


def _fake_keychain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str = "found",
    content: dict[str, Any] | bytes | None = None,
) -> Path:
    script = tmp_path / "security.py"
    script.write_text(_FAKE_SECURITY)
    # a shebang can not take an interpreter path containing spaces, the launcher can
    security = tmp_path / "security"
    security.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n'
    )
    security.chmod(0o700)
    item = tmp_path / "keychain-item"
    _store(item, _content() if content is None else content)
    calls = tmp_path / "security-calls"
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: True)
    monkeypatch.setattr("draive.claude.login._SECURITY", str(security))
    monkeypatch.setenv("FAKE_SECURITY_CALLS", str(calls))
    monkeypatch.setenv("FAKE_SECURITY_ITEM", str(item))
    monkeypatch.setenv("FAKE_SECURITY_MODE", mode)
    monkeypatch.setenv("USER", "tester")
    return calls


def _calls(calls: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


@pytest.mark.asyncio
async def test_the_keychain_item_is_read_and_written_without_the_refresh_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_keychain(tmp_path, monkeypatch)
    # never a file of a directory on macOS
    _login_directory(tmp_path / "home", name=".claude", token="sk-ant-oat01-a-file-leftover")

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(ClaudeCodeLocalLogin(), workspace) as login,
    ):
        assert login.token.value == TOKEN
        assert _written(workspace)["accessToken"] == TOKEN
        assert REFRESH_TOKEN not in _link(workspace).read_text()
        assert "subscriptionType" not in _link(workspace).read_text()

    (call,) = _calls(calls)
    assert call["arguments"] == [
        "find-generic-password",
        "-s",
        "Claude Code-credentials",
        "-a",
        "tester",
        "-w",
    ]


@pytest.mark.asyncio
async def test_a_login_missing_from_the_keychain_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_keychain(tmp_path, monkeypatch, mode="missing")

    with pytest.raises(ClaudeCodeLoginUnusable) as failure:
        await ClaudeCodeLoginFile.verify(_login(Path("/Users/tester/.claude-work")))

    assert "not in the keychain" in failure.value.reason
    assert "Claude Code-credentials-c4394a73" in failure.value.reason
    assert "claude /login" in failure.value.reason


@pytest.mark.asyncio
async def test_a_failing_keychain_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_keychain(tmp_path, monkeypatch, mode="failing")

    with pytest.raises(ClaudeCodeLoginUnusable, match="exited with 51"):
        await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())


@pytest.mark.asyncio
async def test_an_unknown_user_of_the_keychain_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_keychain(tmp_path, monkeypatch)
    monkeypatch.delenv("USER")

    def unknown() -> str:
        raise OSError("No username set in the environment")

    monkeypatch.setattr("draive.claude.login.getpass.getuser", unknown)

    with pytest.raises(ClaudeCodeLoginUnusable, match="set USER"):
        await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())

    assert not _calls(calls)


@pytest.mark.asyncio
async def test_a_keychain_which_can_not_be_started_is_unusable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_keychain(tmp_path, monkeypatch)
    monkeypatch.setattr("draive.claude.login._SECURITY", str(tmp_path / "missing"))

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match="keychain can not be read"):
            await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())


@pytest.mark.asyncio
async def test_a_keychain_which_hangs_is_stopped_at_the_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_keychain(tmp_path, monkeypatch, mode="hang")
    monkeypatch.setattr("draive.claude.login._KEYCHAIN_TIMEOUT", 0.3)
    started = time.monotonic()

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match="took longer"):
            await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())

    assert time.monotonic() - started < 5
    (call,) = _calls(calls)
    assert not alive(call["pid"])


@pytest.mark.asyncio
async def test_a_keychain_read_failing_while_watching_keeps_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_keychain(tmp_path, monkeypatch)
    monkeypatch.setattr("draive.claude.login._POLL_INTERVAL", 0.01)
    warnings = _captured(monkeypatch, "warning")

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
        ClaudeCodeLoginFile.held(ClaudeCodeLocalLogin(), workspace),
    ):
        monkeypatch.setenv("FAKE_SECURITY_MODE", "missing")
        await _until(lambda: len(_calls(calls)) > 5)
        assert _written(workspace)["accessToken"] == TOKEN
        (warning,) = warnings
        assert "not in the keychain" in warning

        monkeypatch.setenv("FAKE_SECURITY_MODE", "found")
        _store(tmp_path / "keychain-item", _content(token=RENEWED))
        await _until(lambda: _written(workspace)["accessToken"] == RENEWED)


def _chain(exception: BaseException | None) -> list[BaseException]:
    chain: list[BaseException] = []
    while exception is not None and exception not in chain:
        chain.append(exception)
        chain.extend(_chain(exception.__cause__))
        exception = exception.__context__

    return chain


def _holds(exception: BaseException, codeword: str) -> bool:
    for current in _chain(exception):
        if codeword in str(current) or codeword in repr(current) or codeword in repr(vars(current)):
            return True

        for frame, _ in traceback.walk_tb(current.__traceback__):
            # the frames of this test hold the codeword they search for
            if frame.f_code.co_filename != __file__ and codeword in repr(frame.f_locals):
                return True

    return False


_MALFORMED = {
    "not json": ("not json " + REFRESH_TOKEN).encode(),
    "not utf-8": b"\xff\xfe" + REFRESH_TOKEN.encode(),
    "array": json.dumps([REFRESH_TOKEN]).encode(),
    "string": json.dumps({"claudeAiOauth": REFRESH_TOKEN}).encode(),
    "no token": json.dumps({"claudeAiOauth": {"refreshToken": REFRESH_TOKEN}}).encode(),
    "bad expiry": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": "soon",
                "scopes": [],
            }
        }
    ).encode(),
    "empty token": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": "",
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
                "scopes": [],
            }
        }
    ).encode(),
    "bad scopes": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
                "scopes": [1],
            }
        }
    ).encode(),
    "too large": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
                "scopes": [],
                "padding": "x" * 70_000,
            }
        }
    ).encode(),
    "nested deep": b'{"claudeAiOauth": {"refreshToken": "'
    + REFRESH_TOKEN.encode()
    + b'", "deep": '
    + b"[" * 30_000
    + b"]" * 30_000
    + b"}}",
    "no scopes": json.dumps(
        {
            "claudeAiOauth": {
                "accessToken": TOKEN,
                "refreshToken": REFRESH_TOKEN,
                "expiresAt": 1,
            }
        }
    ).encode(),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", list(_MALFORMED))
async def test_a_malformed_credentials_file_does_not_leak(tmp_path: Path, variant: str) -> None:
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / ".credentials.json").write_bytes(_MALFORMED[variant])

    with pytest.raises(ClaudeCodeLoginUnusable, match="malformed") as exc_info:
        await ClaudeCodeLoginFile.verify(_login(directory))

    exception = exc_info.value
    assert exception.__cause__ is None
    assert exception.__context__ is None
    for codeword in (REFRESH_TOKEN, TOKEN):
        assert not _holds(exception, codeword)


@pytest.mark.asyncio
@pytest.mark.parametrize("variant", list(_MALFORMED))
async def test_a_malformed_keychain_item_does_not_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
) -> None:
    _fake_keychain(tmp_path, monkeypatch, content=_MALFORMED[variant])

    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeLoginUnusable, match=r"keychain item.*malformed") as exc_info:
            await ClaudeCodeLoginFile.verify(ClaudeCodeLocalLogin())

    exception = exc_info.value
    assert exception.__cause__ is None
    assert exception.__context__ is None
    for codeword in (REFRESH_TOKEN, TOKEN):
        assert not _holds(exception, codeword)


def test_an_access_token_needs_a_timezone() -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeAccessToken(value=TOKEN, scopes=(), expires_at=datetime.now())

    assert ClaudeCodeAccessToken(value=TOKEN, scopes=(), expires_at=datetime.now(UTC))


@pytest.mark.asyncio
async def test_entering_the_scope_verifies_the_login_file(tmp_path: Path) -> None:
    binary = write_fake_claude(tmp_path)
    (tmp_path / "empty").mkdir()

    with pytest.raises(ClaudeCodeUnavailable, match="credentials file"):
        async with ctx.scope(
            "test",
            disposables=(
                ClaudeCode(
                    binary=binary,
                    credential=ClaudeCodeLocalLogin(config_directory=str(tmp_path / "empty")),
                ),
            ),
        ):
            pass

    directory = _login_directory(tmp_path)
    async with ctx.scope(
        "test",
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        pass


@pytest.mark.asyncio
async def test_connectors_without_the_scope_stop_the_run(tmp_path: Path) -> None:
    directory = _login_directory(tmp_path, scopes=("user:inference",))
    binary = write_fake_claude(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        with pytest.raises(ClaudeCodeUnavailable, match="mcp_servers"):
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "accepted"), [("none", True), ("ANTHROPIC_API_KEY", False)])
async def test_access_tokens_are_verified_by_the_none_source(
    tmp_path: Path,
    source: str,
    accepted: bool,
) -> None:
    directory = _login_directory(tmp_path)
    binary = write_fake_claude(tmp_path)
    config = ClaudeCodeConfig(timeout=30, stop_grace=2, env={"FAKE_CLAUDE_SOURCE": source})

    async with ctx.scope(
        "test",
        config,
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        if accepted:
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

        else:
            with pytest.raises(ClaudeCodeUnavailable, match="access token of a login"):
                _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
async def test_a_missing_binary_is_not_an_unusable_login(tmp_path: Path) -> None:
    client = ClaudeCode(
        binary=str(tmp_path / "missing"),
        credential=ClaudeCodeLocalLogin(config_directory=str(_login_directory(tmp_path))),
    )

    with pytest.raises(ClaudeCodeUnavailable) as failure:
        async with ctx.scope("test", disposables=(client,)):
            pass

    assert not isinstance(failure.value, ClaudeCodeLoginUnusable)


_CONNECTORS = json.dumps(
    [
        {"name": "claude.ai Fine", "status": "connected", "source": "claudeai"},
        {"name": "claude.ai Broken", "status": "failed", "source": "claudeai"},
        {"name": "claude.ai Login", "status": "needs-auth", "source": "claudeai"},
        {"name": "claude.ai Slow", "status": "pending", "source": "claudeai"},
        {"name": "local", "status": "failed", "source": "project"},
    ]
)


def _captured_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    warnings: list[str] = []

    def log_warning(message: str, *_: Any, **__: Any) -> None:
        warnings.append(message)

    monkeypatch.setattr(ctx, "log_warning", log_warning)
    return warnings


def _captured_records(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    def record_info(**kwargs: Any) -> None:
        records.append(kwargs)

    monkeypatch.setattr(ctx, "record_info", record_info)
    return records


async def _run_with_login(tmp_path: Path, **config: Any) -> None:
    binary = write_fake_claude(tmp_path)
    directory = _login_directory(tmp_path)
    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            env={"FAKE_CLAUDE_MCP": _CONNECTORS},
            **config,
        ),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
async def test_only_connectors_which_failed_are_warned_about(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _captured_warnings(monkeypatch)

    await _run_with_login(tmp_path, connectors=ClaudeCodeAccountConnectors())

    (reported,) = [warning for warning in warnings if "connectors" in warning]
    assert "claude.ai Broken" in reported
    assert "claude.ai Login" not in reported  # needs an authorization, only recorded
    assert "claude.ai Fine" not in reported
    assert "claude.ai Slow" not in reported
    assert TOKEN not in reported
    # the failed server which is not a connector has its own warning
    assert any("local" in warning and "Broken" not in warning for warning in warnings)


@pytest.mark.asyncio
async def test_unavailable_connectors_are_recorded_as_an_attribute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _captured_records(monkeypatch)

    await _run_with_login(tmp_path, connectors=ClaudeCodeAccountConnectors())

    started = next(
        record
        for record in records
        if "claude_code.connectors_unavailable" in record.get("attributes", {})
    )
    assert started["attributes"]["claude_code.connectors_unavailable"] == [
        "claude.ai Broken",
        "claude.ai Login",
    ]


@pytest.mark.asyncio
async def test_recorded_unavailable_connectors_are_bounded_and_empty_without_connectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _captured_records(monkeypatch)

    await _run_with_login(tmp_path)

    started = next(
        record
        for record in records
        if "claude_code.connectors_unavailable" in record.get("attributes", {})
    )
    assert started["attributes"]["claude_code.connectors_unavailable"] == []


@pytest.mark.asyncio
async def test_reported_connectors_are_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _captured_warnings(monkeypatch)
    many = json.dumps(
        [
            {"name": f"claude.ai C{index}", "status": "failed", "source": "claudeai"}
            for index in range(25)
        ]
    )
    binary = write_fake_claude(tmp_path)
    directory = _login_directory(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            connectors=ClaudeCodeAccountConnectors(),
            env={"FAKE_CLAUDE_MCP": many},
        ),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    (reported,) = [warning for warning in warnings if "connectors" in warning]
    assert "claude.ai C9" in reported
    assert "claude.ai C10" not in reported
    assert reported.endswith("and 15 more")


@pytest.mark.asyncio
async def test_connectors_are_not_reported_unless_they_are_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings = _captured_warnings(monkeypatch)

    await _run_with_login(tmp_path)

    assert not any("connectors" in warning for warning in warnings)


@pytest.mark.asyncio
async def test_the_filters_of_connectors_reach_the_run_with_the_configured_servers(
    tmp_path: Path,
) -> None:
    record = tmp_path / "record.json"
    binary = write_fake_claude(tmp_path)
    directory = _login_directory(tmp_path)

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            connectors=ClaudeCodeAccountConnectors(
                allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",))
            ),
            mcp_servers={"docs": {"type": "http", "url": "https://docs.example"}},
            env={"FAKE_CLAUDE_RECORD": str(record)},
        ),
        disposables=(
            ClaudeCode(
                binary=binary,
                credential=ClaudeCodeLocalLogin(config_directory=str(directory)),
            ),
        ),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    recorded = json.loads(record.read_text())
    settings = recorded["settings"]
    assert settings["allowedMcpServers"] == [
        {"serverUrl": "https://mcp.slack.com/*"},
        {"serverName": "docs"},
    ]
    assert "docs" in recorded["mcp_servers"]
