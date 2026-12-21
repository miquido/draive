import hashlib
import json
import os
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from haiway import ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeEvent,
    ClaudeCodeLaunch,
    ClaudeCodeLocalLogin,
    ClaudeCodeOAuthToken,
    ClaudeCodeRunner,
    ClaudeCodeSessions,
    ClaudeCodeStarted,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
    claude_code_agent,
)
from draive.claude.login import (
    ClaudeCodeLoginFile,
    _service,  # pyright: ignore[reportPrivateUsage]
)
from tests._claude_cli import write_fake_claude, write_fake_sandbox_tools
from tests.test_claude_session_management import _stored  # pyright: ignore[reportPrivateUsage]

# Behaviour of ``ClaudeCodeLocalLogin`` which the pass-through keeps: where the store of a login
# is, what is never readable by a run, which source a run has to report, that other credentials
# get nothing of a login, and that a fork copies nothing of it

DEFAULT_ITEM = "Claude Code-credentials"
AGENT = "agent://claude/one"


@pytest.fixture(autouse=True)
def _isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # never the login of the user - a test home, a file store, no keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    monkeypatch.setattr("draive.claude.login._SECURITY", str(tmp_path / "no-security"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    # Linux refuses a sandboxed `Bash` without them, whatever the host has installed
    tools: str = write_fake_sandbox_tools(tmp_path_factory.mktemp("sandbox"))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ.get('PATH', os.defpath)}")


def _hashed(directory: str) -> str:
    return f"{DEFAULT_ITEM}-{hashlib.sha256(directory.encode()).hexdigest()[:8]}"


def _file_store(login: ClaudeCodeLocalLogin, monkeypatch: pytest.MonkeyPatch) -> str:
    # the directory whose credentials file the run uses where there is no keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    return ClaudeCodeLoginFile.directory(login)


def _keychain_item(login: ClaudeCodeLocalLogin, monkeypatch: pytest.MonkeyPatch) -> str:
    # the keychain item the run uses on macOS
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: True)
    return _service(login)


def _login_directory(root: Path, name: str = "login") -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    expires = int(time.time() * 1000) + 3_600_000
    (directory / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "sk-ant-oat01-fake-access",
                    "refreshToken": "sk-ant-ort01-fake-refresh",
                    "expiresAt": expires,
                    "scopes": ["user:inference", "user:mcp_servers"],
                }
            }
        )
    )
    return directory


def _login_material(recorded: dict[str, Any]) -> list[str]:
    # what of a login reached the process
    found: list[str] = [
        name for name in ("credentials", "credentials_link") if recorded[name] is not None
    ]
    if "CLAUDE_SECURESTORAGE_CONFIG_DIR" in recorded["environment"]:
        found.append("CLAUDE_SECURESTORAGE_CONFIG_DIR")

    return found


def _plant_login_material(root: Path, outside: Path) -> list[Path]:
    # what a run with a local login can leave within a session root
    target = outside / ".credentials.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("{}")
    link = root / "claude" / ".credentials.json"
    link.symlink_to(target)
    return [link]


@pytest.mark.parametrize(
    ("directory", "expected"),
    [
        ("~/login", "{home}/login"),
        ("~/.claude", "{home}/.claude"),  # explicit, not the default store
        ("/a/./b/", "/a/./b/"),
        ("/a//b", "/a//b"),
        ("/a/../b", "/a/../b"),
    ],
)
def test_an_explicit_directory_is_taken_verbatim_with_the_home_expanded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
    expected: str,
) -> None:
    login = ClaudeCodeLocalLogin(config_directory=directory)
    spelled: str = expected.format(home=tmp_path / "home")
    # an explicit directory wins over the environment
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/from/the/environment")

    assert _file_store(login, monkeypatch) == spelled
    assert _keychain_item(login, monkeypatch) == _hashed(spelled)


@pytest.mark.parametrize("directory", ["/c/./d/", "/c//d", "relative/dir", "~/unexpanded"])
def test_the_directory_of_the_environment_is_taken_verbatim(
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", directory)

    assert _file_store(ClaudeCodeLocalLogin(), monkeypatch) == directory
    assert _keychain_item(ClaudeCodeLocalLogin(), monkeypatch) == _hashed(directory)


@pytest.mark.parametrize("variable", [None, ""])
def test_without_a_directory_the_default_store_is_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variable: str | None,
) -> None:
    # Claude Code treats an empty variable as unset
    if variable is not None:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", variable)

    assert _file_store(ClaudeCodeLocalLogin(), monkeypatch) == str(tmp_path / "home" / ".claude")
    assert _keychain_item(ClaudeCodeLocalLogin(), monkeypatch) == DEFAULT_ITEM


@pytest.mark.asyncio
async def test_the_login_directory_is_denied_to_the_sandbox_and_the_file_tools(
    tmp_path: Path,
) -> None:
    directory = _login_directory(tmp_path)
    launches: list[ClaudeCodeLaunch] = []

    async def running(launch: ClaudeCodeLaunch) -> AsyncGenerator[ClaudeCodeEvent]:
        launches.append(launch)
        yield ClaudeCodeStarted(session_id="s", api_key_source="none")

    login = ClaudeCodeLocalLogin(config_directory=str(directory))
    async with ctx.scope(
        "test",
        ClaudeCodeConfig(tools=("Read", "Bash")),
        ClaudeCodeRunner(binary="/fake", running=running, credential=login),
    ):
        with pytest.raises(ClaudeCodeUnfinished):  # the runner ends without a result
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    (launch,) = launches
    filesystem = launch.settings["sandbox"]["filesystem"]
    path = str(directory)
    assert path in filesystem["denyRead"]
    assert path in filesystem["denyWrite"]
    assert path not in filesystem.get("allowRead", ())
    for tool in ("Read", "Edit"):
        assert f"{tool}(/{path})" in launch.denied_tools
        assert f"{tool}(/{path}/**)" in launch.denied_tools


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "accepted"), [("none", True), ("ANTHROPIC_API_KEY", False)])
async def test_a_local_login_run_has_to_report_the_oauth_source(
    tmp_path: Path,
    source: str,
    accepted: bool,
) -> None:
    directory = _login_directory(tmp_path)
    config = ClaudeCodeConfig(timeout=30, stop_grace=2, env={"FAKE_CLAUDE_SOURCE": source})
    login = ClaudeCodeLocalLogin(config_directory=str(directory))

    async with ctx.scope(
        "test",
        config,
        disposables=(ClaudeCode(binary=write_fake_claude(tmp_path), credential=login),),
    ):
        if accepted:
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

        else:
            with pytest.raises(ClaudeCodeUnavailable, match="'ANTHROPIC_API_KEY'"):
                _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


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
async def test_static_credentials_keep_their_descriptor_and_get_nothing_of_a_login(
    tmp_path: Path,
    credential: ClaudeCodeApiKey | ClaudeCodeOAuthToken,
    variable: str,
) -> None:
    default = _login_directory(tmp_path / "home", ".claude")  # the login of the user, never used
    record = tmp_path / "record.json"

    async with ctx.scope(
        "test",
        ClaudeCodeConfig(
            timeout=30,
            stop_grace=2,
            tools=("Read", "Bash"),
            env={"FAKE_CLAUDE_RECORD": str(record)},
        ),
        disposables=(ClaudeCode(binary=write_fake_claude(tmp_path), credential=credential),),
    ):
        _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    recorded = json.loads(record.read_text())
    assert recorded["variable"] == variable
    assert recorded["key"] == credential.value
    assert _login_material(recorded) == []
    denied = recorded["initialize"]["request"]["disallowedTools"]
    assert not any(str(default) in rule for rule in denied)


@pytest.mark.asyncio
async def test_a_fork_copies_nothing_of_a_login(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    planted = _plant_login_material(source.directory, tmp_path / "outside")
    sessions = ClaudeCodeSessions(state_directory=str(state))
    into = uuid4()

    await sessions.fork(AGENT, thread, into=into)

    copy = sessions.root(AGENT, into).directory
    for path in planted:
        assert not os.path.lexists(copy / path.relative_to(source.directory)), path
        assert path.is_symlink()  # the source is untouched

    assert (copy / "claude" / ".claude.json").is_file()
