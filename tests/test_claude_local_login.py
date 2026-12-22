import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from haiway import Missing, ValidationError, ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeEvent,
    ClaudeCodeLaunch,
    ClaudeCodeLocalLogin,
    ClaudeCodeLoginUnusable,
    ClaudeCodeOAuthToken,
    ClaudeCodeResult,
    ClaudeCodeRunner,
    ClaudeCodeSessionRoot,
    ClaudeCodeSessions,
    ClaudeCodeStarted,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
    claude_code_agent,
)
from draive.claude._wire import WireAssistant, WireAssistantContent, WireText
from draive.claude.launch import (
    _prepare_environment,  # pyright: ignore[reportPrivateUsage]
)
from draive.claude.login import login_environment, login_store
from draive.claude.process import (
    _login_failure,  # pyright: ignore[reportPrivateUsage]
    run_process,
)
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.multimodal import TextContent
from tests._claude_cli import (
    SECRET,
    WORKSPACE,
    launch_for,
    write_fake_claude,
    write_fake_sandbox_tools,
)
from tests.test_claude_session_management import _stored  # pyright: ignore[reportPrivateUsage]

# Behaviour of ``ClaudeCodeLocalLogin`` which the pass-through keeps: where the store of a login
# is, what is never readable by a run, which source a run has to report, that other credentials
# get nothing of a login, and that a fork copies nothing of it

DEFAULT_ITEM = "Claude Code-credentials"
VARIABLE = "CLAUDE_SECURESTORAGE_CONFIG_DIR"
AGENT = "agent://claude/one"


@pytest.fixture(autouse=True)
def _isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    # never the login of the user - a test home, a file store, no keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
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
    return login_environment(login_store(login), os.environ)[VARIABLE]


def _keychain_item(login: ClaudeCodeLocalLogin, monkeypatch: pytest.MonkeyPatch) -> str:
    # the keychain item the run uses on macOS
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: True)
    # Claude Code takes the default item for an empty value, the hashed one for a path
    directory: str = login_environment(login_store(login), os.environ)[VARIABLE]
    return _hashed(directory) if directory else DEFAULT_ITEM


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
    found: list[str] = [name for name, link in recorded["login_links"].items() if link]
    if VARIABLE in recorded["environment"]:
        found.append(VARIABLE)

    return found


def _plant_login_material(root: Path, outside: Path) -> list[Path]:
    # what a run with a local login can leave within a session root, i.e. when it was killed
    links: list[Path] = []
    for name in (".claude", "Library/Keychains"):
        target = outside / name
        target.mkdir(parents=True, exist_ok=True)
        (target / "secret").write_text("never copied")
        link = root / "home" / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        links.append(link)

    return links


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


@pytest.mark.parametrize("directory", ["/c/./d/", "/c//d"])
def test_the_directory_of_the_environment_is_taken_verbatim(
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", directory)

    assert _file_store(ClaudeCodeLocalLogin(), monkeypatch) == directory
    assert _keychain_item(ClaudeCodeLocalLogin(), monkeypatch) == _hashed(directory)


# intentionally refused since relative stores were accepted: Claude Code resolves a relative store
# against the working directory of the run, the protection of the login against the one of draive
@pytest.mark.parametrize("directory", ["relative/dir", "~/unexpanded", "./login", "."])
def test_a_relative_directory_of_the_environment_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    directory: str,
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", directory)

    with pytest.raises(ClaudeCodeUnavailable, match="absolute"):
        login_store(ClaudeCodeLocalLogin())


@pytest.mark.parametrize("directory", ["relative/dir", "./login", ".", "~no-such-user-draive/x"])
def test_a_relative_explicit_directory_is_refused(directory: str) -> None:
    # ``~`` of an unknown user stays unexpanded, relative
    with pytest.raises(ValidationError, match="absolute after `~` expansion"):
        ClaudeCodeLocalLogin(config_directory=directory)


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


@pytest.mark.parametrize(("keychain", "expected"), [(True, {"USER": "login-user"}), (False, {})])
def test_the_account_of_the_keychain_item_reaches_the_run_on_macos_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keychain: bool,
    expected: dict[str, str],
) -> None:
    # Claude Code looks the item up for the account in ``USER``, without it the login is missing
    # (verified with 2.1.353), the file store of Linux needs no account
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: keychain)
    monkeypatch.setenv("USER", "login-user")
    environment = login_environment(
        login_store(ClaudeCodeLocalLogin(config_directory="/login")), os.environ
    )

    assert {name: value for name, value in environment.items() if name != VARIABLE} == expected


@pytest.mark.parametrize(
    ("parent", "expected"), [({"USER": "parent-user"}, "parent-user"), ({}, None)]
)
def test_the_account_of_the_keychain_item_comes_from_the_inherited_environment(
    monkeypatch: pytest.MonkeyPatch,
    parent: dict[str, str],
    expected: str | None,
) -> None:
    # the environment a launch inherits from is the one the account is taken from as well
    _macos(monkeypatch)
    monkeypatch.setenv("USER", "process-user")
    workspace = WORKSPACE.updating(login=login_store(ClaudeCodeLocalLogin(config_directory="/l")))

    with patch.dict(os.environ, parent, clear=True):
        environment = _prepare_environment(ClaudeCodeConfig(), workspace=workspace)

    assert environment.get("USER") == expected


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


# The pass-through: links of the home, the environment, denials, failures


def _macos(monkeypatch: pytest.MonkeyPatch) -> None:
    # the test home holds the "keychains" of the user, a run never reaches the real ones
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: True)


def _user_login(tmp_path: Path) -> tuple[Path, Path]:
    # ~/.claude and ~/Library/Keychains of the test user, with what a run must never read
    claude = tmp_path / "home" / ".claude"
    keychains = tmp_path / "home" / "Library" / "Keychains"
    for directory in (claude, keychains):
        directory.mkdir(parents=True)

    (claude / ".credentials.json").write_text('{"claudeAiOauth": {}}')
    (keychains / "login.keychain-db").write_text("keychain")
    return claude, keychains


def _links(home: str | Path) -> dict[str, str | None]:
    return {
        name: os.readlink(Path(home, name)) if Path(home, name).is_symlink() else None
        for name in (".claude", "Library/Keychains")
    }


@asynccontextmanager
async def _session_root(state: Path) -> AsyncGenerator[ClaudeCodeSessionRoot]:
    async with ctx.scope("test"):
        sessions = ClaudeCodeSessions(state_directory=str(state))
        async with sessions.opened(str(UUID(int=7))) as root:
            yield root


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config_directory", "claude_linked"),
    [(None, True), ("~/login", False)],
)
async def test_macos_homes_link_the_keychains_and_the_default_store_until_the_run_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_directory: str | None,
    claude_linked: bool,
) -> None:
    _macos(monkeypatch)
    claude, keychains = _user_login(tmp_path)
    login = ClaudeCodeLocalLogin(config_directory=config_directory)

    async with (
        _session_root(tmp_path / "state") as root,
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), root, login=login) as workspace,
    ):
        assert _links(workspace.home) == {
            ".claude": str(claude) if claude_linked else None,
            "Library/Keychains": str(keychains),
        }
        home = workspace.home

    # a home of a session outlives the run, the targets are untouched
    assert _links(home) == {".claude": None, "Library/Keychains": None}
    assert (claude / ".credentials.json").is_file()
    assert (keychains / "login.keychain-db").is_file()


@pytest.mark.asyncio
async def test_linux_homes_get_no_links(tmp_path: Path) -> None:
    _user_login(tmp_path)

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(
            ClaudeCodeConfig(), None, login=ClaudeCodeLocalLogin()
        ) as workspace,
    ):
        assert _links(workspace.home) == {".claude": None, "Library/Keychains": None}


@pytest.mark.asyncio
async def test_a_link_pointing_elsewhere_on_exit_is_left_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    _user_login(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    async with (
        _session_root(tmp_path / "state") as root,
        ClaudeCodeWorkspace.prepare(
            ClaudeCodeConfig(), root, login=ClaudeCodeLocalLogin()
        ) as workspace,
    ):
        repointed = Path(workspace.home, "Library/Keychains")
        repointed.unlink()
        repointed.symlink_to(elsewhere)

    assert _links(workspace.home) == {".claude": None, "Library/Keychains": str(elsewhere)}
    assert elsewhere.is_dir()


@pytest.mark.asyncio
@pytest.mark.parametrize("macos", [True, False])
async def test_a_home_without_a_login_keeps_no_links_of_an_earlier_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    macos: bool,
) -> None:
    if macos:
        _macos(monkeypatch)

    async with _session_root(tmp_path / "state") as root:
        planted = _plant_login_material(root.directory, tmp_path / "outside")
        # what the run itself made in its home is not a link of a login
        own = root.directory / "home" / "Library" / "Preferences"
        own.mkdir(parents=True)
        async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), root) as workspace:
            assert _links(workspace.home) == {".claude": None, "Library/Keychains": None}
            assert own.is_dir()

    for link in planted:
        target = tmp_path / "outside" / link.relative_to(root.directory / "home")
        assert (target / "secret").read_text() == "never copied"


@pytest.mark.asyncio
async def test_a_link_an_earlier_run_left_is_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    claude, keychains = _user_login(tmp_path)

    async with _session_root(tmp_path / "state") as root:
        _plant_login_material(root.directory, tmp_path / "outside")
        async with ClaudeCodeWorkspace.prepare(
            ClaudeCodeConfig(), root, login=ClaudeCodeLocalLogin()
        ) as workspace:
            assert _links(workspace.home) == {
                ".claude": str(claude),
                "Library/Keychains": str(keychains),
            }


@pytest.mark.asyncio
async def test_a_claude_directory_of_the_run_home_is_replaced_by_the_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    claude, _ = _user_login(tmp_path)

    async with _session_root(tmp_path / "state") as root:
        # i.e. made by the sandbox of an earlier run with another credential - the link within
        # it is removed, never followed
        own = root.directory / "home" / ".claude"
        (own / "debug").mkdir(parents=True)
        (own / "user").symlink_to(claude)
        async with ClaudeCodeWorkspace.prepare(
            ClaudeCodeConfig(), root, login=ClaudeCodeLocalLogin()
        ) as workspace:
            assert _links(workspace.home)[".claude"] == str(claude)

    assert sorted(path.name for path in claude.iterdir()) == [".credentials.json"]
    assert not own.exists()


@pytest.mark.asyncio
async def test_a_keychains_directory_where_a_link_belongs_refuses_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    _user_login(tmp_path)

    async with _session_root(tmp_path / "state") as root:
        # only the .claude the sandbox makes is the run's own to replace
        own = root.directory / "home" / "Library" / "Keychains"
        own.mkdir(parents=True)
        (own / "file").write_text("of the run")
        with pytest.raises(ClaudeCodeUnavailable, match="link the login"):
            async with ClaudeCodeWorkspace.prepare(
                ClaudeCodeConfig(), root, login=ClaudeCodeLocalLogin()
            ):
                pass

        assert _links(root.directory / "home")["Library/Keychains"] is None
        assert (own / "file").read_text() == "of the run"
        assert [path.name for path in (root.directory / "home").rglob(".login-*")] == []


@pytest.mark.asyncio
async def test_a_run_cancelled_after_entering_the_workspace_leaves_no_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    _user_login(tmp_path)
    entered = asyncio.Event()

    async def run(root: ClaudeCodeSessionRoot) -> None:
        async with ClaudeCodeWorkspace.prepare(
            ClaudeCodeConfig(), root, login=ClaudeCodeLocalLogin()
        ):
            entered.set()
            await asyncio.Event().wait()

    async with _session_root(tmp_path / "state") as root:
        task = asyncio.create_task(run(root))
        await entered.wait()
        assert _links(root.directory / "home")["Library/Keychains"] is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert _links(root.directory / "home") == {".claude": None, "Library/Keychains": None}


@pytest.mark.asyncio
async def test_the_file_tools_are_denied_the_real_and_the_linked_spellings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    claude, keychains = _user_login(tmp_path)
    config = ClaudeCodeConfig(tools=("Read", "Bash"))

    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(config, None, login=ClaudeCodeLocalLogin()) as workspace,
    ):
        launch = ClaudeCodeLaunch.of(
            config,
            binary="/bin/claude",
            prompt=[],
            workspace=workspace,
            credential=ClaudeCodeLocalLogin(),
        )
        linked = [os.path.join(workspace.home, name) for name in (".claude", "Library/Keychains")]

    filesystem = launch.settings["sandbox"]["filesystem"]
    for path in (str(claude), str(keychains)):
        # the sandbox resolves links, the real paths are what it denies
        assert path in filesystem["denyRead"]
        assert path in filesystem["denyWrite"]
        assert f"Read(/{path}/**)" in launch.denied_tools

    for path in linked:
        assert f"Read(/{path}/**)" in launch.denied_tools
        assert f"Edit(/{path})" in launch.denied_tools
        assert path not in filesystem["denyRead"]

    assert launch.environment[VARIABLE] == ""  # the default item of the keychain


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("macos", "config_directory", "expected"),
    [
        (True, None, ""),
        (False, None, "{home}/.claude"),
        (True, "/a/./b/", "/a/./b/"),
        (False, "/a/./b/", "/a/./b/"),
    ],
)
async def test_the_process_is_pointed_at_the_store_and_gets_nothing_of_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    macos: bool,
    config_directory: str | None,
    expected: str,
) -> None:
    if macos:
        _macos(monkeypatch)

    claude, keychains = _user_login(tmp_path)
    for path in (claude / ".credentials.json", keychains / "login.keychain-db"):
        path.chmod(0)  # nothing of draive reads them

    login = ClaudeCodeLocalLogin(config_directory=config_directory)
    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None, login=login) as workspace,
    ):
        # a run of its own, as of ``claude_code_agent``
        events = [
            event
            async for event in run_process(
                launch_for(
                    write_fake_claude(tmp_path),
                    tmp_path,
                    credential=login,
                    workspace=workspace,
                )
            )
        ]

    assert isinstance(events[-1], ClaudeCodeResult)
    assert not events[-1].failed
    recorded = json.loads((tmp_path / "record.json").read_text())
    assert recorded["environment"][VARIABLE] == expected.format(home=tmp_path / "home")
    assert recorded["environment"]["HOME"] == workspace.home
    assert recorded["environment"]["CLAUDE_CONFIG_DIR"] == workspace.config_directory
    assert recorded["variable"] is None
    assert recorded["key"] is None
    assert recorded["login_links"] == {
        ".claude": str(claude) if macos and config_directory is None else None,
        "Library/Keychains": str(keychains) if macos else None,
    }
    assert VARIABLE not in os.environ


@pytest.mark.asyncio
async def test_no_code_path_opens_a_credential_nor_runs_the_keychain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _macos(monkeypatch)
    claude, keychains = _user_login(tmp_path)
    guarded = (str(claude), str(keychains))
    seen: list[str] = []
    active: list[bool] = [True]

    def audit(event: str, arguments: tuple[Any, ...]) -> None:
        # refused within draive itself - opening or listing them, running `security`
        if not active:
            return  # the hook stays installed for the session, idle once the test ended

        target: str
        match event:
            case "open" | "os.listdir" | "os.scandir":
                target = str(arguments[0])

            case "subprocess.Popen":
                executable, command = arguments[0], arguments[1]
                target = str(executable or (command[0] if isinstance(command, list) else command))

            case _:
                return

        if target.startswith(guarded) or os.path.basename(target) == "security":
            seen.append(f"{event} {target}")
            raise PermissionError(target)

    sys.addaudithook(audit)  # can not be removed
    try:
        # the guard itself
        with pytest.raises(PermissionError):
            (claude / ".credentials.json").read_text()

        with pytest.raises(PermissionError):
            subprocess.run([str(tmp_path / "security")], check=False)

        seen.clear()
        async with ctx.scope(
            "test",
            ClaudeCodeConfig(timeout=30, stop_grace=2, tools=("Read", "Bash")),
            disposables=(
                ClaudeCode(binary=write_fake_claude(tmp_path), credential=ClaudeCodeLocalLogin()),
            ),
        ):
            chunks = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]

    finally:
        active.clear()

    assert seen == []
    assert any(isinstance(chunk, TextContent) for chunk in chunks)


def test_a_workspace_has_to_be_prepared_with_a_login_for_a_login(tmp_path: Path) -> None:
    login = ClaudeCodeLocalLogin(config_directory="/login")
    prepared = WORKSPACE.updating(login=login_store(login))

    for workspace, credential in [
        (WORKSPACE, login),  # the process would find no login
        (prepared, ClaudeCodeApiKey(value=SECRET)),  # the home would link a login
        (prepared, Missing),
    ]:
        with pytest.raises(ClaudeCodeUnavailable, match="prepared with a local login"):
            ClaudeCodeLaunch.of(
                ClaudeCodeConfig(),
                binary="/bin/claude",
                prompt=[],
                workspace=workspace,
                credential=credential,
            )

    assert (
        ClaudeCodeLaunch.of(
            ClaudeCodeConfig(),
            binary="/bin/claude",
            prompt=[],
            workspace=prepared,
            credential=login,
        ).environment[VARIABLE]
        == "/login"
    )


@pytest.mark.parametrize("keychain", [True, False])
def test_the_store_the_workspace_was_prepared_with_is_the_only_one(
    monkeypatch: pytest.MonkeyPatch,
    keychain: bool,
) -> None:
    # the environment changing after the preparation changes nothing of the run, on either platform
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: keychain)

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/prepared")
    prepared = WORKSPACE.updating(login=login_store(ClaudeCodeLocalLogin()))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/changed")

    launch = ClaudeCodeLaunch.of(
        ClaudeCodeConfig(tools=("Read", "Bash")),
        binary="/bin/claude",
        prompt=[],
        workspace=prepared,
        credential=ClaudeCodeLocalLogin(),
    )

    assert launch.environment[VARIABLE] == "/prepared"
    assert "/prepared" in launch.settings["sandbox"]["filesystem"]["denyRead"]
    assert not any("/changed" in rule for rule in launch.denied_tools)


@pytest.mark.asyncio
async def test_entering_the_scope_reads_nothing_of_the_login(tmp_path: Path) -> None:
    # a missing login fails the first run, as Claude Code reports it
    async with ctx.scope(
        "test",
        disposables=(
            ClaudeCode(
                binary=write_fake_claude(tmp_path),
                credential=ClaudeCodeLocalLogin(config_directory=str(tmp_path / "missing")),
            ),
        ),
    ):
        pass


async def _login_run(
    tmp_path: Path,
    credential: ClaudeCodeLocalLogin | ClaudeCodeApiKey,
    reported: str,
) -> list[ClaudeCodeEvent]:
    login = credential if isinstance(credential, ClaudeCodeLocalLogin) else None
    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None, login=login) as workspace,
    ):
        return [
            event
            async for event in run_process(
                launch_for(
                    write_fake_claude(tmp_path),
                    tmp_path,
                    "login",
                    credential=credential,
                    workspace=workspace,
                    env={"FAKE_CLAUDE_LOGIN": reported},
                )
            )
        ]


@pytest.mark.asyncio
async def test_a_login_claude_code_reports_unusable_fails_the_run(tmp_path: Path) -> None:
    with pytest.raises(ClaudeCodeLoginUnusable) as raised:
        await _login_run(tmp_path, ClaudeCodeLocalLogin(), "synthetic,failed")

    assert raised.value.reason == "Claude Code reported: Not logged in · Please run /login "


def test_an_unusable_login_is_reported_bounded_and_redacted() -> None:
    secret = "otel-header-secret"
    reported = WireAssistant(
        type="assistant",
        message=WireAssistantContent(
            content=(WireText(type="text", text=f"{secret} {'x' * 1000}"),)
        ),
        error="authentication_failed",
    )
    empty = reported.updating(message=WireAssistantContent())

    failure = _login_failure(reported, (secret,))

    assert secret not in failure
    assert failure.startswith("*** xxx")
    assert len(failure) == 300
    assert _login_failure(empty, (secret,)) == "the login could not be used, with no description"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credential", "reported", "failed"),
    [
        (ClaudeCodeApiKey(value=SECRET), "synthetic,failed", True),  # not a login
        (ClaudeCodeLocalLogin(), "failed", True),  # the result alone tells nothing of the login
        (ClaudeCodeLocalLogin(), "synthetic", False),  # the run did not fail
        (ClaudeCodeLocalLogin(), "subagent,failed", True),  # the login of a subagent only
    ],
)
async def test_other_failures_are_reported_by_the_result(
    tmp_path: Path,
    credential: ClaudeCodeLocalLogin | ClaudeCodeApiKey,
    reported: str,
    failed: bool,
) -> None:
    events = await _login_run(tmp_path, credential, reported)

    result = events[-1]
    assert isinstance(result, ClaudeCodeResult)
    assert result.failed is failed
    assert SECRET not in json.dumps(result.to_basic_object())


@pytest.mark.asyncio
async def test_an_agent_with_an_unusable_login_fails_with_it(tmp_path: Path) -> None:
    config = ClaudeCodeConfig(
        timeout=30,
        stop_grace=2,
        env={"FAKE_CLAUDE_SCENARIO": "login", "FAKE_CLAUDE_LOGIN": "synthetic,failed"},
    )
    async with ctx.scope(
        "test",
        config,
        disposables=(
            ClaudeCode(binary=write_fake_claude(tmp_path), credential=ClaudeCodeLocalLogin()),
        ),
    ):
        with pytest.raises(ClaudeCodeLoginUnusable, match="Not logged in"):
            _ = [chunk async for chunk in claude_code_agent("coder").call(input="hello")]


@pytest.mark.asyncio
async def test_a_fork_copies_what_the_run_made_in_place_of_the_links(tmp_path: Path) -> None:
    state = tmp_path / "state"
    thread, source = await _stored(state)
    own = source.directory / "home" / ".claude"
    own.mkdir(parents=True)
    (own / "debug").write_text("of the run")
    sessions = ClaudeCodeSessions(state_directory=str(state))
    into = uuid4()

    await sessions.fork(AGENT, thread, into=into)

    copied = sessions.root(AGENT, into).directory / "home" / ".claude" / "debug"
    assert copied.read_text() == "of the run"
