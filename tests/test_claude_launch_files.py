"""Only the shell environment reaches the process through a private file."""

import asyncio
import json
import shutil
import subprocess
import tempfile
from collections.abc import Generator
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pytest

from draive.claude import (
    ClaudeCodeAccountConnectors,
    ClaudeCodeConfig,
    ClaudeCodeConnectorsAt,
    ClaudeCodeEnded,
    ClaudeCodeNoSandbox,
    ClaudeCodeSandbox,
    ClaudeCodeText,
    ClaudeCodeUnavailable,
)
from draive.claude._storage import ClaudeCodeSessionRoot, private_parent
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.process import run_process
from draive.claude.workspace import ClaudeCodeWorkspace
from tests._claude_cli import (
    FILES,
    WORKSPACE,
    launch_files,
    launch_for,
    settings_of,
    write_fake_claude,
)

_SUBAGENTS = {"helper": {"description": "helps", "prompt": "help with sentinel-agent"}}
_SERVERS = {"remote": {"type": "http", "url": "https://example.invalid/mcp"}}


def _full_config(**settings: Any) -> ClaudeCodeConfig:
    return ClaudeCodeConfig(
        tools=("Read", "Edit"),  # no `Bash`, its shell file is pointed to by the environment
        subagents=_SUBAGENTS,
        mcp_servers=_SERVERS,
        **({"settings": settings} if settings else {}),
    )


@pytest.mark.parametrize("system_prompt", ["append", "replace"])
def test_no_argument_points_to_a_file_of_the_launch(
    system_prompt: Literal["append", "replace"],
) -> None:
    config = _full_config().updating(system_prompt=system_prompt)
    launch = ClaudeCodeLaunch.of(
        config, binary="/bin/claude", prompt=[], workspace=WORKSPACE, instructions="rules"
    )

    assert not any(FILES in argument for argument in launch.arguments)
    assert not any(argument.endswith((".json", ".md")) for argument in launch.arguments)
    assert launch.files == {}  # no `Bash`, no shell environment
    assert set(launch_files(config.updating(tools=("Bash",)))) == {"shell-environment.sh"}


_BASH = ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox())


def _launches() -> list[Path]:
    return list(private_parent().glob("launch-*"))


@pytest.fixture
def own_parent(monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    # never the real parent of the user, the runs of other processes come and go in it
    base = Path(tempfile.mkdtemp(prefix="", dir="/tmp"))
    parent = base / "p"  # short enough for the limit of Claude Code
    monkeypatch.setattr("draive.claude._storage._parent_path", lambda: parent)
    yield parent
    shutil.rmtree(base)


@pytest.mark.asyncio
async def test_the_run_writes_the_prepared_files_before_the_process_starts_and_initializes_it(
    tmp_path: Path,
) -> None:
    async with ClaudeCodeWorkspace.prepare(_BASH, None) as workspace:
        launch = launch_for(
            write_fake_claude(tmp_path),
            tmp_path,
            instructions="rules of sentinel-instructions",
            tools=("Bash",),
            sandbox=ClaudeCodeNoSandbox(),
            subagents=_SUBAGENTS,
            mcp_servers=_SERVERS,
            settings={"custom": {"nested": ["a", 1]}},
            workspace=workspace,
        )

        _ = [event async for event in run_process(launch)]

        # the run leaves its files to the workspace, their only owner
        assert (Path(workspace.launch_directory) / "shell-environment.sh").exists()

    recorded = json.loads((tmp_path / "record.json").read_text())
    files = recorded["files"]  # what the process found when it started
    assert set(files) == {"shell-environment.sh"}
    assert files["shell-environment.sh"]["content"] == launch.files["shell-environment.sh"]
    assert files["shell-environment.sh"]["mode"] == "0o600"  # readable by its owner only
    assert recorded["directory_mode"] == "0o700"
    assert recorded["settings"]["custom"] == {"nested": ["a", 1]}
    assert recorded["settings"]["verbose"] is True
    assert recorded["mcp_servers"] == _SERVERS
    assert recorded["agents"] == _SUBAGENTS
    assert recorded["append_system_prompt"] == "rules of sentinel-instructions"
    assert not Path(launch.workspace.launch_directory).exists()  # removed with the workspace


@pytest.mark.asyncio
@pytest.mark.usefixtures("own_parent")
@pytest.mark.parametrize("ending", ["success", "failure", "closed", "cancelled", "unstarted"])
@pytest.mark.parametrize("with_session", [False, True], ids=("no_session", "session"))
async def test_the_launch_directory_is_removed_with_the_workspace_however_the_run_ends(
    tmp_path: Path,
    ending: str,
    with_session: bool,
) -> None:
    session: ClaudeCodeSessionRoot | None = None
    if with_session:
        session = ClaudeCodeSessionRoot(str(tmp_path / "state"), str(uuid4()))
        session.prepare()

    before = _launches()
    binary = str(tmp_path / "missing") if ending == "unstarted" else write_fake_claude(tmp_path)
    scenario = {"failure": "noresult", "closed": "hang", "cancelled": "hang"}.get(ending, "echo")
    directories: list[Path] = []
    reading = asyncio.Event()

    async def run() -> None:
        async with ClaudeCodeWorkspace.prepare(_BASH, session) as workspace:
            directory = Path(workspace.launch_directory)
            directories.append(directory)
            stream = run_process(
                launch_for(
                    binary,
                    tmp_path,
                    scenario,
                    tools=("Bash",),
                    sandbox=ClaudeCodeNoSandbox(),
                    workspace=workspace,
                )
            )
            try:
                async for event in stream:
                    if isinstance(event, ClaudeCodeText):
                        assert (directory / "shell-environment.sh").exists()
                        reading.set()  # cancelled while it waits for the next event
                        if ending == "closed":
                            break

            finally:
                await stream.aclose()

            # the run is over and its process stopped, the workspace still holds the directory
            assert (directory / "shell-environment.sh").exists()

    task = asyncio.create_task(run())
    match ending:
        case "cancelled":
            await asyncio.wait_for(reading.wait(), timeout=10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        case "failure":
            with pytest.raises(ClaudeCodeEnded):
                await task

        case "unstarted":
            with pytest.raises(ClaudeCodeUnavailable, match="failed to start"):
                await task

        case _:
            await task

    assert len(directories) == 1
    assert not directories[0].exists()
    assert _launches() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("left", ["run", "file", "symlink"])
async def test_a_file_left_in_the_launch_directory_refuses_the_run_and_is_not_followed(
    tmp_path: Path,
    left: str,
) -> None:
    victim = tmp_path / "victim"
    victim.write_text("untouched")
    async with ClaudeCodeWorkspace.prepare(_BASH, None) as workspace:
        existing = Path(workspace.launch_directory) / "shell-environment.sh"
        match left:
            case "run":  # a workspace serves a single run
                launch = launch_for(
                    write_fake_claude(tmp_path),
                    tmp_path,
                    tools=("Bash",),
                    sandbox=ClaudeCodeNoSandbox(),
                    workspace=workspace,
                )
                _ = [event async for event in run_process(launch)]
                (tmp_path / "record.json").unlink()

            case "file":
                existing.write_text("left")

            case _:
                existing.symlink_to(victim)

        with pytest.raises(ClaudeCodeUnavailable, match="files of its launch") as raised:
            _ = [
                event
                async for event in run_process(
                    launch_for(
                        write_fake_claude(tmp_path),
                        tmp_path,
                        tools=("Bash",),
                        sandbox=ClaudeCodeNoSandbox(),
                        workspace=workspace,
                    )
                )
            ]

        assert workspace.launch_directory not in str(raised.value)
        assert raised.value.__cause__ is None
        assert victim.read_text() == "untouched"
        assert not (tmp_path / "record.json").exists()  # nothing was started


def test_settings_are_valid_json_and_keep_everything_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    configured: dict[str, Any] = {
        "custom": {"nested": ["a", {"b": 1}], "flag": True},
        "claudeMdExcludes": ["/repo/vendor/**"],
        "enabledPlugins": {"mine@local": True},
        "deniedMcpServers": [{"serverName": "claude.ai Configured"}],
        "sandbox": {
            "enabled": True,
            "filesystem": {"denyRead": ["/configured/hidden"], "allowWrite": ["/configured/out"]},
            "network": {"allowedDomains": ["example.invalid"]},
        },
        "permissions": {
            "deny": ["Bash(rm:*)"],
            "allow": ["Bash(ls:*)"],
            "ask": ["Bash(git push:*)"],
            "additionalDirectories": ["/configured/extra"],
        },
    }
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"),
        sandbox=ClaudeCodeSandbox(
            denied_reads=("/derived/hidden",), allowed_domains=("derived.test",)
        ),
        connectors=ClaudeCodeAccountConnectors(
            excluded=("Derived",), allowed=ClaudeCodeConnectorsAt(urls=("https://derived.test/*",))
        ),
        settings=configured,
    )
    derived = settings_of(config.updating(settings={}))

    settings = settings_of(config)

    assert settings["custom"] == configured["custom"]  # not derived, kept as configured
    # derived entries first, the configured ones are added and kept
    assert settings["claudeMdExcludes"][:4] == derived["claudeMdExcludes"][:4]
    assert settings["claudeMdExcludes"][-1] == "/repo/vendor/**"
    assert settings["deniedMcpServers"] == [
        {"serverName": "claude.ai Derived"},
        {"serverName": "claude.ai Configured"},
    ]
    assert {"serverUrl": "https://derived.test/*"} in settings["allowedMcpServers"]
    assert settings["enabledPlugins"]["mine@local"] is True
    assert settings["enabledPlugins"]["cc-plugin-diff@builtin"] is False  # built-in ones stay off
    # sandbox keys merge one by one, lists are added to the derived ones
    assert settings["sandbox"]["enabled"] is True
    assert settings["sandbox"]["filesystem"]["denyRead"][0] == "/derived/hidden"
    assert settings["sandbox"]["filesystem"]["denyRead"][-1] == "/configured/hidden"
    assert settings["sandbox"]["filesystem"]["allowWrite"][-1] == "/configured/out"
    assert settings["sandbox"]["network"]["allowedDomains"] == ["derived.test", "example.invalid"]
    permissions = settings["permissions"]
    assert permissions["deny"] == ["Bash(rm:*)"]
    assert permissions["allow"] == ["Read(./**)", "Bash", "Bash(ls:*)"]  # derived first
    for key in ("ask", "additionalDirectories"):
        assert permissions[key] == configured["permissions"][key]
    assert permissions["defaultMode"] == config.permission_mode  # the configuration wins


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize(
    ("sandbox_enabled", "sandboxed"), [(False, False), (True, False), (True, True)]
)
def test_shell_environment_hides_inherited_secrets_and_keeps_explicit_values(
    shell: str,
    sandbox_enabled: bool,
    sandboxed: bool,
) -> None:
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"{shell} is not available")

    config = ClaudeCodeConfig(
        tools=("Bash",),
        sandbox=ClaudeCodeSandbox() if sandbox_enabled else ClaudeCodeNoSandbox(),
        inherit_env=("INHERITED_SECRET", "SHARED_VALUE"),
        env={"SHARED_VALUE": "explicit"},
    )
    script = launch_files(config)["shell-environment.sh"]
    environment = {
        "HOME": "/original-home",
        "INHERITED_SECRET": "secret",
        "SHARED_VALUE": "explicit",
        "CLAUDE_CODE_MESSAGING_TOKEN": "token",
        "CLAUDE_CONFIG_DIR": "/private-config",
        "CLAUDE_SECURESTORAGE_CONFIG_DIR": "/login-store",
    }
    if sandboxed:
        environment["SANDBOX_RUNTIME"] = "1"

    result = subprocess.run(
        [
            executable,
            "-c",
            script
            + 'printf "%s\\n" "${INHERITED_SECRET-unset}" "${SHARED_VALUE-unset}" '
            + '"${CLAUDE_CODE_MESSAGING_TOKEN-unset}" "${CLAUDE_CONFIG_DIR-unset}" '
            + '"${CLAUDE_SECURESTORAGE_CONFIG_DIR-unset}" "$HOME"',
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.splitlines() == [
        "unset",
        "explicit",
        "unset",
        "unset",
        "unset",
        WORKSPACE.shell_home if sandboxed else "/original-home",
    ]


def test_inherited_variable_names_are_in_the_shell_environment() -> None:
    config = ClaudeCodeConfig(tools=("Bash",), inherit_env=("INHERITED_SECRET",))

    assert "unset -- INHERITED_SECRET " in launch_files(config)["shell-environment.sh"]
