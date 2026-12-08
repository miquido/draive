"""Settings, MCP servers, subagents and instructions reach the process through private files."""

import asyncio
import json
import shutil
import subprocess
from os.path import dirname, join
from pathlib import Path
from typing import Any, Literal

import pytest

from draive.claude import (
    ClaudeCodeAccountConnectors,
    ClaudeCodeConfig,
    ClaudeCodeConnectorsAt,
    ClaudeCodeEnded,
    ClaudeCodeNoSandbox,
    ClaudeCodeSandbox,
    ClaudeCodeText,
)
from draive.claude.process import run_process
from tests._claude_cli import (
    FILES,
    WORKSPACE,
    alive,
    launch_files,
    launch_for,
    prepare_arguments,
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
def test_every_file_argument_is_a_path_within_the_launch_directory(
    system_prompt: Literal["append", "replace"],
) -> None:
    config = _full_config().updating(system_prompt=system_prompt)
    arguments = prepare_arguments(config, instructions="rules")
    files = launch_files(config, instructions="rules")
    instructions_flag = (
        "--system-prompt-file" if system_prompt == "replace" else "--append-system-prompt-file"
    )
    names = {
        "--settings": "settings.json",
        "--mcp-config": "mcp.json",
        "--agents": "agents.json",
        instructions_flag: "instructions.md",
    }

    for flag, name in names.items():
        value = arguments[arguments.index(flag) + 1]
        assert value == join(FILES, name), flag  # a path, never inline JSON or text
        assert dirname(value) == WORKSPACE.launch_directory
    # nothing is carried which no argument points to, and the other way around
    assert set(files) == set(names.values())


def test_files_not_needed_are_neither_carried_nor_referenced() -> None:
    config = ClaudeCodeConfig()
    arguments = prepare_arguments(config)

    assert set(launch_files(config)) == {"settings.json"}
    for flag in ("--mcp-config", "--agents", "--append-system-prompt-file", "--system-prompt-file"):
        assert flag not in arguments


@pytest.mark.asyncio
async def test_the_run_writes_exactly_the_prepared_files_before_the_process_starts(
    tmp_path: Path,
) -> None:
    launch = launch_for(
        write_fake_claude(tmp_path),
        tmp_path,
        instructions="rules of sentinel-instructions",
        subagents=_SUBAGENTS,
        mcp_servers=_SERVERS,
        settings={"custom": {"nested": ["a", 1]}},
    )

    _ = [event async for event in run_process(launch)]

    recorded = json.loads((tmp_path / "record.json").read_text())
    files = recorded["files"]  # what the process found when it started
    assert set(files) == {
        "--settings",
        "--mcp-config",
        "--agents",
        "--append-system-prompt-file",
    }
    for flag, name in (
        ("--settings", "settings.json"),
        ("--mcp-config", "mcp.json"),
        ("--agents", "agents.json"),
        ("--append-system-prompt-file", "instructions.md"),
    ):
        assert files[flag]["path"] == join(launch.workspace.launch_directory, name)
        assert files[flag]["content"] == launch.files[name]
        assert files[flag]["mode"] == "0o600"  # readable by its owner only
    assert recorded["directory_mode"] == "0o700"
    assert not Path(launch.workspace.launch_directory).exists()  # removed after the run


@pytest.mark.asyncio
async def test_the_files_are_removed_after_a_failed_run(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "noresult", mcp_servers=_SERVERS)

    with pytest.raises(ClaudeCodeEnded):
        _ = [event async for event in run_process(launch)]

    assert (tmp_path / "record.json").exists()  # it started, so the files were there
    assert not Path(launch.workspace.launch_directory).exists()


@pytest.mark.asyncio
async def test_the_files_are_removed_after_a_cancelled_run(tmp_path: Path) -> None:
    launch = launch_for(write_fake_claude(tmp_path), tmp_path, "hang", mcp_servers=_SERVERS)
    reading = asyncio.Event()

    async def consume() -> None:
        async for event in run_process(launch):
            if isinstance(event, ClaudeCodeText):
                assert (Path(launch.workspace.launch_directory) / "settings.json").exists()
                reading.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(reading.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not Path(launch.workspace.launch_directory).exists()
    child = int((tmp_path / "child.pid").read_text().split()[0])
    for _ in range(100):
        if not alive(child):
            break

        await asyncio.sleep(0.05)
    assert not alive(child)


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
    }
    if sandboxed:
        environment["SANDBOX_RUNTIME"] = "1"

    result = subprocess.run(
        [
            executable,
            "-c",
            script
            + 'printf "%s\\n" "${INHERITED_SECRET-unset}" "${SHARED_VALUE-unset}" '
            + '"${CLAUDE_CODE_MESSAGING_TOKEN-unset}" "${CLAUDE_CONFIG_DIR-unset}" "$HOME"',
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
        WORKSPACE.shell_home if sandboxed else "/original-home",
    ]


def test_inherited_variable_names_are_in_the_shell_environment() -> None:
    config = ClaudeCodeConfig(tools=("Bash",), inherit_env=("INHERITED_SECRET",))

    assert "unset -- INHERITED_SECRET " in launch_files(config)["shell-environment.sh"]
