"""The command line of Claude Code carries no variable-length data, whatever the configuration.

Everything which grows with the configuration - rules, settings, instructions, subagents,
connection details - reaches the process within its initialize request. A process can be started
with a limited argument list only: Linux limits every single argument and environment string.
"""

import json
import os
import pwd
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import patch

import pytest
from haiway import Missing

from draive.claude import ClaudeCodeConfig, ClaudeCodeSandbox
from draive.claude.launch import (
    ClaudeCodeLaunch,
    _prepare_arguments,  # pyright: ignore[reportPrivateUsage]
    _prepare_environment,  # pyright: ignore[reportPrivateUsage]
)
from draive.claude.workspace import ClaudeCodeWorkspace
from tests._claude_cli import launch_at

# MAX_ARG_STRLEN of Linux: a single argument or `NAME=value` string of the environment can not be
# longer than this many bytes, the terminating NUL included
MAX_ARG_STRLEN = 131072

# The only flags the command line may carry. Everything else - permission rules, settings, MCP
# servers, subagents, instructions - has a field of the initialize request. Tighten it when a flag
# turns out to have one as well.
ALLOWED_FLAGS = frozenset(
    {
        "-p",
        "--input-format",
        "--output-format",
        "--setting-sources",
        "--await-initialize",  # the denied tools are sent as the first message of the input
        "--initialize-fields=settings,disallowedTools,additionalDirectories",
        "--strict-mcp-config",
        "--no-chrome",
        "--permission-prompt-tool",
        "--model",
        "--tools",
        "--disable-slash-commands",
        "--session-id",
        "--resume",
        "--no-session-persistence",
        "--system-prompt-snapshot",
        "--max-turns",
        "--max-budget-usd",
        "--include-partial-messages",
    }
)


class Scenario(NamedTuple):
    config: ClaudeCodeConfig
    workspace: ClaudeCodeWorkspace
    instructions: str = ""


type Build = Callable[[int, Path], Scenario]


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unknown(_: int) -> Any:
        raise KeyError("no entry")

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(pwd, "getpwuid", unknown)
    # the sandbox tools of Linux, bubblewrap and socat, are not needed to measure a launch
    monkeypatch.setattr(shutil, "which", _found)


def _found(tool: str, mode: int = 0, path: str | None = None) -> str:
    return f"/usr/bin/{tool}"


def _name(level: int, length: int, index: int = 0) -> str:
    return f"level-{level:02d}-{'a' * length}-{index:03d}"


def _deep_path(root: Path, depth: int, length: int, index: int) -> str:
    # the paths of different indexes share all levels but the second one
    varying = min(2, depth)
    return str(
        root.joinpath(
            *(
                _name(level, length, index if level == varying else 0)
                for level in range(1, depth + 1)
            )
        )
    )


def _workspace(base: Path) -> ClaudeCodeWorkspace:
    runs = base / "home" / "state" / "runs"
    root = runs / "run-0a3b6f2e"
    return ClaudeCodeWorkspace(
        runs=str(runs),
        root=str(root),
        directory=str(root / "workspace"),
        launch=launch_at(str(root / "launch")),
    )


def _deep_home(depth: int, length: int) -> Build:
    # allowed paths `depth` levels deep within the home, which is hidden as a whole
    def build(scale: int, base: Path) -> Scenario:
        return Scenario(
            ClaudeCodeConfig(
                tools=("Read", "Edit", "Bash"),
                setting_sources=("project",),
                sandbox=ClaudeCodeSandbox(
                    allowed_reads=tuple(
                        _deep_path(base / "home", depth, length, index) for index in range(scale)
                    )
                ),
            ),
            _workspace(base),
        )

    return build


def _additional_directories(scale: int, base: Path) -> Scenario:
    return Scenario(
        ClaudeCodeConfig(
            tools=("Read", "Edit"),
            additional_directories=tuple(
                _deep_path(base / "extra", 6, 30, index) for index in range(scale)
            ),
        ),
        _workspace(base),
    )


def _plugin_directories(scale: int, base: Path) -> Scenario:
    return Scenario(
        ClaudeCodeConfig(
            tools=("Read",),
            plugin_directories=tuple(
                _deep_path(base / "plugins", 6, 30, index) for index in range(scale)
            ),
        ),
        _workspace(base),
    )


def _permission_tools(scale: int, base: Path) -> Scenario:
    return Scenario(
        ClaudeCodeConfig(
            tools=("Read", "Bash"),
            allowed_tools=tuple(f"Bash(allowed-{index}:*)" for index in range(scale)),
            disallowed_tools=tuple(f"Bash(denied-{index}:*)" for index in range(scale)),
        ),
        _workspace(base),
    )


def _mcp_servers(scale: int, base: Path) -> Scenario:
    return Scenario(
        ClaudeCodeConfig(
            mcp_servers={
                f"server-{index}": {
                    "type": "http",
                    "url": f"https://example.invalid/{index}",
                    "headers": {"Authorization": "x" * 2000},
                }
                for index in range(scale)
            }
        ),
        _workspace(base),
    )


def _instructions_and_subagents(scale: int, base: Path) -> Scenario:
    return Scenario(
        ClaudeCodeConfig(
            subagents={
                f"agent-{index}": {"description": "describes", "prompt": "p" * 5000}
                for index in range(scale)
            }
        ),
        _workspace(base),
        instructions="i" * 2000 * scale,
    )


def _settings(scale: int, base: Path) -> Scenario:
    return Scenario(
        ClaudeCodeConfig(
            tools=("Bash",),
            settings={
                "claudeMdExcludes": [f"/excluded/{index}/CLAUDE.md" for index in range(scale)],
                "permissions": {
                    "allow": [f"Bash(allowed-{index}:*)" for index in range(scale)],
                    "deny": [f"Bash(denied-{index}:*)" for index in range(scale)],
                },
                "sandbox": {
                    "filesystem": {
                        "denyRead": [f"/hidden/{index}/{'d' * 40}" for index in range(scale)],
                        "allowWrite": [f"/writable/{index}/{'w' * 40}" for index in range(scale)],
                    }
                },
                "custom": {f"key-{index}": "v" * 100 for index in range(scale)},
            },
        ),
        _workspace(base),
    )


def _output_schema(scale: int, base: Path) -> Scenario:
    # a schema far beyond the limit of a single argument, `scale` is only the switch
    size = 2 * MAX_ARG_STRLEN if scale > 1 else 10
    return Scenario(
        ClaudeCodeConfig(output_schema={"type": "object", "description": "x" * size}),
        _workspace(base),
    )


STRESS: Sequence[Any] = (
    pytest.param(_deep_home(depth=3, length=16), 12, id="deep-home-3-levels-16-chars"),
    pytest.param(_deep_home(depth=6, length=32), 12, id="deep-home-6-levels-32-chars"),
    pytest.param(_deep_home(depth=10, length=64), 12, id="deep-home-10-levels-64-chars"),
    pytest.param(_additional_directories, 200, id="additional-directories"),
    pytest.param(_plugin_directories, 200, id="plugin-directories"),
    pytest.param(_permission_tools, 20_000, id="allowed-and-disallowed-tools"),
    pytest.param(_mcp_servers, 200, id="mcp-servers-with-large-headers"),
    pytest.param(_instructions_and_subagents, 100, id="instructions-and-subagents"),
    pytest.param(_settings, 5_000, id="large-settings"),
    pytest.param(_output_schema, 2, id="large-output-schema"),
)


def _arguments(scenario: Scenario) -> Sequence[str]:
    return _prepare_arguments(scenario.config)


def _launch(scenario: Scenario) -> ClaudeCodeLaunch:
    return ClaudeCodeLaunch.of(
        scenario.config,
        binary="/bin/claude",
        prompt=[],
        workspace=scenario.workspace,
        instructions=scenario.instructions,
    )


def _environment(scenario: Scenario) -> Mapping[str, str]:
    with patch.dict(os.environ, {}, clear=True):
        return _prepare_environment(scenario.config, workspace=scenario.workspace)


def _flags(arguments: Sequence[str]) -> set[str]:
    return {argument for argument in arguments if argument.startswith("-")}


@pytest.mark.parametrize(("build", "scale"), STRESS)
def test_the_command_line_does_not_grow_with_the_configuration(
    build: Build,
    scale: int,
    tmp_path: Path,
) -> None:
    small = build(1, tmp_path)
    large = build(scale, tmp_path)

    small_arguments = _arguments(small)
    large_arguments = _arguments(large)

    # nothing but the allowed flags, and none of them carries inline data
    assert _flags(large_arguments) <= ALLOWED_FLAGS
    assert not any(argument.startswith(("{", "[")) for argument in large_arguments)
    # exactly the same command line, plugins and the schema are sent with the initialization
    assert list(large_arguments) == list(small_arguments)
    for absent in ("--add-dir", "--plugin-dir", "--json-schema"):
        assert absent not in large_arguments
    assert _environment(large) == _environment(small)
    # what does not fit the command line is sent with the initialization of the process
    request = _launch(large).initialize_request()
    plugins: Any = request.get("plugins", [])
    assert [plugin["path"] for plugin in plugins] == list(large.config.plugin_directories)
    assert request.get("jsonSchema", Missing) == large.config.output_schema
    # the limits of Linux are the last line of defence
    for argument in large_arguments:
        assert len(argument.encode()) + 1 <= MAX_ARG_STRLEN
    for name, value in _environment(large).items():
        assert len(f"{name}={value}".encode()) + 1 <= MAX_ARG_STRLEN


SENTINELS = {
    "settings": "sentinel-settings-4f1c",
    "settings-allow": "sentinel-settings-allow-4f1c",
    "settings-deny": "sentinel-settings-deny-4f1c",
    "settings-exclude": "sentinel-settings-exclude-4f1c",
    "sandbox": "sentinel-sandbox-4f1c",
    "allowed-tool": "sentinel-allowed-tool-4f1c",
    "disallowed-tool": "sentinel-disallowed-tool-4f1c",
    "instructions": "sentinel-instructions-4f1c",
    "subagent": "sentinel-subagent-4f1c",
    "mcp-header": "sentinel-mcp-header-4f1c",
    "mcp-url": "sentinel-mcp-url-4f1c",
    "allowed-read": "sentinel-allowed-read-4f1c",
}


def test_content_of_the_configuration_never_appears_on_the_command_line(tmp_path: Path) -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"),
        allowed_tools=(f"Bash({SENTINELS['allowed-tool']}:*)",),
        disallowed_tools=(f"Bash({SENTINELS['disallowed-tool']}:*)",),
        subagents={"helper": {"description": "helps", "prompt": SENTINELS["subagent"]}},
        mcp_servers={
            "remote": {
                "type": "http",
                "url": f"https://example.invalid/{SENTINELS['mcp-url']}",
                "headers": {"X-Key": SENTINELS["mcp-header"]},
            }
        },
        sandbox=ClaudeCodeSandbox(allowed_reads=(str(tmp_path / SENTINELS["allowed-read"]),)),
        settings={
            "custom": SENTINELS["settings"],
            "claudeMdExcludes": [SENTINELS["settings-exclude"]],
            "permissions": {
                "allow": [f"Bash({SENTINELS['settings-allow']}:*)"],
                "deny": [f"Bash({SENTINELS['settings-deny']}:*)"],
            },
            "sandbox": {"filesystem": {"denyRead": [f"/{SENTINELS['sandbox']}"]}},
        },
    )
    workspace = _workspace(tmp_path)
    launch = ClaudeCodeLaunch.of(
        config,
        binary="/bin/claude",
        prompt=[],
        workspace=workspace,
        instructions=SENTINELS["instructions"],
    )
    arguments = launch.arguments
    request = json.dumps(launch.initialize_request())
    with patch.dict(os.environ, {}, clear=True):
        environment = _prepare_environment(config, workspace=workspace)

    for kind, marker in SENTINELS.items():
        assert not any(marker in argument for argument in arguments), kind
        assert not any(marker in value for value in environment.values()), kind
        # a control - the content is not lost, it is in the initialize request
        assert marker in request, kind
