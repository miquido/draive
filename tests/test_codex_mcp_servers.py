import tomllib
from pathlib import Path
from typing import Any

import pytest
from haiway import SubprocessMarker, ValidationError, ctx

from draive.codex import (
    Codex,
    CodexApiKey,
    CodexConfig,
    CodexEnded,
    CodexHTTPMCPServer,
    CodexStdioMCPServer,
    codex_agent,
)
from draive.utils import ProcessingEvent
from tests._codex_agent_cli import write_fake_agent_codex
from tests.test_codex_runtime_lifecycle import _config, _events, _run  # pyright: ignore[reportPrivateUsage]


def test_stdio_server_maps_to_native_keys() -> None:
    config = CodexConfig(
        mcp_servers={
            "files": CodexStdioMCPServer(
                command="python",
                arguments=("-m", "server"),
                environment={"MODE": "x"},
                directory="/tmp",
                startup_timeout=5,
                tool_timeout=1.5,
                enabled_tools=("a",),
                disabled_tools=("b",),
            ),
            "plain": CodexStdioMCPServer(command="tool"),
        }
    )
    assert config.options()["mcp_servers"] == {
        "files": {
            "command": "python",
            "args": ["-m", "server"],
            "env": {"MODE": "x"},
            "cwd": "/tmp",
            "startup_timeout_sec": 5,
            "tool_timeout_sec": 1.5,
            "enabled_tools": ["a"],
            "disabled_tools": ["b"],
        },
        "plain": {"command": "tool"},
    }
    assert config.native_options().secrets == {}


def test_http_server_references_token_variable_per_server() -> None:
    config = CodexConfig(
        mcp_servers={
            "open": CodexHTTPMCPServer(url="https://open.example/mcp", headers={"X-A": "1"}),
            "first": CodexHTTPMCPServer(url="http://first.example/mcp", bearer_token="tok-1"),
            "second": CodexHTTPMCPServer(url="https://second.example", bearer_token="tok-2"),
        }
    )
    assert config.options()["mcp_servers"] == {
        "open": {"url": "https://open.example/mcp", "http_headers": {"X-A": "1"}},
        "first": {"url": "http://first.example/mcp", "bearer_token_env_var": "DRAIVE_MCP_1_TOKEN"},
        "second": {
            "url": "https://second.example",
            "bearer_token_env_var": "DRAIVE_MCP_2_TOKEN",
        },
    }
    assert config.native_options().secrets == {
        "DRAIVE_MCP_1_TOKEN": "tok-1",
        "DRAIVE_MCP_2_TOKEN": "tok-2",
    }


def test_stdio_secrets_are_allowed_variables_of_the_server_without_their_values() -> None:
    config = CodexConfig(
        mcp_servers={
            "remote": CodexHTTPMCPServer(url="https://x.example/mcp", bearer_token="tok-1"),
            "local": CodexStdioMCPServer(
                command="srv", environment={"MODE": "x"}, secrets={"API_KEY": "key-1", "B": "b-1"}
            ),
            "plain": CodexStdioMCPServer(command="srv"),
        }
    )
    native = config.native_options()
    assert native.settings["mcp_servers"] == {
        "remote": {"url": "https://x.example/mcp", "bearer_token_env_var": "DRAIVE_MCP_0_TOKEN"},
        "local": {
            "command": "srv",
            "env": {"MODE": "x"},
            "env_vars": ["DRAIVE_MCP_1_API_KEY", "DRAIVE_MCP_1_B"],
        },
        "plain": {"command": "srv"},
    }
    assert native.secrets == {
        "DRAIVE_MCP_0_TOKEN": "tok-1",
        "DRAIVE_MCP_1_API_KEY": "key-1",
        "DRAIVE_MCP_1_B": "b-1",
    }
    assert config.options() == native.settings
    assert not any(value in str(native.settings) for value in native.secrets.values())


def test_stdio_secrets_are_not_in_representations() -> None:
    server = CodexStdioMCPServer(command="srv", secrets={"API_KEY": "very-secret-key"})
    assert "very-secret-key" not in repr(server)
    assert "very-secret-key" not in str(CodexConfig(mcp_servers={"x": server}))


@pytest.mark.parametrize("secrets", [{"": "x"}, {"A-B": "x"}, {"1A": "x"}, {"A B": "x"}, {"A": ""}])
def test_invalid_stdio_secrets_are_rejected(secrets: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        CodexStdioMCPServer(command="srv", secrets=secrets)


@pytest.mark.parametrize(
    "name", ["Authorization", "authorization", "AUTHORIZATION", " Authorization"]
)
def test_authorization_header_is_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        CodexHTTPMCPServer(url="https://x.example", headers={name: "Bearer x"})


def test_bearer_token_is_not_in_representations() -> None:
    server = CodexHTTPMCPServer(url="https://x.example", bearer_token="very-secret-token")
    assert "very-secret-token" not in repr(server)
    assert "very-secret-token" not in str(CodexConfig(mcp_servers={"x": server}))


@pytest.mark.parametrize("name", ["", "a b", "a.b", "a/b", "ä", "a\n"])
def test_invalid_server_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(mcp_servers={name: CodexStdioMCPServer(command="x")})


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "ftp://x.example", "x.example/mcp", "https://", "http://x:99999", ""],
)
def test_invalid_urls_are_rejected(url: str) -> None:
    with pytest.raises(ValidationError):
        CodexHTTPMCPServer(url=url)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_timeouts_must_be_finite_and_positive(value: float) -> None:
    with pytest.raises(ValidationError):
        CodexStdioMCPServer(command="x", startup_timeout=value)
    with pytest.raises(ValidationError):
        CodexHTTPMCPServer(url="https://x.example", tool_timeout=value)


def test_other_invalid_server_values_are_rejected() -> None:
    with pytest.raises(ValidationError):
        CodexStdioMCPServer(command=" ")
    with pytest.raises(ValidationError):
        CodexStdioMCPServer(command="x", directory="relative")
    with pytest.raises(ValidationError):
        CodexStdioMCPServer(command="x", enabled_tools=(" ",))
    with pytest.raises(ValidationError):
        CodexHTTPMCPServer(url="https://x.example", bearer_token=" ")


@pytest.mark.parametrize("key", ["mcp_servers", "mcp_servers.one", "mcp_servers.one.command"])
def test_raw_settings_cannot_define_mcp_servers(key: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(settings={key: {}})


def test_token_variable_prefix_is_reserved() -> None:
    with pytest.raises(ValidationError):
        CodexConfig(environment={"DRAIVE_MCP_0_TOKEN": "x"})


@pytest.mark.asyncio
async def test_staged_config_and_environment_carry_servers_without_the_token(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path).updating(
        mcp_servers={
            "remote": CodexHTTPMCPServer(url="https://x.example/mcp", bearer_token="tok-secret"),
            "local": CodexStdioMCPServer(command="srv", arguments=("--flag",)),
        }
    )
    await _run(tmp_path, config)
    entry = _events(tmp_path)[0]
    assert tomllib.loads(entry["config"])["mcp_servers"] == {
        "remote": {"url": "https://x.example/mcp", "bearer_token_env_var": "DRAIVE_MCP_0_TOKEN"},
        "local": {"command": "srv", "args": ["--flag"]},
    }
    assert "tok-secret" not in entry["config"]
    assert entry["mcp_environment"] == {"DRAIVE_MCP_0_TOKEN": "tok-secret"}


@pytest.mark.asyncio
async def test_stdio_secrets_reach_the_app_server_environment_only(tmp_path: Path) -> None:
    config = _config(tmp_path).updating(
        mcp_servers={"local": CodexStdioMCPServer(command="srv", secrets={"API_KEY": "key-secret"})}
    )
    await _run(tmp_path, config)
    entry = _events(tmp_path)[0]
    assert tomllib.loads(entry["config"])["mcp_servers"] == {
        "local": {"command": "srv", "env_vars": ["DRAIVE_MCP_0_API_KEY"]}
    }
    assert "key-secret" not in entry["config"]
    assert entry["mcp_environment"] == {"DRAIVE_MCP_0_API_KEY": "key-secret"}


@pytest.mark.asyncio
async def test_failed_server_events_do_not_carry_secrets(tmp_path: Path) -> None:
    config = _config(tmp_path, "mcp_failed_leak").updating(
        mcp_servers={
            "r": CodexHTTPMCPServer(url="https://x.example", bearer_token="tok-secret"),
        }
    )
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        chunks = [c async for c in codex_agent("mcp", config=config).call(input="hi")]
    failed = [c for c in chunks if isinstance(c, ProcessingEvent) and c.event == "codex.mcp_server"]
    assert [dict(event.meta) for event in failed] == [
        {"name": "r", "status": "failed", "error": "refused ***", "failure_reason": "bad ***"}
    ]


@pytest.mark.asyncio
async def test_stdio_secret_is_redacted_from_error_output(tmp_path: Path) -> None:
    config = _config(tmp_path, "mcp_leak").updating(
        mcp_servers={"r": CodexStdioMCPServer(command="srv", secrets={"K": "key-secret"})}
    )
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexEnded) as raised:
            _: list[Any] = [c async for c in codex_agent("mcp", config=config).call(input="hi")]
    assert raised.value.stderr
    assert "key-secret" not in raised.value.stderr


_MANAGED = ("TMPPREFIX", "TMPDIR", "HOME", *SubprocessMarker.fresh().environment)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "expected"),
    [
        (None, {"inherit": "none", "exclude": ["DRAIVE_MCP_*"]}),
        ({"inherit": "all"}, {"inherit": "all", "exclude": ["DRAIVE_MCP_*"]}),
        ({"exclude": ["A_*"]}, {"exclude": ["A_*", "DRAIVE_MCP_*"]}),
        (
            {"include_only": ["B"], "exclude": ["A_*"]},
            {"include_only": ["B", *_MANAGED], "exclude": ["A_*", "DRAIVE_MCP_*"]},
        ),
        (
            {"include_only": [], "exclude": ["A_*"]},
            {"include_only": [], "exclude": ["A_*", "DRAIVE_MCP_*"]},
        ),
        (
            {"include_only": ["HOME", "B"]},
            {
                "include_only": [
                    "HOME",
                    "B",
                    *(name for name in _MANAGED if name != "HOME"),
                ],
                "exclude": ["DRAIVE_MCP_*"],
            },
        ),
        (
            {"filters": {"A_*": "exclude", "B": "include"}},
            {
                "filters": {
                    "A_*": "exclude",
                    "B": "include",
                    "DRAIVE_MCP_*": "exclude",
                    **dict.fromkeys(_MANAGED, "include"),
                }
            },
        ),
        (
            {"filters": {"home": "exclude", "tmpdir": "include", "B": "include"}},
            {
                "filters": {
                    "B": "include",
                    "DRAIVE_MCP_*": "exclude",
                    **dict.fromkeys(_MANAGED, "include"),
                }
            },
        ),
        (
            {"filters": {"A_*": "exclude", "home": "exclude"}},
            {"filters": {"A_*": "exclude", "home": "exclude", "DRAIVE_MCP_*": "exclude"}},
        ),
    ],
)
async def test_command_environment_always_excludes_the_secrets(
    tmp_path: Path, policy: Any, expected: dict[str, Any]
) -> None:
    config = _config(tmp_path).updating(
        settings={} if policy is None else {"shell_environment_policy": policy}
    )
    await _run(tmp_path, config)
    events = _events(tmp_path)
    staged = tomllib.loads(events[0]["config"])["shell_environment_policy"]
    started = next(e["params"] for e in events if e.get("method") == "thread/start")
    for policy_seen in (staged, started["config"]["shell_environment_policy"]):
        assert {k: v for k, v in policy_seen.items() if k != "set"} == expected
    # the thread overrides and the staged file carry the same policy
    assert started["config"]["shell_environment_policy"] == staged


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "policy",
    [
        {"exclude": "A"},
        {"exclude": 1},
        {"filters": ["A"]},
        {"include_only": "A"},
        {"include_only": 1},
    ],
)
async def test_malformed_command_environment_exclusions_are_rejected(
    tmp_path: Path, policy: Any
) -> None:
    config = _config(tmp_path).updating(settings={"shell_environment_policy": policy})
    with pytest.raises(ValueError, match="shell_environment_policy"):
        await _run(tmp_path, config)


@pytest.mark.asyncio
async def test_token_is_redacted_from_error_output(tmp_path: Path) -> None:
    config = _config(tmp_path, "mcp_leak").updating(
        mcp_servers={"r": CodexHTTPMCPServer(url="https://x.example", bearer_token="tok-secret")}
    )
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexEnded) as raised:
            _: list[Any] = [c async for c in codex_agent("mcp", config=config).call(input="hi")]
    assert raised.value.stderr
    assert "tok-secret" not in raised.value.stderr
