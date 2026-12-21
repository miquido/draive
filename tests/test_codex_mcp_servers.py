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
    codex_agent,
)
from draive.utils import ProcessingEvent
from tests._codex_agent_cli import write_fake_agent_codex
from tests.test_codex_runtime_lifecycle import _config, _events, _run  # pyright: ignore[reportPrivateUsage]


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
        CodexConfig(mcp_servers={name: CodexHTTPMCPServer(url="https://x.example")})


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
        CodexHTTPMCPServer(url="https://x.example", startup_timeout=value)
    with pytest.raises(ValidationError):
        CodexHTTPMCPServer(url="https://x.example", tool_timeout=value)


def test_other_invalid_server_values_are_rejected() -> None:
    with pytest.raises(ValidationError):
        CodexHTTPMCPServer(url="https://x.example", enabled_tools=(" ",))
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
            "local": CodexHTTPMCPServer(url="http://localhost:8080/mcp"),
        }
    )
    await _run(tmp_path, config)
    entry = _events(tmp_path)[0]
    assert tomllib.loads(entry["config"])["mcp_servers"] == {
        "remote": {"url": "https://x.example/mcp", "bearer_token_env_var": "DRAIVE_MCP_0_TOKEN"},
        "local": {"url": "http://localhost:8080/mcp"},
    }
    assert "tok-secret" not in entry["config"]
    assert entry["mcp_environment"] == {"DRAIVE_MCP_0_TOKEN": "tok-secret"}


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
async def test_failed_server_events_redact_a_token_containing_the_credential(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, "mcp_failed_leak").updating(
        mcp_servers={"r": CodexHTTPMCPServer(url="https://x.example", bearer_token="dummy-x")},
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
async def test_server_token_containing_the_credential_is_redacted_from_error_output(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, "mcp_leak").updating(
        mcp_servers={"r": CodexHTTPMCPServer(url="https://x.example", bearer_token="dummy-x")}
    )
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="dummy")),
        ),
    ):
        with pytest.raises(CodexEnded) as raised:
            _: list[Any] = [c async for c in codex_agent("mcp", config=config).call(input="hi")]
    assert raised.value.stderr == "***"


@pytest.mark.asyncio
async def test_server_token_is_redacted_from_error_output(tmp_path: Path) -> None:
    config = _config(tmp_path, "mcp_leak").updating(
        mcp_servers={"r": CodexHTTPMCPServer(url="https://x.example", bearer_token="key-secret")}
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
