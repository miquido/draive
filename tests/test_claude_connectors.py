import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from haiway import Missing, ValidationError, ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeAccountConnectors,
    ClaudeCodeAllConnectors,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeConnectorsAt,
    ClaudeCodeLocalLogin,
    ClaudeCodeNoConnectors,
    ClaudeCodeOAuthToken,
    ClaudeCodeUnavailable,
    claude_code_agent,
)
from draive.claude._settings import settings_value
from draive.claude.launch import (
    ClaudeCodeLaunch,
    _prepare_environment,  # pyright: ignore[reportPrivateUsage]
    _verify_allowed_servers,  # pyright: ignore[reportPrivateUsage]
    _verify_connectors,  # pyright: ignore[reportPrivateUsage]
)
from draive.claude.login import login_store
from tests._claude_cli import (
    WORKSPACE,
    mcp_servers_of,
    prepare_arguments,
    rules_of,
    write_fake_claude,
)

LOGIN = ClaudeCodeLocalLogin(config_directory="/login")
LOGIN_WORKSPACE = WORKSPACE.updating(login=login_store(LOGIN))


@pytest.fixture(autouse=True)
def _isolated_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # never the login of the user - a test home, no keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _environment(
    config: ClaudeCodeConfig,
) -> Any:
    with patch.dict(os.environ, {}, clear=True):
        return _prepare_environment(config, workspace=WORKSPACE)


def test_connectors_are_off_by_default() -> None:
    assert ClaudeCodeConfig().connectors == ClaudeCodeNoConnectors()
    assert "--strict-mcp-config" in prepare_arguments(ClaudeCodeConfig())
    assert "MCP_CONNECTION_NONBLOCKING" not in _environment(ClaudeCodeConfig())


@pytest.mark.parametrize(
    ("connectors", "waiting"),
    [(ClaudeCodeAccountConnectors(), True), (ClaudeCodeAccountConnectors(wait=False), False)],
)
def test_account_connectors_are_not_strict(
    connectors: ClaudeCodeAccountConnectors,
    waiting: bool,
) -> None:
    config = ClaudeCodeConfig(connectors=connectors)

    assert "--strict-mcp-config" not in prepare_arguments(config)
    environment = _environment(config)
    assert environment.get("MCP_CONNECTION_NONBLOCKING") == ("0" if waiting else None)


def test_account_connectors_keep_the_configured_servers() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(),
        mcp_servers={"docs": {"type": "http", "url": "https://docs.example"}},
    )

    arguments = prepare_arguments(config)

    assert "--strict-mcp-config" not in arguments
    assert "docs" in mcp_servers_of(config, credential=LOGIN, workspace=LOGIN_WORKSPACE)


def test_a_local_login_has_no_descriptor_and_nothing_to_redact() -> None:
    launch = ClaudeCodeLaunch.of(
        ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()),
        binary="/bin/claude",
        prompt=[{"type": "text", "text": "hello"}],
        workspace=LOGIN_WORKSPACE,
        credential=LOGIN,
    )

    # Claude Code reaches the login in its own store, which declares the scopes
    assert "CLAUDE_CODE_OAUTH_SCOPES" not in launch.environment
    assert not any(name.endswith("_FILE_DESCRIPTOR") for name in launch.environment)
    assert launch.environment["CLAUDE_SECURESTORAGE_CONFIG_DIR"] == "/login"
    assert launch.credential == LOGIN
    assert launch.redactions == ()
    assert LOGIN.reported_source == "none"
    assert not hasattr(LOGIN, "descriptor")


@pytest.mark.parametrize(
    "credential",
    [
        ClaudeCodeApiKey(value="sk-ant-api03-key"),
        ClaudeCodeOAuthToken(value="sk-ant-oat01-token"),
        Missing,
    ],
)
def test_account_connectors_refuse_credentials_other_than_a_local_login(credential: Any) -> None:
    with pytest.raises(ClaudeCodeUnavailable):
        _verify_connectors(ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()), credential)


def test_connectors_are_accepted_with_a_local_login_whatever_it_allows() -> None:
    # Claude Code reports the connectors the login can not use once the run started
    _verify_connectors(ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()), LOGIN)
    ClaudeCodeLaunch.of(
        ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()),
        binary="/bin/claude",
        prompt=[],
        workspace=LOGIN_WORKSPACE,
        credential=LOGIN,
    )


@pytest.mark.parametrize(
    "credential",
    [ClaudeCodeApiKey(value="sk-ant-api03-key"), LOGIN, Missing],
)
def test_no_connectors_accept_any_credential(credential: Any) -> None:
    _verify_connectors(ClaudeCodeConfig(), credential)


@pytest.mark.asyncio
async def test_connectors_are_a_part_of_the_scoped_configuration() -> None:
    async with ctx.scope("test", ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors())):
        assert ctx.state(ClaudeCodeConfig).connectors == ClaudeCodeAccountConnectors()


def test_launches_refuse_connectors_with_a_credential_other_than_a_login() -> None:
    with pytest.raises(ClaudeCodeUnavailable):
        ClaudeCodeLaunch.of(
            ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()),
            binary="/bin/claude",
            prompt=[],
            workspace=WORKSPACE,
            credential=ClaudeCodeApiKey(value="sk-ant-api03-key"),
        )


def _settings(config: ClaudeCodeConfig) -> Any:
    return settings_value(config, WORKSPACE, None)


def test_connectors_have_no_filters_by_default() -> None:
    settings = _settings(ClaudeCodeConfig(connectors=ClaudeCodeAccountConnectors()))

    assert "deniedMcpServers" not in settings
    assert "allowedMcpServers" not in settings


def test_excluded_connectors_are_denied_by_their_display_names_and_urls() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(
            excluded=("Slack", "Claude Data"),
            excluded_urls=("https://mcp.atlassian.com/*",),
        )
    )

    settings = _settings(config)

    assert settings["deniedMcpServers"] == [
        {"serverName": "claude.ai Slack"},
        {"serverName": "claude.ai Claude Data"},
        {"serverUrl": "https://mcp.atlassian.com/*"},
    ]
    assert "allowedMcpServers" not in settings


def test_allowed_connectors_are_matched_by_urls_and_the_configured_servers_are_kept() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(
            allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",))
        ),
        mcp_servers={
            "docs": {"type": "http", "url": "https://docs.example"},
            "local": {"type": "http", "url": "https://local.example"},
        },
    )

    settings = _settings(config)

    assert settings["allowedMcpServers"] == [
        {"serverUrl": "https://mcp.slack.com/*"},
        {"serverName": "docs"},
        {"serverName": "local"},
    ]


def test_the_tools_server_is_allowed_next_to_the_allowed_connectors() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(
            allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",))
        ),
        mcp_servers={"docs": {"type": "http", "url": "https://docs.example"}},
    )
    tools_server = {"type": "http", "url": "http://127.0.0.1:1/mcp"}

    allowed = settings_value(config, WORKSPACE, tools_server)["allowedMcpServers"]
    servers = mcp_servers_of(
        config, tools_server=tools_server, credential=LOGIN, workspace=LOGIN_WORKSPACE
    )

    assert allowed == [
        {"serverUrl": "https://mcp.slack.com/*"},
        {"serverName": "docs"},
        {"serverName": "draive"},
    ]
    assert set(servers) == {"docs", "draive"}
    assert "mcp__draive" in rules_of(config, "allow", tools_server=tools_server)
    # nothing to allow without the tools
    assert {"serverName": "draive"} not in _settings(config)["allowedMcpServers"]


def test_configured_filters_are_added_to_the_derived_ones() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(
            excluded=("Slack",),
            allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",)),
        ),
        settings={
            "deniedMcpServers": [{"serverName": "claude.ai Slack"}, {"serverName": "other"}],
            "allowedMcpServers": [{"serverName": "extra"}],
            "custom": 1,
        },
    )

    settings = _settings(config)

    assert settings["deniedMcpServers"] == [
        {"serverName": "claude.ai Slack"},
        {"serverName": "other"},
    ]
    assert settings["allowedMcpServers"] == [
        {"serverUrl": "https://mcp.slack.com/*"},
        {"serverName": "extra"},
    ]
    assert settings["custom"] == 1


def test_configured_filters_are_left_as_they_are_without_connectors_filters() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(),
        settings={"allowedMcpServers": [{"serverName": "x"}]},
    )

    assert _settings(config)["allowedMcpServers"] == [{"serverName": "x"}]


def test_filters_are_not_sent_without_connectors() -> None:
    settings = _settings(
        ClaudeCodeConfig(mcp_servers={"docs": {"type": "http", "url": "https://docs.example"}})
    )

    assert "deniedMcpServers" not in settings
    assert "allowedMcpServers" not in settings


@pytest.mark.parametrize("key", ["claudeMdExcludes", "allowedMcpServers", "deniedMcpServers"])
@pytest.mark.parametrize("value", ["claude.ai Slack", {"serverName": "x"}, 1, None])
def test_configured_filters_which_are_not_lists_can_not_be_created(key: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConfig(settings={key: value})


def test_configured_filters_which_are_lists_are_accepted() -> None:
    ClaudeCodeConfig(settings={"deniedMcpServers": [], "allowedMcpServers": ({"serverName": "a"},)})


def test_excluded_connectors_are_named_by_their_display_names() -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeAccountConnectors(excluded=("claude.ai Slack",))


def test_allowed_connectors_need_urls() -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConnectorsAt(urls=())


def test_every_connector_is_allowed_by_default() -> None:
    assert ClaudeCodeAccountConnectors().allowed == ClaudeCodeAllConnectors()


@pytest.mark.parametrize("name", ["my server", "docs.v2", "dócs", "a/b"])
def test_servers_which_an_allowlist_can_not_name_are_refused_with_allowed_connectors(
    name: str,
) -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(
            allowed=ClaudeCodeConnectorsAt(urls=("https://mcp.slack.com/*",))
        ),
        mcp_servers={name: {"type": "http", "url": "https://x.example"}},
    )

    with pytest.raises(ClaudeCodeUnavailable, match="can not be allowed"):
        _verify_allowed_servers(config)

    with pytest.raises(ClaudeCodeUnavailable, match="can not be allowed"):
        ClaudeCodeLaunch.of(
            config,
            binary="/bin/claude",
            prompt=[],
            workspace=LOGIN_WORKSPACE,
            credential=LOGIN,
        )


def test_any_server_name_is_fine_without_an_allowlist() -> None:
    _verify_allowed_servers(
        ClaudeCodeConfig(
            connectors=ClaudeCodeAccountConnectors(),
            mcp_servers={"my server": {"type": "http", "url": "https://x.example"}},
        )
    )
    _verify_allowed_servers(
        ClaudeCodeConfig(mcp_servers={"my server": {"type": "http", "url": "https://x.example"}})
    )


def test_connector_filters_survive_serialization() -> None:
    config = ClaudeCodeConfig(
        connectors=ClaudeCodeAccountConnectors(
            excluded=("Slack",),
            excluded_urls=("https://a/*",),
            allowed=ClaudeCodeConnectorsAt(urls=("https://b/*",)),
        )
    )

    assert ClaudeCodeConfig.from_mapping(config.to_mapping()) == config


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
    directory = tmp_path / "login"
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
    directory = tmp_path / "login"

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
    directory = tmp_path / "login"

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
