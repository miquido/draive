import json
import os
import pwd
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest
from haiway import Missing, SubprocessMarker, ValidationError

from draive.claude import (
    ClaudeCodeApiKey,
    ClaudeCodeAutoCompaction,
    ClaudeCodeConfig,
    ClaudeCodeLocalLogin,
    ClaudeCodeNewSession,
    ClaudeCodeNoCompaction,
    ClaudeCodeNoSandbox,
    ClaudeCodeNoSession,
    ClaudeCodeOAuthToken,
    ClaudeCodeResumedSession,
    ClaudeCodeSandbox,
    ClaudeCodeTelemetry,
    ClaudeCodeUnavailable,
)
from draive.claude import _rules as rules_module
from draive.claude import _settings as settings_module
from draive.claude import launch as launch_module
from draive.claude._settings import runtime_reads
from draive.claude._storage import parent_path
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.login import login_store
from draive.claude.workspace import ClaudeCodeWorkspace
from draive.skills import Skill
from tests._claude_cli import (
    WORKSPACE,
    denials_of,
    launch_at,
    launch_files,
    mcp_servers_of,
    prepare_arguments,
    rules_of,
    settings_of,
    workspace_at,
)

SESSION = "0a3b6f2e-1c9d-5e4a-8b7f-2d6c4e8a9b01"


_SKILL = Skill.of("notes", description="Notes.", instructions="Use the notes.")


def _launch_of(config: ClaudeCodeConfig, **arguments: Any) -> ClaudeCodeLaunch:
    return ClaudeCodeLaunch.of(
        config, binary="/bin/claude", prompt=[], workspace=WORKSPACE, **arguments
    )


def _value(arguments: Any, flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def test_default_arguments_isolate_and_deny_by_default() -> None:
    arguments = prepare_arguments(ClaudeCodeConfig())

    assert arguments[:6] == (
        "-p",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--setting-sources",
    )
    assert "--initialize-fields=settings,disallowedTools,additionalDirectories" in arguments
    assert _value(arguments, "--setting-sources") == ""  # an explicit empty argument
    assert "--strict-mcp-config" in arguments
    assert "--no-chrome" in arguments
    assert _value(arguments, "--permission-prompt-tool") == "stdio"
    assert "--permission-prompts" not in arguments
    assert "--permission-mode" not in arguments  # a setting
    assert _value(arguments, "--model") == "sonnet"
    assert _value(arguments, "--tools") == ""  # no built-in tools unless configured
    assert "--disable-slash-commands" in arguments
    assert "--no-session-persistence" in arguments
    # also without the deltas, the requests report their usage only within the stream
    assert "--include-partial-messages" in arguments
    for absent in (
        "--system-prompt",
        "--append-system-prompt",
        "--max-turns",
        "--max-budget-usd",
        "--effort",
        "--verbose",
        "--settings",
        "--mcp-config",
        "--agents",
        "--system-prompt-file",
        "--append-system-prompt-file",
        "--add-dir",
        "--plugin-dir",
        "--allowedTools",
        "--disallowedTools",
    ):
        assert absent not in arguments


def test_file_tools_are_allowed_within_the_directories_of_the_run_only() -> None:
    config = ClaudeCodeConfig(tools=("Read", "Grep", "Glob"))
    arguments = prepare_arguments(config)

    assert _value(arguments, "--tools") == "Read,Grep,Glob"
    assert rules_of(config, "allow") == ["Read(./**)", "Grep(./**)", "Glob(./**)"]


def test_setting_sources_are_empty_unless_configured() -> None:
    assert _value(prepare_arguments(ClaudeCodeConfig()), "--setting-sources") == ""
    assert (
        _value(
            prepare_arguments(ClaudeCodeConfig(setting_sources=("project", "local"))),
            "--setting-sources",
        )
        == "project,local"
    )


def test_file_tools_are_scoped_to_the_directories_of_the_run_by_default() -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Edit", "Bash", "WebFetch"),
        additional_directories=("/data/a", "/data/b"),
    )

    assert rules_of(config, "allow") == [
        "Read(./**)",
        "Read(//data/a/**)",
        "Read(//data/b/**)",
        "Edit(./**)",
        "Edit(//data/a/**)",
        "Edit(//data/b/**)",
        "Bash",
        "WebFetch",
    ]


def test_tools_changing_files_are_allowed_by_edit_rules() -> None:
    # `Write(path)` rules never match, permissions of every tool changing files are `Edit` ones
    config = ClaudeCodeConfig(tools=("Write", "Edit", "NotebookEdit", "Grep", "Glob"))

    assert rules_of(config, "allow") == [
        "Edit(./**)",
        "Grep(./**)",
        "Glob(./**)",
    ]


def test_additional_directories_are_escaped_within_rules() -> None:
    config = ClaudeCodeConfig(
        tools=("Read",),
        additional_directories=("/data/project[12]", "/data/a*b?c", "/data/back\\slash"),
    )

    assert rules_of(config, "allow") == [
        "Read(./**)",
        "Read(//data/project\\[12\\]/**)",
        "Read(//data/a\\*b\\?c/**)",
        "Read(//data/back\\\\slash/**)",
    ]


def test_resumed_sessions_do_not_keep_the_instructions_of_their_first_request() -> None:
    resumed = prepare_arguments(
        ClaudeCodeConfig(), session=ClaudeCodeResumedSession(identifier=SESSION)
    )

    assert _value(resumed, "--system-prompt-snapshot") == "off"
    for session in (ClaudeCodeNoSession(), ClaudeCodeNewSession(identifier=SESSION)):
        arguments = prepare_arguments(ClaudeCodeConfig(), session=session)
        assert "--system-prompt-snapshot" not in arguments


def test_explicit_allowed_tools_are_used_as_they_are() -> None:
    config = ClaudeCodeConfig(tools=("Read", "Bash"), allowed_tools=("Read", "Bash(ls:*)"))

    assert rules_of(config, "allow") == ["Read", "Bash(ls:*)"]


def test_no_tools_is_an_explicit_empty_argument() -> None:
    config = ClaudeCodeConfig(tools=())
    arguments = prepare_arguments(config)

    assert _value(arguments, "--tools") == ""
    assert "--allowedTools" not in arguments
    assert rules_of(config, "allow") == []


def test_configured_options_become_arguments() -> None:
    config = ClaudeCodeConfig(
        model="opus",
        effort="high",
        permission_mode="acceptEdits",
        tools=("Read", "Edit", "Bash"),
        allowed_tools=("Read", "Bash(git status:*)"),
        disallowed_tools=("Bash(rm:*)",),
        max_turns=7,
        max_budget_usd=1.5,
        stream_deltas=True,
        mcp_servers={"docs": {"type": "http", "url": "https://docs", "headers": {"X-Fast": "1"}}},
        subagents={"explorer": {"description": "explores", "prompt": "explore"}},
        additional_directories=("/data/a", "/data/b"),
        plugin_directories=("/plugins/p",),
    )
    arguments = prepare_arguments(config)

    assert _value(arguments, "--model") == "opus"
    assert settings_of(config)["permissions"]["defaultMode"] == "acceptEdits"
    assert "--effort" not in arguments
    assert settings_of(config)["effortLevel"] == "high"
    assert _value(arguments, "--tools") == "Read,Edit,Bash"
    assert "--allowedTools" not in arguments  # permission rules are in the settings only
    assert "--disallowedTools" not in arguments
    assert rules_of(config, "allow") == ["Read", "Bash(git status:*)"]
    assert rules_of(config, "deny")[-1] == "Bash(rm:*)"  # after the derived ones
    assert _value(arguments, "--max-turns") == "7"
    assert _value(arguments, "--max-budget-usd") == "1.5"
    assert "--include-partial-messages" in arguments
    launch = _launch_of(config, instructions="be careful")
    request = launch.initialize_request()
    sent = json.loads(json.dumps(request))
    assert sent["mcpServers"] == {
        "docs": {"type": "http", "url": "https://docs", "headers": {"X-Fast": "1"}}
    }
    assert sent["agents"] == {"explorer": {"description": "explores", "prompt": "explore"}}
    assert "--add-dir" not in arguments
    assert "--plugin-dir" not in arguments  # the plugins are sent with the initialization
    assert launch.plugin_directories == ("/plugins/p",)
    assert request["plugins"] == [{"type": "local", "path": "/plugins/p"}]
    assert "--disable-slash-commands" not in arguments  # plugins bring their own
    assert request["appendSystemPrompt"] == "be careful"


def test_configured_effort_takes_precedence_over_settings() -> None:
    assert settings_of(ClaudeCodeConfig(settings={"effortLevel": "low"}))["effortLevel"] == "low"
    config = ClaudeCodeConfig(effort="high", settings={"effortLevel": "low"})
    assert settings_of(config)["effortLevel"] == "high"


def test_fallback_model_is_in_settings_and_schema_is_sent_with_the_initialization() -> None:
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    config = ClaudeCodeConfig(
        fallback_model="haiku, sonnet, ,opus",
        output_schema=schema,
        settings={"fallbackModel": ["configured"]},
    )
    configured = prepare_arguments(config)
    default = prepare_arguments(ClaudeCodeConfig())

    assert "--fallback-model" not in configured
    assert settings_of(config)["fallbackModel"] == ["haiku", "sonnet", "opus"]
    assert settings_of(ClaudeCodeConfig(settings={"fallbackModel": ["configured"]}))[
        "fallbackModel"
    ] == ["configured"]
    assert "fallbackModel" not in settings_of(ClaudeCodeConfig())
    assert "--json-schema" not in configured
    assert "--json-schema" not in default
    configured_launch = _launch_of(config)
    assert json.loads(json.dumps(configured_launch.output_schema)) == schema
    assert json.loads(json.dumps(configured_launch.initialize_request()["jsonSchema"])) == schema
    default_launch = _launch_of(ClaudeCodeConfig())
    assert default_launch.output_schema is Missing
    assert "jsonSchema" not in default_launch.initialize_request()


def test_instructions_replace_the_system_prompt_on_request() -> None:
    request = _launch_of(
        ClaudeCodeConfig(system_prompt="replace"), instructions="only me"
    ).initialize_request()

    assert request["systemPrompt"] == "only me"
    assert "appendSystemPrompt" not in request


def test_settings_servers_and_instructions_are_sent_within_the_initialize_request() -> None:
    config = ClaudeCodeConfig(
        mcp_servers={
            "docs": {
                "type": "http",
                "url": "https://docs",
                "headers": {"Authorization": "very-secret"},
            }
        },
        subagents={"helper": {"description": "helps", "prompt": "very-secret prompt"}},
        settings={"customNote": "very-secret"},
    )
    launch = _launch_of(config, instructions="very-secret rules")
    request = launch.initialize_request()

    assert not any("very-secret" in argument for argument in launch.arguments)
    assert launch.files == {}
    assert request["settings"] == launch.settings
    assert launch.settings["customNote"] == "very-secret"
    assert "very-secret" in json.dumps(request["mcpServers"])
    assert "very-secret" in json.dumps(request["agents"])
    assert request["appendSystemPrompt"] == "very-secret rules"
    assert "very-secret" not in repr(launch)


@pytest.mark.parametrize(
    "flag",
    [
        "--settings",
        "--verbose",
        "--mcp-config",
        "--agents",
        "--append-system-prompt-file",
        "--system-prompt-file",
    ],
)
def test_what_has_another_form_is_never_an_argument(flag: str) -> None:
    config = ClaudeCodeConfig(
        mcp_servers={"docs": {"type": "http", "url": "https://docs"}},
        subagents={"a": {"description": "d", "prompt": "p"}},
        system_prompt="replace",
    )

    assert flag not in _launch_of(config, instructions="rules").arguments
    assert flag not in prepare_arguments(config)


def test_settings_of_the_initialize_request_are_always_verbose() -> None:
    launch = _launch_of(ClaudeCodeConfig())

    assert launch.settings["verbose"] is True
    assert launch.initialize_request()["settings"] == launch.settings
    assert settings_of(ClaudeCodeConfig())["verbose"] is True


def test_verbose_can_not_be_configured() -> None:
    with pytest.raises(ValidationError, match="Setting 'verbose' is reserved"):
        ClaudeCodeConfig(settings={"verbose": False})


@pytest.mark.parametrize(
    "key",
    [
        "apiKeyHelper",
        "awsAuthRefresh",
        "awsCredentialExport",
        "gcpAuthRefresh",
        "otelHeadersHelper",
        "proxyAuthHelper",
        "forceLoginMethod",
        "forceLoginOrgUUID",
        "statusLine",
        "fileSuggestion",
        "hooks",
    ],
)
def test_settings_which_run_host_commands_or_take_over_credentials_are_refused(key: str) -> None:
    with pytest.raises(ValidationError, match=f"Setting '{key}' is reserved"):
        ClaudeCodeConfig(settings={key: "anything"})


@pytest.mark.parametrize("mode", ["default", "dontAsk", "acceptEdits", "plan", "auto"])
def test_the_permission_mode_can_be_chosen(mode: Any) -> None:
    config = ClaudeCodeConfig(permission_mode=mode)
    arguments = prepare_arguments(config)

    assert settings_of(config)["permissions"]["defaultMode"] == mode
    assert "--permission-mode" not in arguments
    assert _value(arguments, "--permission-prompt-tool") == "stdio"


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        ({"model": "other"}, "Setting 'model' is reserved, use 'model'"),
        (
            {"permissions": {"defaultMode": "bypassPermissions"}},
            "Setting 'permissions.defaultMode' is reserved, use 'permission_mode'",
        ),
    ],
)
def test_the_model_and_the_mode_of_the_settings_are_refused(
    settings: dict[str, Any],
    reason: str,
) -> None:
    with pytest.raises(ValidationError, match=reason):
        ClaudeCodeConfig(settings=settings)


@pytest.mark.parametrize("instructions", ["", "rules"])
@pytest.mark.parametrize("servers", [{}, {"docs": {"type": "http", "url": "https://docs"}}])
@pytest.mark.parametrize("subagents", [{}, {"a": {"description": "d", "prompt": "p"}}])
@pytest.mark.parametrize("replace", [False, True])
def test_the_initialize_request_carries_only_what_is_given(
    instructions: str,
    servers: dict[str, Any],
    subagents: dict[str, Any],
    replace: bool,
) -> None:
    config = ClaudeCodeConfig(
        mcp_servers=servers,
        subagents=subagents,
        system_prompt="replace" if replace else "append",
    )
    request = _launch_of(config, instructions=instructions).initialize_request()

    assert "settings" in request
    assert request.get("mcpServers") == (servers or None)
    assert request.get("agents") == (subagents or None)
    carried = "systemPrompt" if replace else "appendSystemPrompt"
    assert request.get(carried) == (instructions or None)
    assert ("appendSystemPrompt" if replace else "systemPrompt") not in request


def test_the_shell_environment_is_the_only_file_of_a_launch() -> None:
    assert launch_files(ClaudeCodeConfig()) == {}
    assert launch_files(ClaudeCodeConfig(tools=("Read",))) == {}
    assert set(launch_files(ClaudeCodeConfig(tools=("Bash",)))) == {"shell-environment.sh"}
    config = ClaudeCodeConfig(
        tools=("Bash",),
        mcp_servers={"docs": {"type": "http", "url": "https://docs"}},
        subagents={"a": {"description": "d", "prompt": "p"}},
    )
    assert set(_launch_of(config, instructions="rules").files) == {"shell-environment.sh"}


def test_an_oversized_initialize_request_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    size = len(json.dumps(_launch_of(ClaudeCodeConfig()).initialize_request()))
    monkeypatch.setattr(launch_module, "_MAX_INITIALIZE_REQUEST", size + 100)

    _launch_of(ClaudeCodeConfig(), instructions="x" * 50)  # fits

    with pytest.raises(ClaudeCodeUnavailable, match="initialize request"):
        _launch_of(ClaudeCodeConfig(), instructions="x" * 1_000)


def test_subagent_text_is_not_a_command_line_argument() -> None:
    assert "--forward-subagent-text" not in prepare_arguments(ClaudeCodeConfig())


def test_new_sessions_are_started_by_their_identifier() -> None:
    session = ClaudeCodeNewSession(identifier=SESSION)
    arguments = prepare_arguments(ClaudeCodeConfig(), session=session)

    assert _value(arguments, "--session-id") == SESSION
    assert "--no-session-persistence" not in arguments
    assert "--resume" not in arguments


def test_resumed_sessions_are_continued_by_their_identifier() -> None:
    arguments = prepare_arguments(
        ClaudeCodeConfig(), session=ClaudeCodeResumedSession(identifier=SESSION)
    )

    assert _value(arguments, "--resume") == SESSION
    assert "--no-session-persistence" not in arguments
    assert "--session-id" not in arguments


def test_runs_without_a_session_leave_none() -> None:
    arguments = prepare_arguments(ClaudeCodeConfig(), session=ClaudeCodeNoSession())

    assert "--no-session-persistence" in arguments
    assert "--session-id" not in arguments
    assert "--resume" not in arguments


@pytest.mark.parametrize("identifier", ["", "abc", "not-a-uuid", " "])
@pytest.mark.parametrize("session", [ClaudeCodeNewSession, ClaudeCodeResumedSession])
def test_sessions_without_a_valid_identifier_can_not_exist(session: Any, identifier: str) -> None:
    with pytest.raises(ValidationError):
        session(identifier=identifier)


def test_settings_disable_builtin_plugins_and_memory_and_merge_configured_ones() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(
            compaction=ClaudeCodeNoCompaction(),
            settings={"autoMemoryEnabled": True, "custom": {"nested": ["a"]}},
        ),
        workspace=WORKSPACE,
    )

    assert settings["enabledPlugins"]["cc-plugin-telemetry@builtin"] is False
    assert all(enabled is False for enabled in settings["enabledPlugins"].values())
    assert settings["autoCompactEnabled"] is False
    assert settings["autoMemoryEnabled"] is True  # the configured one wins
    assert settings["custom"] == {"nested": ["a"]}
    assert "autoCompactEnabled" not in ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(), workspace=WORKSPACE
    )


def _user_memory(home: Path) -> list[str]:
    resolved = home.resolve()
    return [
        f"{resolved}/CLAUDE.md",
        f"{resolved}/CLAUDE.local.md",
        f"{resolved}/.claude/CLAUDE.md",
        f"{resolved}/.claude/**",
    ]


def test_settings_exclude_the_claude_md_of_the_user_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # written as they are, an escaped character would keep the exclusion from matching
    home = tmp_path / "us[e]r(1)"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(setting_sources=("project",)), workspace=WORKSPACE
    )

    assert settings["claudeMdExcludes"] == _user_memory(home)


def test_configured_claude_md_excludes_extend_the_isolating_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(settings={"claudeMdExcludes": ["/repo/vendor/**"]}),
        workspace=WORKSPACE,
    )

    assert settings["claudeMdExcludes"] == [*_user_memory(tmp_path), "/repo/vendor/**"]


def test_builtin_plugins_unknown_to_the_settings_are_leaks() -> None:
    plugins = ("cc-plugin-tips", "user-plugin", "cc-plugin-new")
    config = ClaudeCodeConfig()

    assert ClaudeCodeLaunch.leaked_plugins(config, plugins) == ("cc-plugin-new",)
    # disabled and loaded anyway, enforced by the organization of the account
    assert ClaudeCodeLaunch.enforced_plugins(config, plugins) == ("cc-plugin-tips",)


def test_plugins_enabled_by_the_settings_are_neither_leaked_nor_enforced() -> None:
    plugins = ("cc-plugin-diff", "cc-plugin-tips", "cc-plugin-new")
    config = ClaudeCodeConfig(settings={"enabledPlugins": {"cc-plugin-diff@builtin": True}})

    assert ClaudeCodeLaunch.leaked_plugins(config, plugins) == ("cc-plugin-new",)
    assert ClaudeCodeLaunch.enforced_plugins(config, plugins) == ("cc-plugin-tips",)


def test_plugins_known_to_the_settings_are_not_leaked() -> None:
    config = ClaudeCodeConfig(settings={"enabledPlugins": {"cc-plugin-new@builtin": False}})

    assert ClaudeCodeLaunch.leaked_plugins(config, ("cc-plugin-new",)) == ()
    assert ClaudeCodeLaunch.enforced_plugins(config, ("cc-plugin-new",)) == ("cc-plugin-new",)


@pytest.mark.parametrize(
    "settings",
    (
        {"enabledPlugins": None},
        {"enabledPlugins": ["cc-plugin-diff@builtin"]},
        {"enabledPlugins": {"mine@local": "yes"}},
        {"claudeMdExcludes": None},
        {"claudeMdExcludes": "/repo/**"},
        {"claudeMdExcludes": ["/repo/**", 1]},
        {"sandbox": ["enabled"]},
        {"sandbox": True},
        {"permissions": None},
        {"permissions": ["deny"]},
        {"permissions": {"deny": None}},
        {"permissions": {"deny": "Read(//x/**)"}},
        {"permissions": {"deny": ["Read(//x/**)", 1]}},
    ),
)
def test_wrong_typed_isolating_settings_are_refused(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConfig(settings=settings)


def test_configured_plugins_extend_the_disabled_ones() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(
            settings={"enabledPlugins": {"mine@local": True, "cc-plugin-diff@builtin": True}}
        ),
        workspace=WORKSPACE,
    )

    assert settings["enabledPlugins"]["mine@local"] is True
    assert settings["enabledPlugins"]["cc-plugin-diff@builtin"] is True  # enabled explicitly
    assert settings["enabledPlugins"]["cc-plugin-tips@builtin"] is False


SANDBOX = {
    "enabled": True,
    "allowUnsandboxedCommands": False,
    "failIfUnavailable": True,
    # unset before the commands, the variables of the process are not theirs
    "credentials": {
        "envVars": [
            {"name": "CLAUDE_CODE_MESSAGING_TOKEN", "mode": "deny"},
            {"name": "CLAUDE_CONFIG_DIR", "mode": "deny"},
            {"name": "CLAUDE_SECURESTORAGE_CONFIG_DIR", "mode": "deny"},
            {"name": "OTEL_EXPORTER_OTLP_HEADERS", "mode": "deny"},
            {"name": "ANTHROPIC_BASE_URL", "mode": "deny"},
        ]
    },
}


HOME = "/draive-home/user"  # nothing of the machine, links included


def _on_linux(monkeypatch: pytest.MonkeyPatch, linux: bool) -> None:
    # every module deciding on it
    for module in (launch_module, settings_module):
        monkeypatch.setattr(module, "is_linux", lambda: linux)


# what only commands read, the developer tools of macOS and the links of the root - they depend on
# the machine, `test_claude_sandbox_paths` covers them, here they are fixed
COMMAND_READS = ("/command/reads",)


@pytest.fixture(autouse=True)
def _not_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    # the settings of the sandbox differ on Linux, which the tests of it select explicitly
    _on_linux(monkeypatch, False)
    monkeypatch.setattr(settings_module, "command_reads", lambda: COMMAND_READS)
    monkeypatch.setattr(settings_module, "link_spellings", _no_links)


def _no_links(_: Sequence[str], /) -> tuple[str, ...]:
    return ()


def _private_parent() -> list[str]:
    parent = str(parent_path())
    return _unique(parent, os.path.realpath(parent))


def _unique(*paths: str) -> list[str]:
    return list(dict.fromkeys(paths))


def _command_allowed(*reads: str) -> list[str]:
    # what the sandbox may read: the reads of the run, those of developer tools which only the
    # commands need, and the links the paths go through
    return _unique(*reads, *COMMAND_READS)


SHARED_WRITES = ["/tmp/claude", "/private/tmp/claude"]  # writable by default, shared by all runs
# the other runs, the private directory of the user and the home are hidden from the run
HIDDEN_READS = [os.sep, "/runs", *_private_parent(), HOME]
# what the run is given
OWN_READS = _command_allowed(
    *settings_module.all_spellings(
        (
            WORKSPACE.directory,
            WORKSPACE.home,
            WORKSPACE.shell_home,
            WORKSPACE.config_directory,
            WORKSPACE.temporary_directory,
        )
    ),
    *_unique(*runtime_reads(), *settings_module.all_spellings(("/System", "/Library/Apple"))),
)
HIDDEN = {
    "denyRead": HIDDEN_READS,
    "denyWrite": SHARED_WRITES,
    "allowRead": OWN_READS,
    "allowWrite": [WORKSPACE.shell_home],
}


@pytest.fixture(autouse=True)
def _home(monkeypatch: pytest.MonkeyPatch) -> None:
    def unknown(_: int) -> Any:
        raise KeyError("no entry")

    monkeypatch.setenv("HOME", HOME)
    monkeypatch.setattr(pwd, "getpwuid", unknown)


def test_bash_is_sandboxed_strictly_by_default() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(tools=("Bash",)), workspace=WORKSPACE
    )

    assert settings["sandbox"] == {**SANDBOX, "filesystem": HIDDEN}


def test_the_sandbox_hides_the_home_of_the_user_and_the_other_runs() -> None:
    config = ClaudeCodeConfig(
        tools=("Bash",),
        sandbox=ClaudeCodeSandbox(
            denied_reads=("/draive-secret",), allowed_reads=("/draive-shared",)
        ),
        additional_directories=("/draive-data",),
    )
    workspace = ClaudeCodeWorkspace(
        root="/state/runs/own",
        directory="/state/runs/own/workspace",
        runs="/state/runs",
        launch=launch_at("/state/runs/own/launch"),
    )

    settings = ClaudeCodeLaunch._prepare_settings(config, workspace=workspace)

    filesystem = settings["sandbox"]["filesystem"]
    assert filesystem["denyRead"] == _unique(
        "/draive-secret", os.sep, "/state/runs", *_private_parent(), HOME
    )
    # only what the run is given, the files handed to the process are not among it
    assert filesystem["allowRead"] == _command_allowed(
        "/draive-shared",
        "/draive-data",
        "/state/runs/own/workspace",
        "/state/runs/own/home",
        "/state/runs/own/shell-home",
        "/state/runs/own/claude",
        "/state/runs/own/tmp",
        *_unique(*runtime_reads(), *settings_module.all_spellings(("/System", "/Library/Apple"))),
    )


def test_configured_read_and_write_scopes_include_symlink_spellings(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    config = ClaudeCodeConfig(
        tools=("Bash",),
        sandbox=ClaudeCodeSandbox(allowed_writes=(str(link / "sandbox-write"),)),
        settings={
            "permissions": {"additionalDirectories": [str(link / "permission")]},
            "sandbox": {
                "filesystem": {
                    "allowRead": [str(link / "read")],
                    "allowWrite": [str(link / "write")],
                }
            },
        },
    )

    allowed = settings_of(config)["sandbox"]["filesystem"]["allowRead"]

    for name in ("sandbox-write", "permission", "read", "write"):
        assert str(link / name) in allowed
        assert str(real / name) in allowed


@pytest.mark.parametrize("key", ["allowRead", "denyRead", "allowWrite", "denyWrite"])
@pytest.mark.parametrize("value", ["/data", ["relative"], [1], {"path": "/data"}])
def test_configured_sandbox_paths_require_lists_of_absolute_paths(key: str, value: Any) -> None:
    with pytest.raises(ValidationError, match="list of absolute paths"):
        ClaudeCodeConfig(settings={"sandbox": {"filesystem": {key: value}}})


@pytest.mark.parametrize("value", ["/data", ["relative"], [1], {"path": "/data"}])
def test_configured_additional_directories_require_a_list_of_absolute_paths(value: Any) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConfig(settings={"permissions": {"additionalDirectories": value}})


def test_the_working_directory_within_the_home_is_readable() -> None:
    config = ClaudeCodeConfig(tools=("Bash",))
    workspace = workspace_at(f"{HOME}/project")

    filesystem = settings_of(config, workspace=workspace)["sandbox"]["filesystem"]

    assert filesystem["denyRead"] == HIDDEN_READS
    assert filesystem["allowRead"][0] == f"{HOME}/project"


def test_the_home_is_hidden_by_every_name_it_has(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_module, "_root_links", lambda: ())  # the links of the machine
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "home", target_is_directory=True)
    (tmp_path / "home").mkdir()

    filesystem = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(tools=("Bash",)), workspace=WORKSPACE
    )["sandbox"]["filesystem"]
    assert filesystem["denyRead"] == HIDDEN_READS

    os.environ["HOME"] = str(link)  # restored by the fixture
    filesystem = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(tools=("Bash",)), workspace=WORKSPACE
    )["sandbox"]["filesystem"]
    assert filesystem["denyRead"] == [*HIDDEN_READS[:-1], str(link), os.path.realpath(link)]


def test_the_root_is_denied_even_when_it_is_the_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/")

    sandbox = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(tools=("Bash",)), workspace=WORKSPACE
    )["sandbox"]

    assert os.sep in sandbox["filesystem"]["denyRead"]
    assert os.sep not in sandbox["filesystem"]["allowRead"]


def test_protected_directories_are_hidden_from_commands_and_file_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    config = ClaudeCodeConfig(tools=("Read", "Bash"))
    workspace = ClaudeCodeWorkspace(
        runs="/runs",
        root="/run",
        directory="/run/work",
        login=login_store(ClaudeCodeLocalLogin(config_directory="/login")),
        launch=launch_at("/run/launch"),
    )

    filesystem = ClaudeCodeLaunch._prepare_settings(config, workspace=workspace)["sandbox"][
        "filesystem"
    ]
    arguments = prepare_arguments(config)

    assert "/login" in filesystem["denyRead"]
    assert "/login" not in filesystem["allowRead"]
    assert "/login" in filesystem["denyWrite"]  # an `Edit` rule never makes it writable
    assert "--disallowedTools" not in arguments
    denied = denials_of(config, workspace=workspace)
    assert {"Read(//login/**)", "Edit(//login/**)", "Read(//login)", "Edit(//login)"} <= set(denied)


@pytest.mark.parametrize(
    ("sources", "protected"),
    [((), False), (("user",), False), (("project",), True), (("local",), True)],
)
def test_project_settings_files_are_not_writable_when_loaded(
    sources: tuple[Literal["user", "project", "local"], ...],
    protected: bool,
) -> None:
    config = ClaudeCodeConfig(tools=("Edit", "Bash"), setting_sources=sources)
    workspace = ClaudeCodeWorkspace(
        runs="/runs", root="/run", directory="/run/work", launch=launch_at("/run/launch")
    )
    files = ("/run/work/.claude/settings.json", "/run/work/.claude/settings.local.json")

    filesystem = ClaudeCodeLaunch._prepare_settings(config, workspace=workspace)["sandbox"][
        "filesystem"
    ]
    denied = set(denials_of(config, workspace=workspace))

    for path in files:
        assert (path in filesystem["denyWrite"]) is protected
        assert (f"Edit(/{path})" in denied) is protected


def test_file_tools_are_refused_what_the_sandbox_hides_from_commands() -> None:
    parent = str(parent_path())
    config = ClaudeCodeConfig(tools=("Read",))
    workspace = ClaudeCodeWorkspace(
        runs=parent,
        root=f"{parent}/run-abc",
        directory=f"{parent}/run-abc/workspace",
        launch=launch_at(f"{parent}/run-abc/launch"),
    )

    denied = set(denials_of(config, workspace=workspace))

    # the other runs and the launch directories, the own root is not denied as a whole
    assert f"Read(/{parent}/**)" not in denied
    for tool in ("Read", "Edit"):
        assert any(rule.startswith(f"{tool}(/{parent}/[") for rule in denied), denied
    assert f"Read(/{parent}/run-abc/workspace/**)" not in denied
    assert f"Read(/{parent}/run-abc/**)" not in denied
    assert any(rule.startswith(f"Read(/{HOME}/") or rule == f"Read(/{HOME}/**)" for rule in denied)


@pytest.mark.parametrize(
    "config",
    (
        ClaudeCodeConfig(),
        ClaudeCodeConfig(tools=("Read", "Edit")),
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()),
    ),
)
def test_no_sandbox_is_set_without_bash_or_when_opted_out(config: ClaudeCodeConfig) -> None:
    assert "sandbox" not in ClaudeCodeLaunch._prepare_settings(config, workspace=WORKSPACE)


def _sandbox(sandbox: ClaudeCodeSandbox) -> Any:
    return ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(tools=("Bash",), sandbox=sandbox), workspace=WORKSPACE
    )["sandbox"]


def test_default_sandbox_is_minimal() -> None:
    sandbox = _sandbox(ClaudeCodeSandbox())

    assert "autoAllowBashIfSandboxed" not in sandbox
    assert not {"excludedCommands", "network"} & sandbox.keys()
    assert sandbox["filesystem"] == HIDDEN


@pytest.mark.parametrize(
    ("fields", "expected"),
    (
        (
            {"allowed_writes": ("/draive-data",)},
            {
                "filesystem": {
                    **HIDDEN,
                    "allowWrite": ["/draive-data", WORKSPACE.shell_home],
                    "allowRead": ["/draive-data", *OWN_READS],
                }
            },
        ),
        (
            {"denied_writes": ("/draive-data",)},
            {"filesystem": {**HIDDEN, "denyWrite": ["/draive-data", *SHARED_WRITES]}},
        ),
        (
            {"denied_reads": ("/draive-secret",)},
            {"filesystem": {**HIDDEN, "denyRead": ["/draive-secret", *HIDDEN_READS]}},
        ),
        (
            {"allowed_reads": ("/draive-secret/ok",)},
            {"filesystem": {**HIDDEN, "allowRead": ["/draive-secret/ok", *OWN_READS]}},
        ),
        (
            {"excluded_commands": ("docker:*",)},
            {"excludedCommands": ["docker:*"], "filesystem": HIDDEN},
        ),
        (
            {"allowed_domains": ("*.x.com",)},
            {"network": {"allowedDomains": ["*.x.com"]}, "filesystem": HIDDEN},
        ),
        (
            {"denied_domains": ("evil.com",)},
            {"network": {"deniedDomains": ["evil.com"]}, "filesystem": HIDDEN},
        ),
    ),
)
def test_sandbox_field_maps_to_its_key(fields: dict[str, Any], expected: dict[str, Any]) -> None:
    assert _sandbox(ClaudeCodeSandbox(**fields)) == {**SANDBOX, **expected}


@pytest.mark.parametrize(
    "field",
    ("allowed_writes", "denied_writes", "denied_reads", "allowed_reads"),
)
def test_relative_sandbox_paths_are_refused(field: str) -> None:
    with pytest.raises(ValidationError):
        arguments: dict[str, Any] = {field: ("relative/path",)}
        ClaudeCodeSandbox(**arguments)


def test_configured_sandbox_lists_are_added_to_the_derived_ones() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(
            tools=("Bash",),
            sandbox=ClaudeCodeSandbox(
                allowed_writes=("/draive-data",),
                denied_reads=("/draive-secret",),
                allowed_domains=("example.com",),
            ),
            settings={
                "sandbox": {
                    "filesystem": {"allowWrite": ["/draive-data", "/draive-other"]},
                    "network": {"allowedDomains": ["other.com"], "allowLocalBinding": True},
                }
            },
        ),
        workspace=WORKSPACE,
    )

    assert settings["sandbox"]["filesystem"] == {
        **HIDDEN,
        "allowWrite": ["/draive-data", WORKSPACE.shell_home, "/draive-other"],
        "allowRead": ["/draive-data", "/draive-other", *OWN_READS],
        "denyRead": ["/draive-secret", *HIDDEN_READS],
    }
    assert settings["sandbox"]["network"] == {
        "allowedDomains": ["example.com", "other.com"],
        "allowLocalBinding": True,
    }


def test_configured_sandbox_sections_are_passed_when_nothing_is_derived() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(
            tools=("Bash",),
            settings={"sandbox": {"filesystem": {"allowWrite": ["/draive-data"]}}},
        ),
        workspace=WORKSPACE,
    )

    assert settings["sandbox"]["filesystem"] == {
        **HIDDEN,
        "allowWrite": [WORKSPACE.shell_home, "/draive-data"],
        "allowRead": ["/draive-data", *OWN_READS],
    }


def test_configured_sandbox_keys_are_merged_over_the_derived_ones() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(
            tools=("Bash",),
            settings={"sandbox": {"network": {"allowedDomains": ["example.com"]}}},
        ),
        workspace=WORKSPACE,
    )

    assert settings["sandbox"] == {
        **SANDBOX,
        "filesystem": HIDDEN,
        "network": {"allowedDomains": ["example.com"]},
    }


def test_configured_sandbox_keys_win_over_the_derived_ones() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(tools=("Bash",), settings={"sandbox": {"failIfUnavailable": False}}),
        workspace=WORKSPACE,
    )

    assert settings["sandbox"] == {
        **SANDBOX,
        "filesystem": HIDDEN,
        "failIfUnavailable": False,
    }


def test_a_sandbox_switched_off_by_the_settings_derives_nothing() -> None:
    config = ClaudeCodeConfig(tools=("Bash",), settings={"sandbox": {"enabled": False}})
    settings = ClaudeCodeLaunch._prepare_settings(config, workspace=WORKSPACE)

    assert not config.sandboxes_bash
    assert settings["sandbox"] == {"enabled": False}


def test_configured_sandbox_is_passed_without_bash() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(settings={"sandbox": {"enabled": True}}), workspace=WORKSPACE
    )

    assert settings["sandbox"] == {"enabled": True}


def _workspace(directory: Path) -> ClaudeCodeWorkspace:
    return ClaudeCodeWorkspace(
        runs="/runs",
        root=str(directory.parent),
        directory=str(directory),
        launch=launch_at(str(directory.parent / "launch")),
    )


@pytest.mark.parametrize(
    ("layout", "reaches"),
    [
        pytest.param("plain", True, id="within_home"),
        pytest.param("repository", False, id="within_repository"),
        pytest.param("home_repository", True, id="home_is_repository"),
        pytest.param("no_agents", False, id="user_without_agents"),
        pytest.param("outside", False, id="outside_home"),
    ],
)
@pytest.mark.asyncio
async def test_workspace_knows_when_project_settings_reach_user_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    reaches: bool,
) -> None:
    home = tmp_path / "home"
    project = home / "projects" / "app"
    project.mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    monkeypatch.setenv("HOME", str(home))
    if layout != "no_agents":
        (home / ".claude" / "agents").mkdir(parents=True)

    if layout == "repository":
        (home / "projects" / ".git").mkdir()

    if layout == "home_repository":
        (home / ".git").mkdir()

    directory = outside if layout == "outside" else project
    assert await _workspace(directory).reaches_user_agents() is reaches


def _environment(config: ClaudeCodeConfig | None = None, **arguments: Any) -> Any:
    return ClaudeCodeLaunch._prepare_environment(
        config or ClaudeCodeConfig(),
        workspace=WORKSPACE,
        parent={
            "PATH": "/usr/bin",
            "LANG": "en_US.UTF-8",
            "HTTPS_PROXY": "http://proxy",
            "CLAUDECODE": "1",
            "CLAUDE_CODE_ENTRYPOINT": "cli",
            "ANTHROPIC_API_KEY": "parent-secret",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://parent-collector",
            "AWS_SECRET_ACCESS_KEY": "other-secret",
            "CUSTOM": "custom",
        },
        **arguments,
    )


def test_environment_is_built_from_scratch() -> None:
    environment = _environment()

    assert environment["PATH"] == "/usr/bin"
    assert environment["LANG"] == "en_US.UTF-8"
    assert environment["HTTPS_PROXY"] == "http://proxy"
    assert environment["HOME"] == "/private/home"
    assert environment["TMPDIR"] == "/private/tmp"
    assert environment["CLAUDE_CONFIG_DIR"] == "/private/claude"
    for isolating in (
        "DISABLE_AUTOUPDATER",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
        "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS",
        "CLAUDE_AGENT_SDK_DISABLE_BUILTIN_AGENTS",
    ):
        assert environment[isolating] == "1"

    for leaked in (
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "ANTHROPIC_API_KEY",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "AWS_SECRET_ACCESS_KEY",
        "CUSTOM",
    ):
        assert leaked not in environment


def test_environment_inherits_only_requested_names_and_adds_configured_ones() -> None:
    environment = _environment(ClaudeCodeConfig(inherit_env=("CUSTOM",), env={"EXTRA": "1"}))

    assert environment["CUSTOM"] == "custom"
    assert environment["EXTRA"] == "1"


def test_environment_carries_endpoint_and_compaction_tuning() -> None:
    environment = _environment(
        ClaudeCodeConfig(compaction=ClaudeCodeAutoCompaction(percent=60, window=200_000)),
        base_url="https://gateway.example",
    )

    assert environment["ANTHROPIC_BASE_URL"] == "https://gateway.example"
    assert environment["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] == "60"
    assert environment["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "200000"
    assert "ANTHROPIC_BASE_URL" not in _environment()


def test_compaction_is_left_to_claude_code_unless_tuned_or_disabled() -> None:
    untouched = _environment()
    disabled = _environment(ClaudeCodeConfig(compaction=ClaudeCodeNoCompaction()))

    for environment in (untouched, disabled):
        assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in environment
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in environment


def test_no_telemetry_unless_configured() -> None:
    environment = _environment(trace_context={"traceparent": "00-aa-bb-01"})

    assert not [name for name in environment if name.startswith("OTEL_")]
    assert "CLAUDE_CODE_ENABLE_TELEMETRY" not in environment
    assert "TRACEPARENT" not in environment


def test_telemetry_is_configured_through_the_environment() -> None:
    environment = _environment(
        ClaudeCodeConfig(
            telemetry=ClaudeCodeTelemetry(
                endpoint="http://collector:4317",
                headers="authorization=Bearer abc",
                signals={"metrics", "logs", "traces"},
                log_prompts=True,
                resource_attributes={"team": "a b"},
            )
        ),
        trace_context={"traceparent": "00-aa-bb-01", "tracestate": "vendor=1"},
        resource_attributes={"draive.agent": "coder"},
    )

    assert environment["CLAUDE_CODE_ENABLE_TELEMETRY"] == "1"
    assert environment["OTEL_METRICS_EXPORTER"] == "otlp"
    assert environment["OTEL_LOGS_EXPORTER"] == "otlp"
    assert environment["OTEL_TRACES_EXPORTER"] == "otlp"
    assert environment["CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"] == "1"
    assert environment["OTEL_EXPORTER_OTLP_PROTOCOL"] == "grpc"
    assert environment["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector:4317"
    assert environment["OTEL_EXPORTER_OTLP_HEADERS"] == "authorization=Bearer abc"
    for interval in (
        "OTEL_METRIC_EXPORT_INTERVAL",
        "OTEL_LOGS_EXPORT_INTERVAL",
        "OTEL_TRACES_EXPORT_INTERVAL",
    ):
        assert environment[interval] == "2000"
    assert environment["OTEL_LOG_USER_PROMPTS"] == "1"
    assert "OTEL_LOG_TOOL_DETAILS" not in environment
    assert environment["TRACEPARENT"] == "00-aa-bb-01"
    assert environment["TRACESTATE"] == "vendor=1"
    assert environment["OTEL_RESOURCE_ATTRIBUTES"] == (
        "service.name=claude-code,team=a%20b,draive.agent=coder"
    )


def test_telemetry_exports_metrics_and_events_unless_told_otherwise() -> None:
    environment = _environment(ClaudeCodeConfig(telemetry=ClaudeCodeTelemetry()))

    assert environment["OTEL_METRICS_EXPORTER"] == "otlp"
    assert environment["OTEL_LOGS_EXPORTER"] == "otlp"
    assert "OTEL_TRACES_EXPORTER" not in environment  # a beta of Claude Code
    assert "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA" not in environment
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" not in environment


def test_telemetry_exports_only_the_signals_it_is_given() -> None:
    environment = _environment(
        ClaudeCodeConfig(
            telemetry=ClaudeCodeTelemetry(signals={"traces"}, export_interval_ms=500),
        ),
    )

    assert environment["OTEL_METRICS_EXPORTER"] == "none"
    assert environment["OTEL_LOGS_EXPORTER"] == "none"
    assert environment["OTEL_TRACES_EXPORTER"] == "otlp"
    assert environment["CLAUDE_CODE_ENHANCED_TELEMETRY_BETA"] == "1"
    assert environment["OTEL_TRACES_EXPORT_INTERVAL"] == "500"


def test_telemetry_continues_the_trace_unless_told_otherwise() -> None:
    context = {"traceparent": "00-aa-bb-01"}

    continued = _environment(
        ClaudeCodeConfig(telemetry=ClaudeCodeTelemetry()),
        trace_context=context,
    )
    alone = _environment(
        ClaudeCodeConfig(telemetry=ClaudeCodeTelemetry(propagate_trace=False)),
        trace_context=context,
    )

    assert continued["TRACEPARENT"] == "00-aa-bb-01"
    assert "TRACEPARENT" not in alone


def test_the_name_of_the_service_can_be_replaced_by_its_attributes() -> None:
    default = _environment(ClaudeCodeConfig(telemetry=ClaudeCodeTelemetry()))
    renamed = _environment(
        ClaudeCodeConfig(
            telemetry=ClaudeCodeTelemetry(resource_attributes={"service.name": "my-agents"})
        )
    )

    assert default["OTEL_RESOURCE_ATTRIBUTES"] == "service.name=claude-code"
    assert renamed["OTEL_RESOURCE_ATTRIBUTES"] == "service.name=my-agents"


@pytest.mark.parametrize("signals", [frozenset[str](), set[str]()])
def test_telemetry_without_a_signal_can_not_exist(signals: Any) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeTelemetry(signals=signals)


def test_telemetry_from_env_reads_the_standard_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "k=v")

    telemetry = ClaudeCodeTelemetry.from_env(signals={"traces"})

    assert telemetry.endpoint == "http://collector:4318"
    assert telemetry.protocol == "http/protobuf"
    assert telemetry.headers == "k=v"
    assert telemetry.signals == {"traces"}
    assert "k=v" not in repr(telemetry)  # headers carry credentials


def test_telemetry_from_env_without_variables_leaves_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)

    telemetry = ClaudeCodeTelemetry.from_env()

    assert telemetry.endpoint is Missing
    assert telemetry.protocol == "grpc"


@pytest.mark.parametrize(
    "make",
    [
        lambda: ClaudeCodeConfig(timeout=0),
        lambda: ClaudeCodeConfig(timeout=float("nan")),
        lambda: ClaudeCodeConfig(timeout=float("inf")),
        lambda: ClaudeCodeConfig(stop_grace=float("nan")),
        lambda: ClaudeCodeConfig(stop_grace=float("inf")),
        lambda: ClaudeCodeConfig(max_budget_usd=float("nan")),
        lambda: ClaudeCodeConfig(max_budget_usd=float("inf")),
        lambda: ClaudeCodeConfig(stop_grace=-1),
        lambda: ClaudeCodeConfig(stop_grace=0),
        lambda: ClaudeCodeConfig(max_turns=0),
        lambda: ClaudeCodeConfig(max_budget_usd=0),
        lambda: ClaudeCodeAutoCompaction(percent=0),
        lambda: ClaudeCodeAutoCompaction(percent=101),
        lambda: ClaudeCodeAutoCompaction(window=1000),
        lambda: ClaudeCodeConfig(additional_directories=("relative",)),
        lambda: ClaudeCodeConfig(plugin_directories=("relative",)),
        lambda: ClaudeCodeConfig(directory="relative"),
        lambda: ClaudeCodeTelemetry(export_interval_ms=0),
        lambda: ClaudeCodeConfig(inherit_env=("ANTHROPIC_API_KEY",)),
        lambda: ClaudeCodeConfig(inherit_env=("MCP_CONNECTION_NONBLOCKING",)),
        lambda: ClaudeCodeConfig(inherit_env=("HAIWAY_SUBPROCESS",)),
        *[
            (lambda name=name: ClaudeCodeConfig(env={name: "x"}))
            for name in (
                "CLAUDE_CODE_USE_BEDROCK",
                "CLAUDECODE",
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_BASE_URL",
                "DISABLE_TELEMETRY",
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                "HOME",
                "TMPDIR",
                "TRACEPARENT",
                "MCP_CONNECTION_NONBLOCKING",
                "HAIWAY_SUBPROCESS",
                "CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD",
            )
        ],
    ],
)
def test_invalid_configuration_can_not_be_created(make: Any) -> None:
    with pytest.raises(ValidationError):
        make()


def test_valid_configuration_is_created() -> None:
    ClaudeCodeConfig(
        max_turns=1,
        max_budget_usd=0.1,
        compaction=ClaudeCodeAutoCompaction(percent=50, window=100_000),
        env={"FAKE": "1"},
        directory="/project",
        additional_directories=("/data",),
    )


@pytest.mark.parametrize(
    "config",
    [
        ClaudeCodeConfig(),
        ClaudeCodeConfig(compaction=ClaudeCodeNoCompaction()),
        ClaudeCodeConfig(compaction=ClaudeCodeAutoCompaction(percent=40)),
        ClaudeCodeConfig(telemetry=ClaudeCodeTelemetry(signals={"traces", "logs"})),
    ],
)
def test_configuration_survives_serialization(config: ClaudeCodeConfig) -> None:
    # variants of a sum type are told apart by their tag
    assert ClaudeCodeConfig.from_mapping(config.to_mapping()) == config


def test_variants_of_compaction_are_distinct_after_serialization() -> None:
    disabled = ClaudeCodeConfig(compaction=ClaudeCodeNoCompaction())

    restored = ClaudeCodeConfig.from_mapping(disabled.to_mapping())

    assert isinstance(restored.compaction, ClaudeCodeNoCompaction)


def _launch(**arguments: Any) -> Any:
    return ClaudeCodeLaunch.of(
        arguments.pop("config", ClaudeCodeConfig()),
        binary="/bin/claude",
        prompt=({"type": "text", "text": "hello"},),
        workspace=WORKSPACE,
        **arguments,
    )


def test_launch_keeps_credentials_out_of_arguments_and_environment() -> None:
    launch = _launch(
        config=ClaudeCodeConfig(
            telemetry=ClaudeCodeTelemetry(headers="authorization=Bearer telemetry-secret")
        ),
        instructions="be brief",
        credential=ClaudeCodeApiKey(value="sk-ant-api03-secret"),
    )

    assert "sk-ant-api03-secret" not in " ".join(launch.arguments)
    assert "sk-ant-api03-secret" not in " ".join(launch.environment.values())
    assert launch.credential == ClaudeCodeApiKey(value="sk-ant-api03-secret")
    assert "sk-ant-api03-secret" not in repr(launch)
    assert "telemetry-secret" not in repr(launch)
    assert json.loads(launch.prompt) == {
        "type": "user",
        "message": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    }
    assert "\n" not in launch.prompt


def test_what_is_redacted_is_derived_from_the_credential_and_the_environment() -> None:
    launch = _launch(
        config=ClaudeCodeConfig(
            telemetry=ClaudeCodeTelemetry(headers="authorization=Bearer telemetry-secret")
        ),
        credential=ClaudeCodeApiKey(value="sk-ant-api03-secret"),
    )

    assert launch.redactions == ("sk-ant-api03-secret", "authorization=Bearer telemetry-secret")
    assert _launch().redactions == ()


def test_launch_does_not_carry_the_descriptor_in_its_environment() -> None:
    # added by the run from the launch, which is its only source
    launch = _launch(credential=ClaudeCodeOAuthToken(value="sk-ant-oat-token"))

    assert not [name for name in launch.environment if name.endswith("_FILE_DESCRIPTOR")]


def test_launch_without_credentials_has_none() -> None:
    assert _launch().credential is Missing


def test_credentials_describe_how_claude_code_receives_and_reports_them() -> None:
    key = ClaudeCodeApiKey(value="sk-ant-api03-k")
    token = ClaudeCodeOAuthToken(value="sk-ant-oat-t")

    assert key.descriptor == "CLAUDE_CODE_API_KEY_FILE_DESCRIPTOR"
    assert token.descriptor == "CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR"
    assert key.reported_source == "ANTHROPIC_API_KEY"
    assert token.reported_source == "none"


@pytest.mark.parametrize("credential", [ClaudeCodeApiKey, ClaudeCodeOAuthToken])
@pytest.mark.parametrize("value", ["", "k" * 4097])
def test_credentials_which_can_not_be_handed_over_can_not_exist(
    credential: Any,
    value: str,
) -> None:
    with pytest.raises(ValidationError):
        credential(value=value)


@pytest.mark.parametrize("credential", [ClaudeCodeApiKey, ClaudeCodeOAuthToken])
def test_credentials_never_show_their_value(credential: Any) -> None:
    assert "very-secret" not in repr(credential(value="very-secret"))
    assert "very-secret" not in str(credential(value="very-secret"))


_TOOLS_SERVER = {
    "type": "http",
    "url": "http://127.0.0.1:41234/mcp",
    "headers": {"Authorization": "Bearer bridge-token"},
}


def test_tools_server_is_added_to_the_mcp_config_and_allowed() -> None:
    config = ClaudeCodeConfig(mcp_servers={"docs": {"type": "http", "url": "https://docs"}})
    arguments = prepare_arguments(config)

    assert mcp_servers_of(config, tools_server=_TOOLS_SERVER) == {
        "docs": {"type": "http", "url": "https://docs"},
        "draive": _TOOLS_SERVER,
    }
    assert "--allowedTools" not in arguments
    assert rules_of(config, "allow", tools_server=_TOOLS_SERVER) == ["mcp__draive"]


def test_tools_server_is_allowed_next_to_scoped_file_tools() -> None:
    config = ClaudeCodeConfig(tools=("Read", "Grep", "Glob"))

    assert rules_of(config, "allow", tools_server=_TOOLS_SERVER) == [
        "Read(./**)",
        "Grep(./**)",
        "Glob(./**)",
        "mcp__draive",
    ]


def test_tools_server_is_allowed_next_to_explicit_allowed_tools() -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"),
        allowed_tools=("Read", "Bash(ls:*)"),
        disallowed_tools=("Bash(rm:*)",),
    )
    assert rules_of(config, "allow", tools_server=_TOOLS_SERVER) == [
        "Read",
        "Bash(ls:*)",
        "mcp__draive",
    ]
    assert "Bash(rm:*)" in rules_of(config, "deny", tools_server=_TOOLS_SERVER)
    assert mcp_servers_of(config, tools_server=_TOOLS_SERVER) == {"draive": _TOOLS_SERVER}


def test_tools_server_is_allowed_without_built_in_tools() -> None:
    config = ClaudeCodeConfig(tools=())

    assert rules_of(config, "allow", tools_server=_TOOLS_SERVER) == ["mcp__draive"]


def test_tools_server_is_added_to_a_configured_allowlist() -> None:
    settings = ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(settings={"allowedMcpServers": [{"serverName": "docs"}]}),
        tools_server=_TOOLS_SERVER,
        workspace=WORKSPACE,
    )

    assert {"serverName": "draive"} in settings["allowedMcpServers"]
    assert {"serverName": "docs"} in settings["allowedMcpServers"]
    # without the tools the configured allowlist is left as it is
    assert ClaudeCodeLaunch._prepare_settings(
        ClaudeCodeConfig(settings={"allowedMcpServers": [{"serverName": "docs"}]}),
        workspace=WORKSPACE,
    )["allowedMcpServers"] == [{"serverName": "docs"}]


def test_tools_server_name_is_reserved() -> None:
    with pytest.raises(ValueError, match="reserved"):
        _launch_of(
            ClaudeCodeConfig(mcp_servers={"draive": {"type": "http", "url": "https://other"}}),
            tools_server=_TOOLS_SERVER,
        )


def test_configured_draive_server_is_kept_without_tools_server() -> None:
    config = ClaudeCodeConfig(mcp_servers={"draive": {"type": "http", "url": "https://other"}})
    arguments = prepare_arguments(config)

    assert mcp_servers_of(config) == {"draive": {"type": "http", "url": "https://other"}}
    assert "--allowedTools" not in arguments
    assert rules_of(config, "allow") == []


def test_the_token_of_the_tools_server_is_redacted() -> None:
    launch = _launch_of(
        ClaudeCodeConfig(),
        tools_server=_TOOLS_SERVER,
        credential=ClaudeCodeApiKey(value="sk-ant-api03-secret"),
    )

    assert launch.redactions == ("sk-ant-api03-secret", "bridge-token")
    assert "bridge-token" not in " ".join(launch.arguments)
    assert "bridge-token" not in " ".join(launch.environment.values())
    assert "bridge-token" not in repr(launch)


_BRIDGE_VARIABLES = ("MCP_SDK_GENERATION", "MCP_PROTOCOL_NEGOTIATION", "NO_PROXY", "no_proxy")


@pytest.fixture
def _no_proxy_inherited(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _BRIDGE_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("_no_proxy_inherited")
def test_a_run_with_tools_negotiates_the_protocol_and_bypasses_proxies_for_loopback() -> None:
    environment = _launch_of(ClaudeCodeConfig(), tools_server=_TOOLS_SERVER).environment

    assert environment["MCP_SDK_GENERATION"] == "v2"
    assert environment["MCP_PROTOCOL_NEGOTIATION"] == "auto"
    assert environment["NO_PROXY"] == "127.0.0.1,localhost"
    assert environment["no_proxy"] == "127.0.0.1,localhost"


@pytest.mark.usefixtures("_no_proxy_inherited")
def test_the_pins_of_a_run_with_tools_win_over_the_configured_environment() -> None:
    config = ClaudeCodeConfig(
        env={"MCP_PROTOCOL_NEGOTIATION": "legacy", "MCP_SDK_GENERATION": "v1"},
        inherit_env=("MCP_SDK_GENERATION",),
    )

    environment = _launch_of(config, tools_server=_TOOLS_SERVER).environment

    assert environment["MCP_PROTOCOL_NEGOTIATION"] == "auto"
    assert environment["MCP_SDK_GENERATION"] == "v2"


@pytest.mark.usefixtures("_no_proxy_inherited")
@pytest.mark.parametrize(
    ("inherited", "configured", "expected"),
    [
        (
            {"NO_PROXY": "corp.example"},
            {},
            {
                "NO_PROXY": "corp.example,127.0.0.1,localhost",
                "no_proxy": "corp.example,127.0.0.1,localhost",
            },
        ),
        (
            {},
            {"no_proxy": "localhost"},
            {"NO_PROXY": "localhost,127.0.0.1", "no_proxy": "localhost,127.0.0.1"},
        ),
        (
            {"no_proxy": "corp.example"},
            {"no_proxy": "127.0.0.1, LOCALHOST"},
            {"NO_PROXY": "127.0.0.1, LOCALHOST", "no_proxy": "127.0.0.1, LOCALHOST"},
        ),
        (
            {"NO_PROXY": "", "no_proxy": "corp.example"},
            {},
            {
                "NO_PROXY": "corp.example,127.0.0.1,localhost",
                "no_proxy": "corp.example,127.0.0.1,localhost",
            },
        ),
        (
            {"NO_PROXY": "a.example"},
            {"no_proxy": "b.example"},
            {
                "NO_PROXY": "a.example,127.0.0.1,localhost",
                "no_proxy": "b.example,127.0.0.1,localhost",
            },
        ),
        (
            {"NO_PROXY": ""},
            {},
            {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
        ),
    ],
    ids=["inherited", "configured", "present", "empty-seeded", "both", "empty"],
)
def test_the_loopback_proxy_bypass_seeds_a_missing_variable_from_the_other(
    monkeypatch: pytest.MonkeyPatch,
    inherited: dict[str, str],
    configured: dict[str, str],
    expected: dict[str, str],
) -> None:
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)

    environment = _launch_of(
        ClaudeCodeConfig(env=configured), tools_server=_TOOLS_SERVER
    ).environment

    assert {name: environment[name] for name in expected} == expected


@pytest.mark.usefixtures("_no_proxy_inherited")
@pytest.mark.parametrize(
    ("inherited", "configured", "expected"),
    [
        (
            {},
            {"NO_PROXY": "corp.example"},
            {
                "NO_PROXY": "corp.example,127.0.0.1,localhost",
                "no_proxy": "corp.example,127.0.0.1,localhost",
            },
        ),
        (
            {"no_proxy": "a.example"},
            {"NO_PROXY": "b.example"},
            {
                "NO_PROXY": "b.example,127.0.0.1,localhost",
                "no_proxy": "a.example,127.0.0.1,localhost",
            },
        ),
        (
            {"NO_PROXY": "a.example"},
            {"no_proxy": ""},
            {
                "NO_PROXY": "a.example,127.0.0.1,localhost",
                "no_proxy": "a.example,127.0.0.1,localhost",
            },
        ),
        (
            {},
            {"MCP_PROTOCOL_NEGOTIATION": "legacy"},
            {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
        ),
    ],
    ids=["no-proxy", "over-inherited", "empty", "negotiation"],
)
def test_the_settings_environment_can_not_undo_the_pins_nor_the_proxy_bypass(
    monkeypatch: pytest.MonkeyPatch,
    inherited: dict[str, str],
    configured: dict[str, str],
    expected: dict[str, str],
) -> None:
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)

    launch = _launch_of(
        ClaudeCodeConfig(settings={"env": {"MY_SETTING": "value", **configured}}),
        tools_server=_TOOLS_SERVER,
    )

    assert launch.settings["env"] == {
        "MY_SETTING": "value",
        "MCP_SDK_GENERATION": "v2",
        "MCP_PROTOCOL_NEGOTIATION": "auto",
        **expected,
    }


@pytest.mark.usefixtures("_no_proxy_inherited")
@pytest.mark.parametrize(
    ("environment", "tools_server"),
    [
        ({"MY_SETTING": "value"}, _TOOLS_SERVER),
        ({"NO_PROXY": "corp.example", "MCP_PROTOCOL_NEGOTIATION": "legacy"}, None),
    ],
    ids=["unrelated", "without-tools"],
)
def test_the_settings_environment_is_kept_when_it_can_undo_nothing(
    environment: dict[str, str],
    tools_server: Any,
) -> None:
    launch = _launch_of(
        ClaudeCodeConfig(settings={"env": environment}),
        tools_server=tools_server,
    )

    assert launch.settings["env"] == environment


@pytest.mark.usefixtures("_no_proxy_inherited")
def test_a_run_without_tools_gets_neither_the_pins_nor_the_proxy_bypass() -> None:
    launch = _launch_of(ClaudeCodeConfig())

    assert not set(_BRIDGE_VARIABLES) & set(launch.environment)
    assert "mcpServers" not in launch.initialize_request()


_CONFIGURED_SERVERS = {"docs": {"type": "http", "url": "https://mcp.example.com/mcp"}}


@pytest.mark.usefixtures("_no_proxy_inherited")
def test_a_run_with_configured_servers_negotiates_the_protocol_without_the_proxy_bypass() -> None:
    launch = _launch_of(
        ClaudeCodeConfig(
            mcp_servers=_CONFIGURED_SERVERS,
            settings={"env": {"NO_PROXY": "a", "MCP_PROTOCOL_NEGOTIATION": "legacy"}},
        )
    )

    assert launch.environment["MCP_SDK_GENERATION"] == "v2"
    assert launch.environment["MCP_PROTOCOL_NEGOTIATION"] == "auto"
    assert "NO_PROXY" not in launch.environment
    assert "no_proxy" not in launch.environment
    assert launch.settings["env"] == {"NO_PROXY": "a", "MCP_PROTOCOL_NEGOTIATION": "legacy"}


@pytest.mark.usefixtures("_no_proxy_inherited")
@pytest.mark.parametrize(
    ("inherited", "configured"),
    [
        ({}, {"MCP_PROTOCOL_NEGOTIATION": "legacy", "MCP_SDK_GENERATION": "v1"}),
        ({"MCP_PROTOCOL_NEGOTIATION": "legacy", "MCP_SDK_GENERATION": "v1"}, {}),
    ],
    ids=["configured", "inherited"],
)
def test_the_environment_of_a_run_with_configured_servers_overrides_the_pins(
    monkeypatch: pytest.MonkeyPatch,
    inherited: dict[str, str],
    configured: dict[str, str],
) -> None:
    for name, value in inherited.items():
        monkeypatch.setenv(name, value)

    environment = _launch_of(
        ClaudeCodeConfig(
            mcp_servers=_CONFIGURED_SERVERS,
            env=configured,
            inherit_env=tuple(inherited),
        )
    ).environment

    assert environment["MCP_PROTOCOL_NEGOTIATION"] == "legacy"
    assert environment["MCP_SDK_GENERATION"] == "v1"


@pytest.mark.parametrize("tools", [("Bash",), ("Bash", "Read")])
def test_the_tools_server_adds_nothing_to_the_sandbox(tools: tuple[str, ...]) -> None:
    config = ClaudeCodeConfig(tools=tools)

    with_tools = settings_of(config, tools_server=_TOOLS_SERVER)
    without = settings_of(config)

    assert with_tools["sandbox"] == without["sandbox"]


SHORT = f"/tmp/drv-{os.getuid()}/abcd1234"


def test_sandboxed_bash_gets_a_short_private_temporary_directory() -> None:
    config = ClaudeCodeConfig(tools=("Bash",))
    workspace = ClaudeCodeWorkspace(
        runs="/runs",
        root="/var/folders/long/root",
        directory="/work",
        sandbox_temporary=SHORT,
        launch=launch_at("/var/folders/long/root/launch"),
    )

    environment = ClaudeCodeLaunch._prepare_environment(config, workspace=workspace)
    settings = ClaudeCodeLaunch._prepare_settings(config, workspace=workspace)
    uid = os.getuid()

    assert environment["CLAUDE_CODE_TMPDIR"] == SHORT
    assert environment["TMPDIR"] == "/var/folders/long/root/tmp"  # the process keeps its own
    filesystem = settings["sandbox"]["filesystem"]
    parent = os.path.dirname(SHORT)
    assert filesystem["denyRead"] == _unique(
        os.sep,
        "/runs",
        *_private_parent(),
        HOME,
        f"/tmp/claude-{uid}",
        f"/private/tmp/claude-{uid}",
        parent,
        os.path.realpath(parent),
    )
    # the own one stays readable
    assert {SHORT, os.path.realpath(SHORT)} <= set(filesystem["allowRead"])
    assert filesystem["denyWrite"][:2] == ["/tmp/claude", "/private/tmp/claude"]
    # the parent of the short directories is not denied: Claude Code orders denied writes after
    # allowed ones, so denying it would deny writing the own short directory too
    assert not any(path.endswith(f"drv-{uid}") for path in filesystem["denyWrite"])


def test_the_shared_temporary_directories_are_denied_next_to_the_configured_ones() -> None:
    config = ClaudeCodeConfig(
        tools=("Bash",), sandbox=ClaudeCodeSandbox(denied_reads=("/a",), denied_writes=("/b",))
    )
    workspace = ClaudeCodeWorkspace(
        runs="/runs",
        root="/run",
        directory="/work",
        sandbox_temporary=SHORT,
        launch=launch_at("/run/launch"),
    )

    filesystem = ClaudeCodeLaunch._prepare_settings(config, workspace=workspace)["sandbox"][
        "filesystem"
    ]

    assert filesystem["denyRead"][0] == "/a"
    assert filesystem["denyWrite"][0] == "/b"
    assert filesystem["denyWrite"][:3] == ["/b", "/tmp/claude", "/private/tmp/claude"]


def test_without_the_sandbox_the_temporary_directory_stays_within_the_run() -> None:
    config = ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox())
    workspace = ClaudeCodeWorkspace(
        runs="/runs", root="/run/root", directory="/work", launch=launch_at("/run/root/launch")
    )

    environment = ClaudeCodeLaunch._prepare_environment(config, workspace=workspace)

    assert environment["CLAUDE_CODE_TMPDIR"] == "/run/root/tmp" == environment["TMPDIR"]
    assert "sandbox" not in ClaudeCodeLaunch._prepare_settings(config, workspace=WORKSPACE)


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_TMPDIR",
        "OTEL_X",
        "HOME",
        "NODE_OPTIONS",
        "HAIWAY_SUBPROCESS",
    ],
)
def test_reserved_variables_are_refused_by_env_and_by_the_env_of_settings(name: str) -> None:
    with pytest.raises(ValidationError, match="reserved"):
        ClaudeCodeConfig(env={name: "x"})

    with pytest.raises(ValidationError, match="reserved"):
        ClaudeCodeConfig(settings={"env": {name: "x"}})


def test_the_variables_of_the_process_marker_are_refused() -> None:
    for name in SubprocessMarker.fresh().environment:
        with pytest.raises(ValidationError, match="reserved"):
            ClaudeCodeConfig(inherit_env=(name,))


@pytest.mark.parametrize("name", ["", "1NAME", "A-B", "NAME; echo BAD", "A B", "NAME\nBAD"])
def test_environment_variable_names_are_shell_identifiers(name: str) -> None:
    with pytest.raises(ValidationError, match="shell identifiers"):
        ClaudeCodeConfig(env={name: "x"})

    with pytest.raises(ValidationError, match="shell identifiers"):
        ClaudeCodeConfig(inherit_env=(name,))

    with pytest.raises(ValidationError, match="shell identifiers"):
        ClaudeCodeConfig(settings={"env": {name: "x"}})


@pytest.mark.parametrize("value", ["text", ["A"], {"A": 1}, {"A": None}])
def test_the_env_of_settings_is_a_mapping_of_names_to_strings(value: Any) -> None:
    with pytest.raises(ValidationError, match="mapping of names to strings"):
        ClaudeCodeConfig(settings={"env": value})


def test_unreserved_variables_of_the_env_of_settings_are_passed() -> None:
    config = ClaudeCodeConfig(settings={"env": {"MY_SETTING": "value"}})

    assert ClaudeCodeLaunch._prepare_settings(config, workspace=WORKSPACE)["env"] == {
        "MY_SETTING": "value"
    }


@pytest.mark.parametrize("linux", [False, True])
def test_the_environment_is_not_scrubbed_by_claude_code_and_servers_get_no_credentials(
    monkeypatch: pytest.MonkeyPatch,
    linux: bool,
) -> None:
    _on_linux(monkeypatch, linux)
    environment = ClaudeCodeLaunch._prepare_environment(
        ClaudeCodeConfig(), workspace=WORKSPACE, parent={}
    )

    # on no platform - Claude Code forces the permission mode to `default` while it is set
    assert "CLAUDE_CODE_SUBPROCESS_ENV_SCRUB" not in environment
    assert environment["CLAUDE_CODE_MCP_ALLOWLIST_ENV"] == "1"
    for name in ("CLAUDE_CODE_SUBPROCESS_ENV_SCRUB", "CLAUDE_CODE_MCP_ALLOWLIST_ENV"):
        with pytest.raises(ValidationError, match="reserved"):
            ClaudeCodeConfig(env={name: "0"})  # no configuration lifts it


def _hidden(root: str, allowed: Sequence[str], path: str) -> bool:
    pathspec = pytest.importorskip("pathspec")
    patterns = rules_module.hidden_patterns(root, allowed)
    # rules write absolute paths with a double slash, gitignore patterns with one
    spec = pathspec.GitIgnoreSpec.from_lines([pattern[1:] for pattern in patterns])
    return bool(spec.match_file(path.lstrip("/")))


@pytest.mark.parametrize(
    ("path", "hidden"),
    [
        ("/home/u/.ssh/id_rsa", True),
        ("/home/u/secret.txt", True),
        ("/home/u/proj", False),  # the way to the allowed one, a directory
        ("/home/u/proj/other/f", True),
        ("/home/u/proj/app2/f", True),
        ("/home/u/pro/f", True),
        ("/home/u/projx/f", True),
        ("/home/u/proj/note.txt", True),
        ("/home/u/proj/app/src/main.py", False),
        ("/home/u/proj/app/.hidden", False),
        ("/home/u/work/f", False),
        ("/home/u/work", False),
        ("/home/u/workshop/f", True),
        ("/home/u/wor/f", True),
    ],
)
def test_hidden_paths_leave_the_allowed_ones_reachable(path: str, hidden: bool) -> None:
    allowed = ["/home/u/proj/app", "/home/u/work"]

    assert _hidden("/home/u", allowed, path) is hidden


@pytest.mark.parametrize("name", ["projéct", "projÉct", "proj\u4e2d", "proj\U0001f600"[:4] + "ß"])
def test_a_non_ascii_allowed_name_is_not_hidden(name: str) -> None:
    allowed = [f"/home/user/{name}"]

    assert _hidden("/home/user", allowed, f"/home/user/{name}/file") is False
    assert _hidden("/home/user", allowed, "/home/user/other/file") is True


def test_case_insensitive_sibling_rules_keep_usr_and_users_reachable() -> None:
    import re

    pathspec = pytest.importorskip("pathspec")
    patterns = rules_module.hidden_patterns("/", ("/usr", "/Users/user/work"))
    spec = pathspec.GitIgnoreSpec.from_lines([pattern[1:] for pattern in patterns])
    for rule in spec.patterns:
        if rule.regex is not None:
            expression = re.compile(rule.regex.pattern, re.IGNORECASE)
            assert expression.search("Users/user/work/inside.txt") is None
            assert expression.search("usr/bin/cat") is None


def test_hidden_names_never_generate_navigation_components() -> None:
    patterns = rules_module.hidden_patterns("/home/user", ("/home/user/..workspace",))

    for path in ("//home/user/.", "//home/user/.."):
        assert path not in patterns
        assert f"{path}/**" not in patterns


def test_a_hidden_directory_without_allowed_ones_is_denied_as_a_whole() -> None:
    patterns = rules_module.hidden_patterns("/tmp/hidden", ["/other"])

    assert patterns == ("//tmp/hidden/**", "//tmp/hidden")


def test_no_shared_path_which_does_not_exist_is_denied_on_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # every process creates a stub in place of a denied path which does not exist, and removes it
    _on_linux(monkeypatch, True)
    config = ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeSandbox(denied_writes=("/b",)))

    filesystem = ClaudeCodeLaunch._prepare_settings(config, workspace=WORKSPACE)["sandbox"][
        "filesystem"
    ]

    assert filesystem["denyWrite"] == ["/b"]


@pytest.mark.parametrize("missing", ["bwrap", "socat"])
def test_a_sandbox_without_its_tools_on_the_path_is_refused_on_linux(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing: str,
) -> None:
    _on_linux(monkeypatch, True)
    for tool in ("bwrap", "socat"):
        if tool != missing:
            executable = tmp_path / tool
            executable.write_text("#!/bin/sh\n")
            executable.chmod(0o755)

    config = ClaudeCodeConfig(tools=("Bash",))

    with pytest.raises(ClaudeCodeUnavailable, match=f"needs '{missing}'"):
        ClaudeCodeLaunch._verify_sandbox(config, {"PATH": str(tmp_path)})

    executable = tmp_path / missing
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    ClaudeCodeLaunch._verify_sandbox(config, {"PATH": str(tmp_path)})  # found now


@pytest.mark.parametrize(
    ("config", "linux"),
    (
        (ClaudeCodeConfig(tools=("Bash",)), False),
        (ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()), True),
        (ClaudeCodeConfig(tools=("Read",)), True),
        (ClaudeCodeConfig(tools=("Bash",), settings={"sandbox": {"enabled": False}}), True),
    ),
)
def test_tools_of_the_sandbox_are_not_needed_where_there_is_none(
    monkeypatch: pytest.MonkeyPatch,
    config: ClaudeCodeConfig,
    linux: bool,
) -> None:
    _on_linux(monkeypatch, linux)

    ClaudeCodeLaunch._verify_sandbox(config, {"PATH": "/nowhere"})


def test_commands_write_a_home_of_their_own_and_never_the_one_of_the_process() -> None:
    config = ClaudeCodeConfig(
        tools=("Bash",), sandbox=ClaudeCodeSandbox(allowed_writes=("/draive-data",))
    )
    workspace = ClaudeCodeWorkspace(
        runs="/runs", root="/run", directory="/run/work", launch=launch_at("/run/launch")
    )

    filesystem = settings_of(config, workspace=workspace)["sandbox"]["filesystem"]

    assert filesystem["allowWrite"] == ["/draive-data", "/run/shell-home"]
    # nothing else of the run is writable, neither the home of the process nor its configuration
    assert "/run/home" not in filesystem["allowWrite"]
    assert "/run/claude" not in filesystem["allowWrite"]
    assert "/run" not in filesystem["allowWrite"]
    # no list of files to guard, the home of the process is not writable at all
    assert not any(path.startswith("/run/home") for path in filesystem["denyWrite"])
    # readable as well, otherwise the writes land and the commands can not list them
    assert "/run/shell-home" in filesystem["allowRead"]


def test_the_home_of_commands_is_writable_by_the_spellings_of_its_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_module, "_root_links", lambda: ())  # the links of the machine
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "real").mkdir()
    workspace = ClaudeCodeWorkspace(
        runs="/runs", root=str(link), directory="/work", launch=launch_at(str(link / "launch"))
    )

    filesystem = settings_of(ClaudeCodeConfig(tools=("Bash",)), workspace=workspace)["sandbox"][
        "filesystem"
    ]

    assert filesystem["allowWrite"] == [
        str(link / "shell-home"),
        str(tmp_path / "real" / "shell-home"),
    ]


def test_sandboxed_commands_get_their_home_from_a_file_of_the_launch() -> None:
    workspace = ClaudeCodeWorkspace(
        runs="/runs",
        root="/run dir/it's",
        directory="/work",
        launch=launch_at("/run dir/it's/launch"),
    )
    config = ClaudeCodeConfig(tools=("Bash",))

    files = launch_files(config, workspace=workspace)
    environment = ClaudeCodeLaunch._prepare_environment(config, workspace=workspace)

    # the home applies to the sandboxed commands only, the excluded ones run outside of the sandbox
    quoted = "'/run dir/it'\"'\"'s/shell-home'"
    assert files["shell-environment.sh"] == (
        "unset -- CLAUDE_CODE_MESSAGING_TOKEN CLAUDE_CONFIG_DIR CLAUDE_SECURESTORAGE_CONFIG_DIR"
        " OTEL_EXPORTER_OTLP_HEADERS ANTHROPIC_BASE_URL\n"
        f'if [ "${{SANDBOX_RUNTIME-}}" = 1 ]; then export HOME={quoted}; fi\n'
    )
    assert environment["CLAUDE_ENV_FILE"] == "/run dir/it's/launch/shell-environment.sh"
    # the process keeps its own home
    assert environment["HOME"] == "/run dir/it's/home"


@pytest.mark.parametrize(
    "config",
    (
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()),
        ClaudeCodeConfig(tools=("Read",)),
        ClaudeCodeConfig(tools=("Bash",), settings={"sandbox": {"enabled": False}}),
    ),
    ids=("no_sandbox", "no_bash", "sandbox_disabled"),
)
def test_shell_environment_is_prepared_for_bash(config: ClaudeCodeConfig) -> None:
    workspace = ClaudeCodeWorkspace(
        runs="/runs", root="/run", directory="/work", launch=launch_at("/run/launch")
    )
    files = launch_files(config, workspace=workspace)
    environment = ClaudeCodeLaunch._prepare_environment(config, workspace=workspace)

    if "Bash" in config.tools:
        assert "shell-environment.sh" in files
        assert environment["CLAUDE_ENV_FILE"] == "/run/launch/shell-environment.sh"
    else:
        assert "shell-environment.sh" not in files
        assert "CLAUDE_ENV_FILE" not in environment


def test_the_file_of_the_shell_environment_is_not_settable() -> None:
    with pytest.raises(ValidationError, match="reserved"):
        ClaudeCodeConfig(env={"CLAUDE_ENV_FILE": "/tmp/mine"})  # nosec: B108


def test_the_home_is_not_writable_without_the_sandbox_or_bash() -> None:
    workspace = ClaudeCodeWorkspace(
        runs="/runs", root="/run", directory="/run/work", launch=launch_at("/run/launch")
    )

    unsandboxed = settings_of(
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox()), workspace=workspace
    )
    without_bash = settings_of(ClaudeCodeConfig(tools=("Read",)), workspace=workspace)

    assert "sandbox" not in unsandboxed
    assert "sandbox" not in without_bash


@pytest.mark.parametrize(
    "schema",
    [{}, {"type": "string"}, {"properties": {"name": {"type": "string"}}}, {"type": ["object"]}],
)
def test_output_schema_has_to_describe_an_object(schema: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConfig(output_schema=schema)


def test_output_schema_of_any_size_is_accepted() -> None:
    # the schema reaches the process with the initialization, not as an argument
    schema = {"type": "object", "description": "x" * 300_000}

    assert ClaudeCodeConfig(output_schema=schema).output_schema == schema


PLUGIN = f"{HOME}/plugins/review"


def test_plugin_directories_within_the_home_are_readable_and_never_writable() -> None:
    config = ClaudeCodeConfig(tools=("Read", "Edit", "Bash"), plugin_directories=(PLUGIN,))

    filesystem = ClaudeCodeLaunch._prepare_settings(config, workspace=WORKSPACE)["sandbox"][
        "filesystem"
    ]

    assert HOME in filesystem["denyRead"]
    assert PLUGIN in filesystem["allowRead"]
    assert PLUGIN not in filesystem["allowWrite"]
    denied = set(denials_of(config, workspace=WORKSPACE))
    assert f"Read(/{PLUGIN}/**)" not in denied
    assert f"Read(/{PLUGIN})" not in denied
    assert any(rule.startswith(f"Read(/{HOME}/[") for rule in denied), denied
    allowed = rules_of(config, "allow", workspace=WORKSPACE)
    assert f"Read(/{PLUGIN}/**)" in allowed
    assert f"Edit(/{PLUGIN}/**)" not in allowed


def test_default_allowed_tools_widen_the_read_only_tools_only() -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Grep", "Glob", "Edit", "Write", "Bash"),
        additional_directories=("/data",),
        plugin_directories=(PLUGIN,),
        sandbox=ClaudeCodeSandbox(allowed_reads=("/toolchain",)),
    )

    allowed = set(config.default_allowed_tools)

    for tool in ("Read", "Grep", "Glob"):
        for directory in ("/data", PLUGIN, "/toolchain"):
            assert f"{tool}(/{directory}/**)" in allowed
    assert "Edit(//data/**)" in allowed
    assert f"Edit(/{PLUGIN}/**)" not in allowed
    assert "Edit(//toolchain/**)" not in allowed
    assert "Bash" in allowed


def test_default_allowed_tools_without_the_sandbox_ignore_its_reads() -> None:
    config = ClaudeCodeConfig(
        tools=("Read",),
        plugin_directories=(PLUGIN,),
        sandbox=ClaudeCodeNoSandbox(),
    )

    allowed = set(config.default_allowed_tools)

    assert f"Read(/{PLUGIN}/**)" in allowed
    assert not any("toolchain" in rule for rule in allowed)


def test_configured_permissions_extend_the_derived_rules_and_keep_other_keys() -> None:
    config = ClaudeCodeConfig(
        tools=("Read",),
        disallowed_tools=("Bash(rm:*)",),
        settings={
            "permissions": {
                "deny": ["Read(//x/**)"],
                "allow": ["Bash(ls:*)"],
                "ask": ["Bash(git push:*)"],
            }
        },
    )

    permissions = settings_of(config)["permissions"]

    assert permissions["deny"] == ["Bash(rm:*)", "Read(//x/**)"]  # the derived come first
    assert permissions["allow"] == ["Read(./**)", "Bash(ls:*)"]
    assert permissions["ask"] == ["Bash(git push:*)"]
    assert permissions["defaultMode"] == "dontAsk"  # of the configuration
    # the denials hiding the sandbox are not rules of the settings, Claude Code would apply them
    # to the commands of the sandbox as well
    assert not set(denials_of(config)) & set(permissions["deny"])


def test_configured_rules_already_derived_are_not_repeated() -> None:
    config = ClaudeCodeConfig(
        tools=("Read",),
        disallowed_tools=("Bash(rm:*)", "Bash(rm:*)"),
        settings={"permissions": {"deny": ["Bash(rm:*)", "Read(//x/**)"], "allow": ["Read(./**)"]}},
    )

    permissions = settings_of(config)["permissions"]

    assert permissions["deny"] == ["Bash(rm:*)", "Read(//x/**)"]
    assert permissions["allow"] == ["Read(./**)"]


def test_configured_permissions_are_kept_when_no_rule_is_derived() -> None:
    config = ClaudeCodeConfig(settings={"permissions": {"deny": ["Read(//x/**)"]}})

    assert settings_of(config)["permissions"] == {
        "deny": ["Read(//x/**)"],
        "defaultMode": "dontAsk",
    }
    assert settings_of(ClaudeCodeConfig())["permissions"] == {"defaultMode": "dontAsk"}


def _hidden_variables(config: ClaudeCodeConfig) -> list[str]:
    credentials = settings_of(config)["sandbox"]["credentials"]
    assert all(entry["mode"] == "deny" for entry in credentials["envVars"])
    return [entry["name"] for entry in credentials["envVars"]]


def test_sandboxed_commands_do_not_see_the_inherited_variables_nor_those_of_claude() -> None:
    config = ClaudeCodeConfig(
        tools=("Bash",),
        inherit_env=("SERVICE_TOKEN", "SHARED_NAME", "OTHER_VALUE"),
        env={"SHARED_NAME": "for the commands", "COMMAND_SECRET": "for the commands"},
    )

    # the inherited ones the commands are not given as `env`, and the ones of Claude Code
    assert _hidden_variables(config) == [
        "SERVICE_TOKEN",
        "OTHER_VALUE",
        "CLAUDE_CODE_MESSAGING_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_SECURESTORAGE_CONFIG_DIR",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "ANTHROPIC_BASE_URL",
    ]
    assert _hidden_variables(ClaudeCodeConfig(tools=("Bash",))) == [
        "CLAUDE_CODE_MESSAGING_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_SECURESTORAGE_CONFIG_DIR",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "ANTHROPIC_BASE_URL",
    ]


def test_configured_hidden_variables_are_added_to_the_derived_ones() -> None:
    config = ClaudeCodeConfig(
        tools=("Bash",),
        inherit_env=("SERVICE_TOKEN",),
        settings={
            "sandbox": {
                "credentials": {
                    "envVars": [
                        {"name": "SERVICE_TOKEN", "mode": "deny"},
                        {"name": "EXTRA_SECRET", "mode": "deny"},
                    ]
                }
            }
        },
    )

    assert _hidden_variables(config) == [
        "SERVICE_TOKEN",
        "CLAUDE_CODE_MESSAGING_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_SECURESTORAGE_CONFIG_DIR",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "ANTHROPIC_BASE_URL",
        "EXTRA_SECRET",
    ]


def test_no_variables_are_hidden_without_the_sandbox() -> None:
    for config in (
        ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeNoSandbox(), inherit_env=("A_TOKEN",)),
        ClaudeCodeConfig(tools=("Read",), inherit_env=("A_TOKEN",)),
    ):
        assert "sandbox" not in settings_of(config)


@pytest.mark.usefixtures("_no_proxy_inherited")
def test_a_run_with_skills_and_no_tools_gets_the_server_the_pins_and_the_bundled_skills_off() -> (
    None
):
    config = ClaudeCodeConfig(skills=[_SKILL])
    launch = _launch_of(config, tools_server=_TOOLS_SERVER)

    assert launch.initialize_request()["mcpServers"] == {"draive": _TOOLS_SERVER}
    assert launch.environment["MCP_SDK_GENERATION"] == "v2"
    assert launch.environment["MCP_PROTOCOL_NEGOTIATION"] == "auto"
    assert launch.environment["CLAUDE_CODE_DISABLE_BUNDLED_SKILLS"] == "1"


# TDS-002 FR-60 until the live check of FR-61 is recorded: the flag is passed exactly when no
# plugin directory is configured, with skills or without
@pytest.mark.parametrize(
    ("config", "passed"),
    [
        (ClaudeCodeConfig(), True),
        (ClaudeCodeConfig(skills=[_SKILL]), True),
        (ClaudeCodeConfig(plugin_directories=["/plugins/p"]), False),
        (ClaudeCodeConfig(skills=[_SKILL], plugin_directories=["/plugins/p"]), False),
    ],
    ids=["plain", "skills", "plugins", "skills-and-plugins"],
)
def test_slash_commands_are_disabled_exactly_when_no_plugin_directory_is_configured(
    config: ClaudeCodeConfig,
    passed: bool,
) -> None:
    assert ("--disable-slash-commands" in prepare_arguments(config)) is passed


def test_the_configuration_without_skills_round_trips_and_one_with_skills_has_no_json() -> None:
    assert ClaudeCodeConfig.from_json(ClaudeCodeConfig().to_json()) == ClaudeCodeConfig()
    with pytest.raises(ValueError):
        ClaudeCodeConfig(skills=[_SKILL]).to_json()
