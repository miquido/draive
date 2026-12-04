import math
from collections.abc import Mapping
from typing import Any

import pytest
from haiway import BasicValue, ValidationError

from draive.codex.config import (
    CodexConfig,
    CodexExternalSandbox,
    CodexIsolatedProject,
    CodexNoSandbox,
    CodexProjectContext,
    CodexProjectInstructions,
    CodexReadOnlySandbox,
    CodexSandboxing,
    CodexTrustedProject,
    CodexWorkspaceSandbox,
)


@pytest.mark.parametrize("field", ["threadId", "path", "history", "ephemeral", "cwd"])
def test_thread_options_cannot_replace_managed_session_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(thread_options={field: "other"})


def test_thread_options_cannot_carry_configuration() -> None:
    with pytest.raises(ValidationError):
        CodexConfig(thread_options={"config": {"project_doc_max_bytes": 0}})


def test_thread_options_cannot_replace_developer_instructions() -> None:
    # the session hash covers the instructions of the agent, which this key would override
    with pytest.raises(ValidationError, match="developer instructions"):
        CodexConfig(thread_options={"developerInstructions": "override"})


@pytest.mark.parametrize("summary", ["auto", "concise", "detailed", "none", None])
def test_reasoning_summary_accepts_native_values(summary: Any) -> None:
    assert CodexConfig(reasoning_summary=summary).reasoning_summary == summary


@pytest.mark.parametrize("summary", ["verbose", ""])
def test_reasoning_summary_rejects_other_values(summary: Any) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(reasoning_summary=summary)


def test_output_schema_defaults_to_none() -> None:
    assert CodexConfig().output_schema is None
    assert CodexConfig(output_schema={"type": "object"}).output_schema == {"type": "object"}


@pytest.mark.parametrize("field", ["threadId", "cwd"])
def test_turn_options_cannot_redirect_the_run(field: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(turn_options={field: "other"})


def test_dotted_settings_override_nested_defaults_without_duplicate_toml_keys() -> None:
    options = CodexConfig(settings={"features.view_image": True}).options()
    features = options["features"]
    assert isinstance(features, Mapping)
    assert features["view_image"] is True
    assert features["shell_tool"] is False
    assert "features.view_image" not in options


def test_bare_configuration_disables_interactive_tools() -> None:
    options = CodexConfig().options()
    assert options["tools"] == {
        "update_plan": {"enabled": False},
        "experimental_request_user_input": {"enabled": False},
    }


def test_sandbox_policies() -> None:
    assert CodexReadOnlySandbox(network_access=True).policy() == {
        "type": "readOnly",
        "networkAccess": True,
    }
    sandbox = CodexWorkspaceSandbox(writable_roots=("/work",))
    assert sandbox.mode == "workspace-write"
    assert sandbox.policy(temporary="/tmp/run") == {  # nosec: B108
        "type": "workspaceWrite",
        "writableRoots": ["/work", "/tmp/run"],  # nosec: B108
        "networkAccess": False,
        "excludeSlashTmp": True,
        "excludeTmpdirEnvVar": True,  # the one of the app-server is never writable
    }
    assert sandbox.policy(home="/home", temporary="/tmp/run")["writableRoots"] == [  # nosec: B108
        "/work",
        "/home",
        "/tmp/run",  # nosec: B108
    ]
    excluding = CodexWorkspaceSandbox(writable_roots=("/work",), exclude_tmpdir=True)
    assert excluding.policy(home="/home", temporary="/tmp/run")["writableRoots"] == [  # nosec: B108
        "/work",
        "/home",
    ]
    assert excluding.policy(temporary="/tmp/run")["excludeTmpdirEnvVar"] is True  # nosec: B108
    assert CodexExternalSandbox().policy() == {
        "type": "externalSandbox",
        "networkAccess": "restricted",
    }
    assert CodexExternalSandbox(network_access=True).policy()["networkAccess"] == "enabled"
    assert CodexExternalSandbox().mode == CodexNoSandbox().mode == "danger-full-access"
    assert CodexNoSandbox().policy() == {"type": "dangerFullAccess"}
    assert CodexReadOnlySandbox().mode == "read-only"
    with pytest.raises(ValidationError):
        CodexWorkspaceSandbox(writable_roots=("relative",))


def test_default_options_and_overrides() -> None:
    config = CodexConfig()
    options = config.options()
    assert options["project_doc_max_bytes"] == 0
    assert options["web_search"] == "disabled"
    assert options["cli_auth_credentials_store"] == "ephemeral"
    assert options["shell_environment_policy"] == {
        "inherit": "none",
        "set": {"PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"},
    }
    assert options["tools"] == {
        "update_plan": {"enabled": False},
        "experimental_request_user_input": {"enabled": False},
    }
    assert options["skills"] == {"include_instructions": False, "bundled": {"enabled": False}}
    assert options["memories"] == {"generate_memories": False, "use_memories": False}
    features = options["features"]
    assert isinstance(features, dict)
    assert features["shell_tool"] is False
    assert features["unified_exec"] is False
    custom = CodexConfig(
        shell=True,
        settings={"features.shell_tool": False, "features.apps": True},
        project=CodexProjectInstructions(),
    )
    custom_options = custom.options()
    assert "project_doc_max_bytes" not in custom_options
    custom_features = custom_options["features"]
    assert isinstance(custom_features, dict)
    assert custom_features["shell_tool"] is False
    assert custom_features["unified_exec"] is True
    assert custom_features["apps"] is True
    assert CodexConfig(settings={"features": {"apps": True}}).options()["features"] == {
        "apps": True
    }
    assert CodexConfig().options() == options
    assert CodexConfig().settings is not config.settings


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_invalid_duration(value: float) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(timeout=value)
    with pytest.raises(ValidationError):
        CodexConfig(stop_grace=value)


def test_validation() -> None:
    with pytest.raises(ValidationError):
        CodexConfig(max_output_bytes=0)
    with pytest.raises(ValidationError):
        CodexConfig(effort="")
    assert CodexConfig(environment={"PATH": "/bin"}).environment["PATH"] == "/bin"
    settings: dict[str, BasicValue] = {"allow_login_shell": True}
    assert CodexConfig(settings=settings).options()["allow_login_shell"] is True


@pytest.mark.parametrize(
    "name",
    [
        "HOME",
        "TMPDIR",
        "CODEX_HOME",
        "CODEX_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "CODEX_ANYTHING",
    ],
)
def test_reserved_environment_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(environment={name: "value"})


@pytest.mark.parametrize("name", ["PATH", "MY_CODEX_FLAG", "OPEN_AI_KEY", "SCENARIO"])
def test_other_environment_names_are_accepted(name: str) -> None:
    assert CodexConfig(environment={name: "value"}).environment[name] == "value"


def test_relative_directory_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CodexConfig(directory="relative/path")
    assert CodexConfig(directory="/absolute/path").directory == "/absolute/path"


SANDBOXES: list[CodexSandboxing] = [
    CodexReadOnlySandbox(),
    CodexReadOnlySandbox(network_access=True),
    CodexWorkspaceSandbox(),
    CodexWorkspaceSandbox(
        writable_roots=("/work", "/other"),
        network_access=True,
        exclude_slash_tmp=False,
        exclude_tmpdir=False,
    ),
    CodexExternalSandbox(),
    CodexExternalSandbox(network_access=True),
    CodexNoSandbox(),
]

PROJECTS: list[CodexProjectContext] = [
    CodexIsolatedProject(),
    CodexProjectInstructions(),
    CodexTrustedProject(),
    CodexTrustedProject(instructions=False),
]


@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_sandbox_round_trip_preserves_variant(sandbox: CodexSandboxing) -> None:
    restored = CodexConfig.from_mapping(CodexConfig(sandbox=sandbox).to_mapping())
    assert type(restored.sandbox) is type(sandbox)
    assert restored.sandbox == sandbox


@pytest.mark.parametrize("project", PROJECTS)
def test_project_round_trip_preserves_variant(project: CodexProjectContext) -> None:
    restored = CodexConfig.from_mapping(CodexConfig(project=project).to_mapping())
    assert type(restored.project) is type(project)
    assert restored.project == project


@pytest.mark.parametrize(
    ("project", "limited"),
    [
        (CodexIsolatedProject(), True),
        (CodexProjectInstructions(), False),
        (CodexTrustedProject(), False),
        (CodexTrustedProject(instructions=False), True),
    ],
)
def test_project_context_controls_instruction_limit(
    project: CodexProjectContext, limited: bool
) -> None:
    options = CodexConfig(project=project).options()
    if limited:
        assert options["project_doc_max_bytes"] == 0
    else:
        assert "project_doc_max_bytes" not in options


@pytest.mark.parametrize(
    "name",
    [
        "daemon_auto_start",
        "daemon_updates",
        "system_proxy_fallback",
        "unbounded_connection_retries",
        "multi_agent",
        "remote_plugin",
        "plugin_sharing",
        "guardian_approval",
        "apps",
        "browser_use",
        "browser_use_external",
        "browser_use_full_cdp_access",
        "mcp_connection_sharing",
    ],
)
def test_background_networked_and_self_approving_features_are_disabled(name: str) -> None:
    features = CodexConfig().options()["features"]
    assert isinstance(features, dict)
    assert features[name] is False


@pytest.mark.parametrize("options", [{"outputSchema": {"type": "object"}}, {"summary": "auto"}])
def test_turn_options_cannot_replace_structured_settings(options: Mapping[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(turn_options=options)


@pytest.mark.parametrize("schema", [{}, {"type": "string"}, {"type": ["object", "null"]}])
def test_output_schema_must_be_an_object_schema(schema: Mapping[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(output_schema=schema)
