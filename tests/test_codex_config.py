import math
from collections.abc import Mapping

import pytest
from haiway import BasicValue, ValidationError

from draive.codex.config import (
    CodexConfig,
    CodexExternalSandbox,
    CodexNoSandbox,
    CodexReadOnlySandbox,
    CodexWorkspaceSandbox,
)


@pytest.mark.parametrize("field", ["threadId", "path", "history", "ephemeral", "cwd"])
def test_thread_options_cannot_replace_managed_session_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(thread_options={field: "other"})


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
    assert sandbox.policy() == {
        "type": "workspaceWrite",
        "writableRoots": ["/work"],
        "networkAccess": False,
        "excludeSlashTmp": True,
        "excludeTmpdirEnvVar": True,
    }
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
    assert options["shell_environment_policy"] == {"inherit": "none"}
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
        load_project_instructions=True,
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
    ["HOME", "CODEX_HOME", "TMPDIR", "OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_ACCESS_TOKEN"],
)
def test_reserved_environment_names_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        CodexConfig(environment={name: "value"})
