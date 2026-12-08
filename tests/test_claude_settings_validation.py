import pytest
from haiway import ValidationError

from draive.claude import ClaudeCodeConfig, ClaudeCodeUnavailable
from draive.claude import launch as launch_module
from draive.claude.launch import ClaudeCodeLaunch
from tests._claude_cli import WORKSPACE


@pytest.mark.parametrize("value", [None, [], "invalid", False])
def test_filesystem_settings_cannot_replace_the_derived_protections(value: object) -> None:
    with pytest.raises(ValidationError, match=r"sandbox\.filesystem"):
        ClaudeCodeConfig(settings={"sandbox": {"filesystem": value}})


@pytest.mark.parametrize("key", ["allowRead", "denyRead", "allowWrite", "denyWrite"])
@pytest.mark.parametrize("value", [None, False, "/path", [1], ["relative"]])
def test_filesystem_settings_require_absolute_path_lists(key: str, value: object) -> None:
    with pytest.raises(ValidationError, match=f"sandbox.filesystem.{key}"):
        ClaudeCodeConfig(settings={"sandbox": {"filesystem": {key: value}}})


def test_oversized_settings_fail_before_starting_a_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(launch_module, "_MAX_INITIALIZE_REQUEST", 10_000)
    config = ClaudeCodeConfig(settings={"custom": "x" * 20_000})

    with pytest.raises(ClaudeCodeUnavailable, match="initialize request"):
        ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)
