import sys
from pathlib import Path

import pytest

from draive.claude import ClaudeCodeConfig, ClaudeCodeSandbox
from draive.claude import _settings as settings_module
from draive.claude._settings import (
    command_reads,
    credential_variables,
    link_spellings,
    read_scopes,
    runtime_reads,
    spellings,
)
from tests._claude_cli import WORKSPACE, settings_of

DARWIN = pytest.mark.skipif(sys.platform != "darwin", reason="paths of macOS")


@pytest.fixture
def root_links(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module, "_root_links", lambda: (("/tmp", "/private/tmp"),))


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/private/tmp/x", {"/private/tmp/x", "/tmp/x"}),
        ("/private/tmp", {"/private/tmp", "/tmp"}),
        ("/private/tmpother/x", {"/private/tmpother/x"}),
        ("/srv/data/x", {"/srv/data/x"}),
    ],
)
def test_spellings_include_the_links_of_the_root_leading_to_the_path(
    root_links: None,
    path: str,
    expected: set[str],
) -> None:
    result = spellings(path)

    assert set(result) == expected
    assert len(result) == len(set(result))
    assert result[0] == path


def test_spellings_have_no_alias_without_a_link_leading_to_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_module, "_root_links", lambda: ())

    assert spellings("/private/tmp/x")[0] == "/private/tmp/x"
    assert "/tmp/x" not in spellings("/private/tmp/x")


def test_linked_reads_are_a_matter_of_macos_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module, "is_linux", lambda: True)

    assert link_spellings(("/etc/hosts",)) == ()


def test_developer_tool_reads_are_a_matter_of_macos_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module, "is_linux", lambda: True)

    assert command_reads() == ()


@DARWIN
def test_links_of_the_path_are_spelled_on_macos() -> None:
    assert "/etc" in link_spellings(("/etc/hosts",))
    assert link_spellings(("/usr/bin/git",)) == ()


@DARWIN
def test_developer_tool_reads_of_commands_are_spelled_through_links() -> None:
    reads = command_reads()

    assert "/var/select" in reads
    assert "/var" in reads
    assert "/private/var" not in reads


@DARWIN
def test_developer_tool_reads_are_allowed_to_commands_and_never_to_file_tools() -> None:
    config = ClaudeCodeConfig(tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox())
    allowed = settings_of(config)["sandbox"]["filesystem"]["allowRead"]
    _, scopes = read_scopes(config, ClaudeCodeSandbox(), WORKSPACE)

    for path in command_reads():
        assert path in allowed

    assert "/var/select" not in scopes
    assert "/var/select" not in " ".join(
        settings_of(config).get("permissions", {}).get("allow", [])
    )
    for path in runtime_reads():
        assert path in scopes


@DARWIN
def test_sandbox_allowed_reads_are_those_of_the_scopes_with_commands_reads(
    tmp_path: Path,
) -> None:
    sandbox = ClaudeCodeSandbox(allowed_reads=(str(tmp_path),))
    config = ClaudeCodeConfig(tools=("Read", "Bash"), sandbox=sandbox)
    allowed = settings_of(config)["sandbox"]["filesystem"]["allowRead"]
    _, scopes = read_scopes(config, sandbox, WORKSPACE)

    assert set(scopes) <= set(allowed)
    assert set(command_reads()) <= set(allowed)


def test_credential_variables_include_telemetry_headers_and_the_gateway() -> None:
    variables = credential_variables(ClaudeCodeConfig())

    assert "OTEL_EXPORTER_OTLP_HEADERS" in variables
    assert "ANTHROPIC_BASE_URL" in variables


@pytest.mark.parametrize("path", ["//Users/person/project", "/", "//"])
def test_link_spellings_end_at_the_root_of_any_spelling(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    # POSIX keeps two leading slashes, `//` is its own parent as `/` is - the walk ends there
    monkeypatch.setattr(settings_module, "is_linux", lambda: False)

    assert "//" not in link_spellings((path,))
