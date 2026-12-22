import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from haiway import ctx

from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeLaunch,
    ClaudeCodeNoSandbox,
    ClaudeCodeSandbox,
    ClaudeCodeUnavailable,
)
from draive.claude import _settings as settings_module
from draive.claude._rules import file_pattern
from draive.claude._settings import (
    command_reads,
    credential_variables,
    file_tool_denials,
    link_spellings,
    read_scopes,
    runtime_reads,
    spellings,
)
from draive.claude._storage import parent_path
from draive.claude.workspace import CREDENTIALS_FILE, LAUNCH_PREFIX, ClaudeCodeWorkspace
from tests._claude_cli import WORKSPACE, settings_of, write_fake_sandbox_tools

DARWIN = pytest.mark.skipif(sys.platform != "darwin", reason="paths of macOS")


@pytest.fixture
def sandbox_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Linux refuses a sandboxed `Bash` without them, whatever the host has installed
    tools: str = write_fake_sandbox_tools(tmp_path)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ.get('PATH', os.defpath)}")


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


def test_linux_commands_read_the_default_tools_of_debian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `/usr/bin/cc` is `/etc/alternatives/cc`, a link to the compiler - without it cargo finds no
    # linker in a sandboxed command, verified in a Debian container
    monkeypatch.setattr(settings_module, "is_linux", lambda: True)
    config = ClaudeCodeConfig(tools=("Bash",), sandbox=ClaudeCodeSandbox())

    assert "/etc/alternatives" in settings_of(config)["sandbox"]["filesystem"]["allowRead"]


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


_PARENT = str(parent_path())


@pytest.mark.parametrize(
    "allowing",
    [
        pytest.param(
            lambda path: ClaudeCodeConfig(additional_directories=(path,)), id="additional"
        ),
        pytest.param(
            lambda path: ClaudeCodeConfig(
                settings={"permissions": {"additionalDirectories": [path]}}
            ),
            id="settings-additional",
        ),
        pytest.param(
            lambda path: ClaudeCodeConfig(
                settings={"sandbox": {"filesystem": {"allowRead": [path]}}}
            ),
            id="settings-allow-read",
        ),
        pytest.param(
            lambda path: ClaudeCodeConfig(
                settings={"sandbox": {"filesystem": {"allowWrite": [path]}}}
            ),
            id="settings-allow-write",
        ),
        pytest.param(
            lambda path: ClaudeCodeConfig(sandbox=ClaudeCodeSandbox(allowed_reads=(path,))),
            id="allowed-reads",
        ),
        pytest.param(
            lambda path: ClaudeCodeConfig(sandbox=ClaudeCodeSandbox(allowed_writes=(path,))),
            id="allowed-writes",
        ),
        pytest.param(lambda path: ClaudeCodeConfig(plugin_directories=(path,)), id="plugins"),
        pytest.param(lambda path: ClaudeCodeConfig(directory=path), id="directory"),
    ],
)
@pytest.mark.parametrize(
    "path",
    [
        pytest.param(_PARENT, id="parent"),
        pytest.param(f"{_PARENT}/", id="parent-slash"),
        pytest.param(f"/{_PARENT}/../{os.path.basename(_PARENT)}", id="parent-spelled"),
        pytest.param(_PARENT.upper(), id="parent-case", marks=DARWIN),
        pytest.param(f"{_PARENT}/{LAUNCH_PREFIX}abc", id="launch"),
        pytest.param(f"{_PARENT}/{LAUNCH_PREFIX}abc/{CREDENTIALS_FILE}", id="credentials"),
        pytest.param(f"/private{_PARENT}", id="parent-real", marks=DARWIN),
        pytest.param(
            f"/private/TMP/drv-{os.getuid()}/{LAUNCH_PREFIX}abc", id="real-case", marks=DARWIN
        ),
        pytest.param("/tmp/drv-*", id="glob-parent"),
        pytest.param(f"/tmp/drv-*/{LAUNCH_PREFIX}*/**", id="glob-launches"),
        pytest.param("/t?p/*/x", id="glob-segments"),
        pytest.param("/tmp/**", id="glob-any-depth"),
        pytest.param("/tmp/{drv-*,other}", id="glob-braces"),
        pytest.param("/tmp/[d]rv-*", id="glob-class"),
        pytest.param("/tmp/[!d]*/**", id="glob-negated-class"),
        pytest.param("/tmp/[^x]rv-*", id="glob-caret-class"),
        pytest.param("/tmp[/]drv-*/**", id="glob-class-separator"),
        pytest.param("/tmp/@(drv-*)/**", id="glob-extended"),
        pytest.param("/tmp/dr\\v-*/**", id="glob-escape"),
        pytest.param("/private/tmp/drv-*", id="glob-real", marks=DARWIN),
        pytest.param(
            f"/System/Volumes/D*/private/tmp/drv-*/{LAUNCH_PREFIX}*/**",
            id="glob-data-volume",
            marks=DARWIN,
        ),
        pytest.param(f"/System/Volumes/Data/private{_PARENT}", id="data-volume", marks=DARWIN),
        pytest.param(
            f"/system/volumes/DATA/private{_PARENT}/{LAUNCH_PREFIX}abc",
            id="data-volume-case",
            marks=DARWIN,
        ),
    ],
)
def test_allowing_the_private_directory_of_the_runs_is_refused(
    allowing: Callable[[str], ClaudeCodeConfig],
    path: str,
) -> None:
    # it holds the launch directories and the roots of the other runs
    with pytest.raises(ClaudeCodeUnavailable, match="private directory"):
        ClaudeCodeLaunch.of(allowing(path), binary="/bin/claude", prompt=[], workspace=WORKSPACE)


def test_on_linux_another_case_of_the_private_directory_is_a_distinct_path(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tools: None,
) -> None:
    # Linux compares names exactly as written, the private directory stays denied
    monkeypatch.setattr(settings_module, "is_linux", lambda: True)
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox(allowed_reads=(_PARENT.upper(),))
    )

    ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)

    filesystem = settings_of(config)["sandbox"]["filesystem"]
    assert _PARENT.upper() in filesystem["allowRead"]
    assert _PARENT in filesystem["denyRead"]


@pytest.mark.parametrize(
    "pattern",
    ["/*", "/t*", "/tmp/other-*", "/tmp/?ther/**", "/srv/**", "/srv/[a]*", "/srv/{a,b}"],
)
def test_allowing_a_pattern_which_can_not_match_within_the_private_directory_is_kept(
    sandbox_tools: None,
    pattern: str,
) -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox(allowed_reads=(pattern,))
    )

    ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)

    assert pattern in settings_of(config)["sandbox"]["filesystem"]["allowRead"]


def test_allowing_a_link_to_the_private_directory_of_the_runs_is_refused(tmp_path: Path) -> None:
    (tmp_path / "link").symlink_to(_PARENT)
    config = ClaudeCodeConfig(sandbox=ClaudeCodeSandbox(allowed_reads=(str(tmp_path / "link"),)))

    with pytest.raises(ClaudeCodeUnavailable, match="private directory"):
        ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)


@pytest.mark.parametrize(
    "ancestor",
    [
        "/",
        "/tmp",
        os.path.dirname(os.path.expanduser("~")),
        pytest.param("/private/tmp", marks=DARWIN),
        pytest.param("/System/Volumes/Data", marks=DARWIN),
    ],
)
def test_allowing_an_ancestor_keeps_the_private_directory_and_the_home_denied(
    sandbox_tools: None,
    ancestor: str,
) -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"),
        additional_directories=(ancestor,),
        sandbox=ClaudeCodeSandbox(allowed_reads=(ancestor,)),
    )

    launch = ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)
    filesystem = settings_of(config)["sandbox"]["filesystem"]

    # the sandbox keeps a denial within an allowed ancestor, verified live with 2.1.346 on macOS
    # (Seatbelt) and Linux (bubblewrap)
    assert ancestor in filesystem["allowRead"]
    for hidden in (_PARENT, os.path.expanduser("~")):
        for spelling in spellings(hidden):
            assert spelling in filesystem["denyRead"]
            assert spelling not in filesystem["allowRead"]
            for tool in ("Read", "Edit"):
                assert f"{tool}({file_pattern(spelling)})" in launch.denied_tools


@pytest.mark.parametrize(
    "allowing",
    [
        pytest.param(
            lambda path: ClaudeCodeConfig(additional_directories=(path,)), id="additional"
        ),
        pytest.param(
            lambda path: ClaudeCodeConfig(sandbox=ClaudeCodeSandbox(allowed_reads=(path,))),
            id="allowed-reads",
        ),
        pytest.param(lambda path: ClaudeCodeConfig(directory=path), id="directory"),
    ],
)
def test_a_configured_path_with_a_nul_byte_is_unavailable(
    allowing: Callable[[str], ClaudeCodeConfig],
) -> None:
    with pytest.raises(ClaudeCodeUnavailable, match="not a valid path"):
        ClaudeCodeLaunch.of(
            allowing("/srv/a\0b"), binary="/bin/claude", prompt=[], workspace=WORKSPACE
        )


def test_allowing_the_private_directory_without_a_sandbox_keeps_launches_hidden() -> None:
    # nothing confines the commands, the file tools are denied the launch directories regardless
    config = ClaudeCodeConfig(additional_directories=(_PARENT,), sandbox=ClaudeCodeNoSandbox())

    launch = ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)

    for spelling in spellings(_PARENT):
        assert f"Read({file_pattern(spelling)}/{LAUNCH_PREFIX}*/**)" in launch.denied_tools


@pytest.mark.asyncio
async def test_the_file_tools_never_reach_a_credentials_file_of_the_run() -> None:
    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), None) as workspace,
    ):
        denied = file_tool_denials(ClaudeCodeConfig(), workspace)

    path = f"//{Path(workspace.config_directory).as_posix().lstrip('/')}/.credentials.json"
    assert f"Read({path})" in denied
    assert f"Edit({path})" in denied


@pytest.mark.asyncio
async def test_the_file_tools_never_reach_a_launch_directory_without_a_sandbox() -> None:
    config = ClaudeCodeConfig(sandbox=ClaudeCodeNoSandbox())
    async with (
        ctx.scope("test"),
        ClaudeCodeWorkspace.prepare(config, None) as workspace,
        ClaudeCodeWorkspace.prepare(config, None) as other,
    ):
        denied = file_tool_denials(config, workspace)

    # the private files of the launch are within it - of this run and of any other one. Rules
    # are gitignore patterns, whose `*` stays within one name
    for tool in ("Read", "Edit"):
        rules = _rule_patterns(denied, tool)
        for launch in (workspace.launch_directory, other.launch_directory):
            for spelling in {launch, os.path.realpath(launch)}:
                assert rules.match_file(f"{spelling.lstrip('/')}/.credentials.json"), (
                    tool,
                    spelling,
                    denied,
                )

        # the root of the run stays readable
        assert not rules.match_file(f"{workspace.directory.lstrip('/')}/file"), denied


def _rule_patterns(
    rules: Sequence[str],
    tool: str,
) -> Any:
    pathspec = pytest.importorskip("pathspec")
    # absolute paths of rules are written with a double slash, of gitignore patterns with one
    return pathspec.GitIgnoreSpec.from_lines(
        [rule[len(tool) + 2 : -1] for rule in rules if rule.startswith(f"{tool}(//")]
    )
