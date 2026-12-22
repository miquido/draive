import os
from typing import Any
from unittest.mock import patch

import pytest
from haiway import Missing, ValidationError

from draive.claude import (
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeLoadAdditionalClaudeMd,
    ClaudeCodeNoClaudeMd,
    ClaudeCodeOAuthToken,
    ClaudeCodeProjectClaudeMd,
    ClaudeCodeSkipAdditionalClaudeMd,
    ClaudeCodeUnavailable,
)
from draive.claude._settings import additional_directories, settings_value
from draive.claude.launch import (
    ClaudeCodeLaunch,
    _prepare_arguments,  # pyright: ignore[reportPrivateUsage]
    _prepare_environment,  # pyright: ignore[reportPrivateUsage]
    _verify_claude_md,  # pyright: ignore[reportPrivateUsage]
)
from tests._claude_cli import WORKSPACE, rules_of, settings_of, workspace_at

VARIABLE = "CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD"
_HOME = os.path.realpath(os.path.expanduser("~"))
# always excluded, the derived and the configured entries come after them
USER_EXCLUDES = [
    f"{_HOME}/CLAUDE.md",
    f"{_HOME}/CLAUDE.local.md",
    f"{_HOME}/.claude/CLAUDE.md",
    f"{_HOME}/.claude/**",
]


def _environment(config: ClaudeCodeConfig) -> Any:
    with patch.dict(os.environ, {}, clear=True):
        return _prepare_environment(config, workspace=WORKSPACE)


@pytest.mark.parametrize(
    "credential", [ClaudeCodeApiKey(value="k"), ClaudeCodeOAuthToken(value="t")]
)
def test_no_claude_md_is_the_default_and_changes_nothing(credential: Any) -> None:
    config = ClaudeCodeConfig(directory="/project", additional_directories=("/data",))
    explicit = config.updating(claude_md=ClaudeCodeNoClaudeMd())

    assert config.claude_md == ClaudeCodeNoClaudeMd()
    launch = ClaudeCodeLaunch.of(
        config, binary="/bin/claude", prompt=[], workspace=WORKSPACE, credential=credential
    )
    assert launch.arguments == _prepare_arguments(explicit)
    assert "--mcp-config" not in launch.arguments
    assert list(launch.additional_directories) == ["/data"]
    assert VARIABLE not in launch.environment
    # the settings are the same in full, with nothing of `CLAUDE.md` but the exclusion of the user's
    assert settings_value(config, WORKSPACE, None) == settings_value(explicit, WORKSPACE, None)
    assert settings_of(config)["claudeMdExcludes"] == USER_EXCLUDES


def test_project_claude_md_adds_the_working_directory_and_enables_the_variable() -> None:
    config = ClaudeCodeConfig(
        directory="/private/work",
        tools=("Read", "Grep", "Glob"),
        claude_md=ClaudeCodeProjectClaudeMd(),
    )

    launch = ClaudeCodeLaunch.of(
        config, binary="/bin/claude", prompt=[], workspace=WORKSPACE, credential=Missing
    )

    assert list(launch.additional_directories) == ["/private/work"]
    assert launch.environment[VARIABLE] == "1"
    assert _environment(config)[VARIABLE] == "1"
    # nothing is excluded without additional directories
    assert (
        settings_of(config, workspace=workspace_at("/private/work"))["claudeMdExcludes"]
        == USER_EXCLUDES
    )
    # the permissions are the ones of the working directory only
    assert rules_of(config, "allow", workspace=workspace_at("/project")) == [
        "Read(./**)",
        "Grep(./**)",
        "Glob(./**)",
    ]


def test_the_working_directory_is_not_added_twice() -> None:
    config = ClaudeCodeConfig(
        additional_directories=("/data", "/project/"),
        claude_md=ClaudeCodeProjectClaudeMd(),
    )

    directories = additional_directories(config, workspace_at("/project"))

    assert list(directories) == ["/data", "/project/"]
    # the working directory is not an additional one when it comes to excluding
    assert settings_of(config, workspace=workspace_at("/project"))["claudeMdExcludes"] == [
        *USER_EXCLUDES,
        "/data/CLAUDE.md",
        "/data/.claude/CLAUDE.md",
    ]


def test_permissions_of_additional_directories_are_not_changed_by_the_working_one() -> None:
    base = ClaudeCodeConfig(tools=("Read",), additional_directories=("/data",))
    config = base.updating(claude_md=ClaudeCodeProjectClaudeMd())

    def allowed(value: ClaudeCodeConfig) -> list[str]:
        return rules_of(value, "allow", workspace=workspace_at("/project"))

    assert allowed(config) == allowed(base) == ["Read(./**)", "Read(//data/**)"]


@pytest.mark.parametrize(
    ("additional", "excluded"),
    [
        (
            ClaudeCodeSkipAdditionalClaudeMd(),
            [
                "/data/CLAUDE.md",
                "/data/.claude/CLAUDE.md",
                "/more/CLAUDE.md",
                "/more/.claude/CLAUDE.md",
            ],
        ),
        (ClaudeCodeLoadAdditionalClaudeMd(), None),
    ],
)
def test_the_claude_md_of_additional_directories_is_excluded_unless_wanted(
    additional: Any,
    excluded: list[str] | None,
) -> None:
    config = ClaudeCodeConfig(
        directory="/project",
        additional_directories=("/data", "/more", "/data"),
        claude_md=ClaudeCodeProjectClaudeMd(additional_directories=additional),
    )

    settings = settings_of(config)

    assert settings["claudeMdExcludes"] == [*USER_EXCLUDES, *(excluded or [])]
    assert _environment(config)[VARIABLE] == "1"


def test_the_default_for_additional_directories_is_to_skip_them() -> None:
    assert ClaudeCodeProjectClaudeMd().additional_directories == ClaudeCodeSkipAdditionalClaudeMd()


def test_configured_excludes_are_added_to_the_derived_ones_and_other_settings_win() -> None:
    config = ClaudeCodeConfig(
        directory="/project",
        additional_directories=("/data",),
        claude_md=ClaudeCodeProjectClaudeMd(),
        settings={
            "claudeMdExcludes": ["/data/CLAUDE.md", "**/secret/CLAUDE.md"],
            "autoMemoryEnabled": True,
        },
    )

    settings = settings_of(config)

    assert settings["claudeMdExcludes"] == [
        *USER_EXCLUDES,
        "/data/CLAUDE.md",
        "/data/.claude/CLAUDE.md",
        "**/secret/CLAUDE.md",
    ]
    assert settings["autoMemoryEnabled"] is True


def test_configured_excludes_stay_when_nothing_is_derived() -> None:
    config = ClaudeCodeConfig(settings={"claudeMdExcludes": ["/x/CLAUDE.md"]})

    assert settings_of(config)["claudeMdExcludes"] == [*USER_EXCLUDES, "/x/CLAUDE.md"]


def test_the_working_directory_is_required_to_run_with_its_claude_md() -> None:
    config = ClaudeCodeConfig(claude_md=ClaudeCodeProjectClaudeMd())

    with pytest.raises(ClaudeCodeUnavailable, match="directory of the configuration"):
        _verify_claude_md(config)

    with pytest.raises(ClaudeCodeUnavailable, match="directory of the configuration"):
        ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)

    # also what is completed after the creation, nothing of it is checked before a run
    completed = config.updating(directory="/project")
    _verify_claude_md(completed)
    assert list(additional_directories(completed, workspace_at("/project"))) == ["/project"]


@pytest.mark.parametrize("directory", ["/data/a*b", "/data/a?b", "/data/[x]", "/data/{a,b}"])
def test_additional_directories_with_glob_characters_are_refused_when_skipped(
    directory: str,
) -> None:
    config = ClaudeCodeConfig(
        directory="/project",
        additional_directories=(directory,),
        claude_md=ClaudeCodeProjectClaudeMd(),
    )

    with pytest.raises(ClaudeCodeUnavailable, match="glob characters"):
        ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)

    # nothing is excluded when they are loaded, and without the loading they are not special
    for allowed in (
        config.updating(
            claude_md=ClaudeCodeProjectClaudeMd(
                additional_directories=ClaudeCodeLoadAdditionalClaudeMd()
            )
        ),
        config.updating(claude_md=ClaudeCodeNoClaudeMd()),
    ):
        _verify_claude_md(allowed)


def test_directories_are_compared_as_given() -> None:
    config = ClaudeCodeConfig(
        additional_directories=("/link-to-project",),
        claude_md=ClaudeCodeProjectClaudeMd(),
    )

    # symlinks are not resolved - the real path has to be passed
    assert list(additional_directories(config, workspace_at("/project"))) == [
        "/link-to-project",
        "/project",
    ]


@pytest.mark.parametrize("value", ["/data/CLAUDE.md", {"a": "b"}, 1])
def test_configured_excludes_have_to_be_lists(value: Any) -> None:
    with pytest.raises(ValidationError):
        ClaudeCodeConfig(settings={"claudeMdExcludes": value})


@pytest.mark.parametrize(
    "config",
    [
        ClaudeCodeConfig(claude_md=ClaudeCodeProjectClaudeMd()),
        ClaudeCodeConfig(
            claude_md=ClaudeCodeProjectClaudeMd(
                additional_directories=ClaudeCodeLoadAdditionalClaudeMd()
            )
        ),
    ],
)
def test_claude_md_survives_serialization(config: ClaudeCodeConfig) -> None:
    assert ClaudeCodeConfig.from_mapping(config.to_mapping()) == config
