import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeLaunch,
    ClaudeCodeLocalLogin,
    ClaudeCodeSandbox,
    ClaudeCodeUnavailable,
)
from draive.claude._rules import file_pattern
from draive.claude._settings import spellings
from draive.claude.login import login_store
from tests._claude_cli import WORKSPACE, write_fake_sandbox_tools

# The store of a local login stays denied to the file tools and to sandboxed commands whatever the
# configuration allows: a path which is the store, lies within it or may match either is refused,
# an ancestor keeps the store denied within it

DARWIN = pytest.mark.skipif(sys.platform != "darwin", reason="paths of macOS")
STORE = "/srv/login"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # never the login of the user - a test home, a file store, no keychain
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    # Linux refuses a sandboxed `Bash` without them, whatever the host has installed
    tools: str = write_fake_sandbox_tools(tmp_path)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ.get('PATH', os.defpath)}")


def _launch(config: ClaudeCodeConfig, login: ClaudeCodeLocalLogin) -> ClaudeCodeLaunch:
    return ClaudeCodeLaunch.of(
        config,
        binary="/bin/claude",
        prompt=[],
        workspace=WORKSPACE.updating(login=login_store(login)),
        credential=login,
    )


_ALLOWING = [
    pytest.param(
        lambda path: ClaudeCodeConfig(
            tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox(allowed_reads=(path,))
        ),
        id="allowed-reads",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(
            tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox(allowed_writes=(path,))
        ),
        id="allowed-writes",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(tools=("Read", "Bash"), additional_directories=(path,)),
        id="additional",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(
            tools=("Read", "Bash"), settings={"permissions": {"additionalDirectories": [path]}}
        ),
        id="settings-additional",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(
            tools=("Read", "Bash"), settings={"sandbox": {"filesystem": {"allowRead": [path]}}}
        ),
        id="settings-allow-read",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(
            tools=("Read", "Bash"), settings={"sandbox": {"filesystem": {"allowWrite": [path]}}}
        ),
        id="settings-allow-write",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(tools=("Read", "Bash"), plugin_directories=(path,)),
        id="plugins",
    ),
    pytest.param(
        lambda path: ClaudeCodeConfig(tools=("Read", "Bash"), directory=path), id="directory"
    ),
]


@pytest.mark.parametrize("allowing", _ALLOWING)
@pytest.mark.parametrize(
    "path",
    [
        pytest.param(STORE, id="the-store"),
        pytest.param(f"{STORE}/", id="the-store-slash"),
        pytest.param(f"/srv/other/../{os.path.basename(STORE)}", id="the-store-spelled"),
        pytest.param(STORE.upper(), id="the-store-case"),
        pytest.param(f"{STORE}/projects", id="within-the-store"),
        pytest.param("/srv/*", id="glob-the-store"),
        pytest.param("/srv/l?gin/x", id="glob-within-the-store"),
        pytest.param("/srv/**", id="glob-any-depth"),
        pytest.param("/srv/{login,other}", id="glob-braces"),
        pytest.param(f"/System/Volumes/Data{STORE}", id="data-volume", marks=DARWIN),
    ],
)
def test_allowing_the_store_of_a_login_is_refused(
    allowing: Callable[[str], ClaudeCodeConfig],
    path: str,
) -> None:
    # an allowed read at or within a denied path opens it to sandboxed commands
    with pytest.raises(ClaudeCodeUnavailable, match="store of the login"):
        _launch(allowing(path), ClaudeCodeLocalLogin(config_directory=STORE))


def test_allowing_the_keychains_of_a_macos_login_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude.login._keychain_platform", lambda: True)
    keychains = os.path.expanduser("~/Library/Keychains")
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox(allowed_reads=(keychains,))
    )

    with pytest.raises(ClaudeCodeUnavailable, match="store of the login"):
        _launch(config, ClaudeCodeLocalLogin(config_directory=STORE))


@pytest.mark.parametrize("allowing", _ALLOWING[:6])
def test_allowing_an_ancestor_of_the_store_keeps_it_denied(
    allowing: Callable[[str], ClaudeCodeConfig],
) -> None:
    ancestor = os.path.dirname(STORE)

    launch = _launch(allowing(ancestor), ClaudeCodeLocalLogin(config_directory=STORE))

    filesystem = launch.settings["sandbox"]["filesystem"]
    for spelling in spellings(STORE):
        # the whole store, no path within it is carved out of the denial
        for tool in ("Read", "Edit"):
            assert f"{tool}({file_pattern(spelling)})" in launch.denied_tools
            assert f"{tool}({file_pattern(spelling)}/**)" in launch.denied_tools

        assert spelling in filesystem["denyRead"]
        assert spelling in filesystem["denyWrite"]
        assert not any(
            path == spelling or path.startswith(f"{spelling}/") for path in filesystem["allowRead"]
        ), filesystem["allowRead"]


def test_without_a_login_the_directory_is_an_ordinary_path() -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Bash"), sandbox=ClaudeCodeSandbox(allowed_reads=(STORE,))
    )

    launch = ClaudeCodeLaunch.of(config, binary="/bin/claude", prompt=[], workspace=WORKSPACE)

    assert STORE in launch.settings["sandbox"]["filesystem"]["allowRead"]
