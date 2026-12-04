import math
import os
from pathlib import Path
from uuid import uuid4

import pytest

from draive.codex import CodexNativeOptions, CodexSessions
from draive.codex._commit import Commit
from draive.codex.runtime import (
    _redacted,  # pyright: ignore[reportPrivateUsage]
    _without_secrets,  # pyright: ignore[reportPrivateUsage]
)


@pytest.mark.parametrize(
    ("text", "secrets", "expected"),
    [
        ("x abc-private y", ("abc", "abc-private"), "x *** y"),
        ("x abc-private y", ("abc-private", "abc"), "x *** y"),
        ("abcdef", ("abcd", "cdef"), "***"),  # overlapping, none contains the other
        ("a b a", ("a",), "*** b ***"),
        ("nothing", ("secret",), "nothing"),
    ],
)
def test_overlapping_secrets_are_redacted_completely(
    text: str, secrets: tuple[str, ...], expected: str
) -> None:
    assert _redacted(text, secrets) == expected


def test_managed_exclusion_replaces_a_pattern_differing_in_case_in_filters() -> None:
    policy = _without_secrets({"filters": {"draive_mcp_*": "include", "KEEP_*": "include"}})

    assert policy == {"filters": {"KEEP_*": "include", "DRAIVE_MCP_*": "exclude"}}


def test_managed_exclusion_replaces_a_pattern_differing_in_case_in_exclude() -> None:
    policy = _without_secrets({"exclude": ["Draive_Mcp_*", "KEEP_*"]})

    assert policy == {"exclude": ["KEEP_*", "DRAIVE_MCP_*"]}


def test_native_options_do_not_reveal_secrets_in_representations() -> None:
    options = CodexNativeOptions(settings={"a": "env_name"}, secrets={"ENV_NAME": "hunter2-value"})

    assert "hunter2-value" not in repr(options)
    assert "hunter2-value" not in str(options)
    assert options.secrets == {"ENV_NAME": "hunter2-value"}


def test_commit_replaced_before_the_abandon_cannot_be_abandoned(tmp_path: Path) -> None:
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_text("new")
    commit = Commit()

    assert commit.replace(str(source), destination)
    assert not commit.abandon()  # the record is replaced already
    assert destination.read_text() == "new"


def test_commit_abandoned_replaces_nothing(tmp_path: Path) -> None:
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.write_text("new")
    commit = Commit()

    assert commit.abandon()
    assert not commit.replace(str(source), destination)
    assert not destination.exists()
    assert os.path.exists(source)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [-1.0, math.nan, math.inf, -math.inf])
async def test_delete_rejects_timeouts_which_are_not_finite_and_not_negative(
    tmp_path: Path, timeout: float
) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))

    with pytest.raises(ValueError):
        await sessions.delete("agent://codex/one", uuid4(), timeout=timeout)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [-1.0, math.nan, math.inf, -math.inf])
async def test_fork_rejects_timeouts_which_are_not_finite_and_not_negative(
    tmp_path: Path, timeout: float
) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))

    with pytest.raises(ValueError):
        await sessions.fork("agent://codex/one", uuid4(), timeout=timeout)
