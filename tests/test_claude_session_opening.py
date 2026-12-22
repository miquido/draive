import asyncio
import json
import stat
from pathlib import Path
from uuid import uuid4

import pytest
from haiway import Missing

from draive.claude import (
    ClaudeCodeConfig,
    ClaudeCodeNewSession,
    ClaudeCodeResumedSession,
    ClaudeCodeSessionBusy,
    ClaudeCodeSessionRoot,
    ClaudeCodeSessions,
)
from draive.claude._settings import settings_value
from draive.claude.launch import (
    ClaudeCodeLaunch,
    _prepare_arguments,  # pyright: ignore[reportPrivateUsage]
)
from draive.claude.workspace import ClaudeCodeWorkspace


def _sessions(state: Path) -> ClaudeCodeSessions:
    return ClaudeCodeSessions(state_directory=str(state))


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _store_transcript(root: ClaudeCodeSessionRoot) -> None:
    projects = ClaudeCodeWorkspace.configuration_of(root.directory) / "projects" / "-project"
    projects.mkdir(parents=True)
    (projects / f"{root.identifier}.jsonl").write_text(json.dumps({"sessionId": root.identifier}))


@pytest.mark.asyncio
async def test_opened_prepares_the_private_root_of_the_session(tmp_path: Path) -> None:
    identifier = str(uuid4())
    async with _sessions(tmp_path / "state").opened(identifier) as root:
        assert isinstance(root, ClaudeCodeSessionRoot)
        assert root.identifier == identifier
        assert root.directory == (tmp_path / "state").resolve() / "runs" / identifier
        assert _mode(root.state_directory) == 0o700
        assert _mode(root.runs) == 0o700
        assert root.lock.exists()
        assert not root.record.exists()  # records belong to the threads of agents


@pytest.mark.asyncio
async def test_opened_rejects_what_is_not_a_uuid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        async with _sessions(tmp_path).opened("../escape"):
            pytest.fail("not entered")

    assert not (tmp_path / "runs").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [-1.0, float("inf"), float("nan")])
async def test_opened_rejects_an_invalid_timeout(tmp_path: Path, timeout: float) -> None:
    with pytest.raises(ValueError):
        async with _sessions(tmp_path).opened(str(uuid4()), timeout=timeout):
            pytest.fail("not entered")


@pytest.mark.asyncio
async def test_opened_is_busy_when_the_lock_is_not_released_in_time(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    identifier = str(uuid4())
    async with sessions.opened(identifier):
        with pytest.raises(ClaudeCodeSessionBusy):
            async with sessions.opened(identifier, timeout=0.2):
                pytest.fail("not entered")

        async with sessions.opened(str(uuid4()), timeout=0.2):  # another session is free
            pass

    async with sessions.opened(identifier, timeout=0.2):  # released
        pass


@pytest.mark.asyncio
async def test_opened_does_not_turn_a_timeout_of_its_body_into_busy(tmp_path: Path) -> None:
    with pytest.raises(TimeoutError):
        async with _sessions(tmp_path).opened(str(uuid4()), timeout=1):
            raise TimeoutError


@pytest.mark.asyncio
async def test_opened_without_a_timeout_waits_until_the_lock_is_released(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    identifier = str(uuid4())
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holding() -> None:
        async with sessions.opened(identifier):
            entered.set()
            await release.wait()

    holder = asyncio.create_task(holding())
    await asyncio.wait_for(entered.wait(), 5)

    async def waiting() -> str:
        async with sessions.opened(identifier) as root:
            return root.identifier

    waiter = asyncio.create_task(waiting())
    await asyncio.sleep(0.3)
    assert not waiter.done()
    release.set()
    assert await asyncio.wait_for(waiter, 5) == identifier
    await holder


@pytest.mark.asyncio
async def test_has_session_checks_the_transcript_within_the_root(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    identifier = str(uuid4())
    assert await sessions.has_session(identifier) is False  # nothing exists, nothing is made
    assert not (tmp_path / "runs").exists()

    async with sessions.opened(identifier) as root:
        assert await sessions.has_session(identifier) is False
        _store_transcript(root)
        assert await sessions.has_session(identifier) is True

    assert await sessions.has_session(str(uuid4())) is False


@pytest.mark.asyncio
async def test_has_session_rejects_what_is_not_a_uuid(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        await _sessions(tmp_path).has_session("not-a-uuid")


@pytest.mark.asyncio
async def test_has_session_agrees_with_the_workspace_of_the_same_root(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    identifier = str(uuid4())
    async with sessions.opened(identifier) as root:
        async with ClaudeCodeWorkspace.prepare(ClaudeCodeConfig(), root) as workspace:
            assert await sessions.has_session(identifier) is False
            assert await workspace.has_session(identifier) is False
            _store_transcript(root)
            assert await sessions.has_session(identifier) is True
            assert await workspace.has_session(identifier) is True


@pytest.mark.asyncio
async def test_a_session_of_own_identifier_runs_within_its_root(tmp_path: Path) -> None:
    sessions = _sessions(tmp_path)
    identifier = str(uuid4())
    config = ClaudeCodeConfig()
    async with (
        sessions.opened(identifier) as root,
        ClaudeCodeWorkspace.prepare(config, root) as workspace,
    ):
        launches = {
            "new": ClaudeCodeNewSession(identifier=identifier),
            "resumed": ClaudeCodeResumedSession(identifier=identifier),
        }
        for kind, session in launches.items():
            launch = ClaudeCodeLaunch.of(
                config,
                binary="/bin/claude",
                prompt=({"type": "text", "text": "hello"},),
                workspace=workspace,
                session=session,
            )
            flag = "--session-id" if kind == "new" else "--resume"
            assert launch.arguments[launch.arguments.index(flag) + 1] == identifier

        for directory in (workspace.root, workspace.home, workspace.config_directory):
            assert Path(directory).is_relative_to(root.directory)
        assert Path(workspace.directory).is_relative_to(root.directory)
        assert Path(workspace.root) == root.directory


def test_default_allowed_tools_scope_the_tools_of_the_configuration() -> None:
    config = ClaudeCodeConfig(
        tools=("Read", "Write", "Bash", "WebFetch"),
        additional_directories=("/data/a",),
    )

    assert config.allowed_tools is Missing
    assert config.default_allowed_tools == (
        "Read(./**)",
        "Read(//data/a/**)",
        "Edit(./**)",
        "Edit(//data/a/**)",
        "Bash",
        "WebFetch",
    )
    assert ClaudeCodeConfig().default_allowed_tools == ()


@pytest.mark.asyncio
async def test_default_allowed_tools_are_what_a_launch_allows_by_default(tmp_path: Path) -> None:
    config = ClaudeCodeConfig(tools=("Read", "Edit", "Bash"), additional_directories=("/data/a",))
    async with (
        _sessions(tmp_path).opened(str(uuid4())) as root,
        ClaudeCodeWorkspace.prepare(config, root) as workspace,
    ):
        arguments = _prepare_arguments(config)

    assert "--allowedTools" not in arguments
    permissions = settings_value(config, workspace, None)
    assert permissions["permissions"]["allow"] == list(config.default_allowed_tools)
