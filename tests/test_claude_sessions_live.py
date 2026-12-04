"""Forking and deleting sessions against the real executable - the model is a local stub.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the PATH, nothing leaves the machine.
"""

import json
import os
import shutil
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from haiway import ctx

from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeSessions,
    claude_code_agent,
)
from tests._claude_live_stub import Run, Stub

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
        reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
    ),
]

MARKER = "RUN-FORK"


@pytest_asyncio.fixture
async def stub() -> AsyncGenerator[Stub]:
    async with Stub() as running:
        yield running


def _scope(stub: Stub) -> Any:
    return ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", tools=("Bash",), timeout=120, stop_grace=5),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    )


async def _say(agent: Any, thread: UUID, word: str) -> None:
    _ = [chunk async for chunk in agent.call(input=f"{MARKER} {word}", thread=thread)]


def _sent(stub: Stub, word: str) -> str:
    # the conversation of the latest main request which carries the word as a message of the user
    requests = [
        request
        for request in stub.requests
        if request.get("tools")
        and any(
            message["role"] == "user" and f"{MARKER} {word}" in json.dumps(message["content"])
            for message in request["messages"]
        )
    ]
    assert requests, f"no request carried {word}"
    return json.dumps(requests[-1]["messages"])


def _command(_: object) -> str:
    return "echo hello-from-a-command"


@pytest.mark.parametrize(
    "steps",
    [(), (_command,)],
    ids=["text", "bash"],
)
async def test_forks_share_the_history_until_they_diverge(
    stub: Stub, tmp_path: Path, steps: Any
) -> None:
    stub.add(Run(MARKER, steps))
    sessions = ClaudeCodeSessions(state_directory=str(tmp_path / "state"))
    first, second = uuid4(), uuid4()
    async with _scope(stub):
        agent = claude_code_agent("live", sessions=sessions)
        await _say(agent, first, "alpha")
        info = await sessions.fork(agent.identity.uri, first, into=second)
        assert info.thread == second
        await _say(agent, second, "bravo")
        await _say(agent, first, "charlie")
        listed = await sessions.threads(agent.identity.uri)

    forked = _sent(stub, "bravo")
    assert "alpha" in forked  # the fork continues the history it was made from
    assert ("hello-from-a-command" in forked) == bool(steps)  # with the tools it used
    assert "charlie" not in forked
    original = _sent(stub, "charlie")
    assert "alpha" in original
    assert "bravo" not in original  # and the threads diverge from there
    assert {item.thread for item in listed} == {first, second}
    assert not list((tmp_path / "state" / "runs").glob(".*"))


async def test_a_deleted_session_leaves_its_fork_and_starts_again(
    stub: Stub, tmp_path: Path
) -> None:
    stub.add(Run(MARKER, ()))
    sessions = ClaudeCodeSessions(state_directory=str(tmp_path / "state"))
    first, second = uuid4(), uuid4()
    async with _scope(stub):
        agent = claude_code_agent("live", sessions=sessions)
        await _say(agent, first, "alpha")
        await sessions.fork(agent.identity.uri, first, into=second)
        await sessions.delete(agent.identity.uri, first)
        assert [item.thread for item in await sessions.threads()] == [second]
        await _say(agent, second, "bravo")  # the fork does not depend on the deleted root
        await _say(agent, first, "delta")  # a new session of the deleted thread

    assert "alpha" in _sent(stub, "bravo")
    fresh = _sent(stub, "delta")
    assert "alpha" not in fresh
    assert "bravo" not in fresh


async def test_a_fork_resumes_within_a_state_directory_with_long_paths(
    stub: Stub, tmp_path: Path
) -> None:
    # Claude Code shortens and hashes the project directory of such paths, so its name has no key
    stub.add(Run(MARKER, ()))
    state = tmp_path / ("x" * 150) / ("y" * 30) / "state"
    sessions = ClaudeCodeSessions(state_directory=str(state))
    first, second = uuid4(), uuid4()
    async with _scope(stub):
        agent = claude_code_agent("live", sessions=sessions)
        await _say(agent, first, "alpha")
        await sessions.fork(agent.identity.uri, first, into=second)
        await _say(agent, second, "bravo")

    names = [path.name for path in state.glob("runs/*/claude/projects/*")]
    assert names and all(len(name) > 200 for name in names)
    assert "alpha" in _sent(stub, "bravo")
