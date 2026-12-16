"""Usage of calls which resume a session, against the real executable - the model is a stub.

Skipped unless ``DRAIVE_CLAUDE_SMOKE=1`` and ``claude`` is on the PATH, nothing leaves the machine.
"""

import os
import shutil
from collections.abc import AsyncGenerator
from pathlib import Path
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from haiway import ctx

from draive import Agent
from draive.claude import (
    ClaudeCode,
    ClaudeCodeApiKey,
    ClaudeCodeConfig,
    ClaudeCodeSessions,
    claude_code_agent,
)
from draive.utils import ProcessingEvent
from tests._claude_live_stub import Run, Stub

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CLAUDE_SMOKE") != "1" or shutil.which("claude") is None,
        reason="live runs of Claude Code need DRAIVE_CLAUDE_SMOKE=1 and claude on the PATH",
    ),
]

MARKER = "RUN-USAGE"


@pytest_asyncio.fixture
async def stub() -> AsyncGenerator[Stub]:
    async with Stub() as running:
        yield running


async def _events(agent: Agent, thread: UUID, word: str) -> list[ProcessingEvent]:
    return [
        chunk
        async for chunk in agent.call(input=f"{MARKER} {word}", thread=thread)
        if isinstance(chunk, ProcessingEvent)
    ]


async def test_a_resumed_session_reports_only_the_usage_of_its_call(
    stub: Stub, tmp_path: Path
) -> None:
    # every request of the stub uses 10 input and 5 output tokens
    stub.add(Run(MARKER, ()))
    sessions = ClaudeCodeSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "live",
        ClaudeCodeConfig(model="sonnet", timeout=120, stop_grace=5),
        disposables=(ClaudeCode(credential=ClaudeCodeApiKey(value="dummy"), base_url=stub.url),),
    ):
        agent = claude_code_agent("live", sessions=sessions)
        first = await _events(agent, thread, "alpha")
        second = await _events(agent, thread, "bravo")  # resumes the session of the first

    for events in (first, second):
        (result,) = [event for event in events if event.event == "claude_code.result"]
        usage = [event for event in events if event.event == "claude_code.usage"]
        assert usage
        assert (result.meta.get("input_tokens"), result.meta.get("output_tokens")) == (
            10 * len(usage),
            5 * len(usage),
        )
        assert sum(int(str(event.meta.get("input_tokens"))) for event in usage) == (
            result.meta.get("input_tokens")
        )
        assert sum(int(str(event.meta.get("output_tokens"))) for event in usage) == (
            result.meta.get("output_tokens")
        )
        assert all(event.meta.get("output_tokens") == 5 for event in usage)

    (resumed,) = [event for event in second if event.event == "claude_code.result"]
    (started,) = [event for event in first if event.event == "claude_code.result"]
    assert resumed.meta.get("session") == started.meta.get("session")
    # the cost of the session counts both calls, the cost of the call only its own
    assert resumed.meta.get("cost_usd") == started.meta.get("cost_usd")
    assert float(str(resumed.meta.get("session_cost_usd"))) > float(
        str(resumed.meta.get("cost_usd"))
    )
