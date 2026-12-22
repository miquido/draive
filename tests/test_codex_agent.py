import asyncio
import json
import os
import tomllib
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from haiway import State, ctx

from draive.agents import AgentException, AgentMessage
from draive.codex.agent import codex_agent
from draive.codex.client import Codex
from draive.codex.config import CodexConfig, CodexWorkspaceSandbox
from draive.codex.credentials import CodexApiKey
from draive.codex.sessions import CodexSessions
from draive.codex.types import (
    CodexApprovalAccept,
    CodexApprovalDecision,
    CodexApprovalRequest,
    CodexCommandApproval,
    CodexException,
    CodexFailed,
    CodexProtocolError,
    CodexUnavailable,
)
from draive.multimodal import Template, TemplatesRepository, TextContent
from draive.tools import tool
from tests._codex_agent_cli import write_fake_agent_codex


class Marker(State):
    value: str


@tool(description="Read the scoped marker.")
async def read_marker() -> str:
    return ctx.state(Marker).value


@tool(description="Fail without exposing the exception.")
async def fail_marker() -> str:
    raise ValueError("secret tool failure")


def _config(path: Path, scenario: str = "text") -> CodexConfig:
    return CodexConfig(environment={"SCENARIO": scenario, "EVENT_LOG": str(path / "events")})


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events").read_text().splitlines()]


def _params(events: list[dict[str, Any]], method: str) -> dict[str, Any]:
    for event in events:
        if event.get("method") == method:
            params = event["params"]
            assert isinstance(params, dict)
            return cast(dict[str, Any], params)
    raise AssertionError(f"Missing {method}")


@pytest.mark.asyncio
async def test_text_sandbox_settings_and_cleanup(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    config = _config(tmp_path).updating(
        sandbox=CodexWorkspaceSandbox(writable_roots=(str(tmp_path),)),
        shell=True,
        settings={"allow_login_shell": True, "features.apps": True},
        thread_options={"model": "custom"},
        turn_options={"effort": "high"},
    )
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="secret")),)
    ):
        chunks = [chunk async for chunk in codex_agent("writer", config=config).call(input="hello")]
    assert (
        "".join(chunk.text for chunk in chunks if isinstance(chunk, TextContent))
        == "Hello\n\nWorld"
    )
    events = _events(tmp_path)
    startup = _params(events, "thread/start")
    turn = _params(events, "turn/start")
    assert startup["sandbox"] == "workspace-write"
    assert startup["model"] == "custom"
    assert turn["sandboxPolicy"] == {
        "type": "workspaceWrite",
        "writableRoots": [
            str(tmp_path),
            str(Path(str(events[0]["home"])).parent / "shell-home"),
            str(Path(str(events[0]["home"])).parent / "shell-tmp"),
        ],
        "networkAccess": False,
        "excludeSlashTmp": True,
        "excludeTmpdirEnvVar": True,  # the temporary directory of the app-server is never writable
    }
    assert turn["effort"] == "high"
    argv = cast(list[str], events[0]["argv"])
    assert isinstance(argv, list)
    settings = tomllib.loads(events[0]["config"])
    assert settings["web_search"] == "disabled"
    assert settings["features"]["apps"] is True
    assert settings["features"]["shell_tool"] is True
    assert settings["allow_login_shell"] is True
    assert settings["project_doc_max_bytes"] == 0
    assert "secret" not in str(argv)
    pid = events[0]["pid"]
    assert isinstance(pid, int)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not Path(str(events[0]["home"])).exists()


@pytest.mark.asyncio
async def test_sessions_saved_after_failed_turn_and_isolated(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        with pytest.raises(CodexFailed) as exc:
            _ = [
                chunk
                async for chunk in codex_agent(
                    "first", sessions=sessions, config=_config(tmp_path, "failed")
                ).call(thread=thread, input="hi")
            ]
        native = exc.value.thread_id
        assert native
        _ = [
            chunk
            async for chunk in codex_agent(
                "first", sessions=sessions, config=_config(tmp_path)
            ).call(thread=thread, input="hi")
        ]
        _ = [
            chunk
            async for chunk in codex_agent(
                "second", sessions=sessions, config=_config(tmp_path)
            ).call(thread=thread, input="hi")
        ]
    events = _events(tmp_path)
    assert _params(events, "thread/resume")["threadId"] == native
    starts = [event for event in events if event.get("method") == "thread/start"]
    assert len(starts) == 2
    assert len(list((tmp_path / "state" / "threads").glob("*.json"))) == 2


@pytest.mark.asyncio
async def test_tools_and_approval(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    async with ctx.scope(
        "test",
        Marker(value="scoped"),
        disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),),
    ):
        _ = [
            chunk
            async for chunk in codex_agent(
                "tools", config=_config(tmp_path, "tool"), tools=(read_marker, fail_marker)
            ).call(input="hi")
        ]
        _ = [
            chunk
            async for chunk in codex_agent("approval", config=_config(tmp_path, "approval")).call(
                input="hi"
            )
        ]
    events = _events(tmp_path)
    dynamic = _params(events, "thread/start")["dynamicTools"]
    assert isinstance(dynamic, list) and dynamic[0]["name"] == "draive"
    replies = [event["reply"] for event in events if "reply" in event]
    assert replies[0]["result"]["contentItems"] == [{"type": "inputText", "text": "scoped"}]
    assert replies[1]["result"] == {
        "success": False,
        "contentItems": [
            {"type": "inputText", "text": "Tool fail_marker call failed with ValueError"}
        ],
    }
    assert replies[2]["result"] == {"decision": "decline"}

    async def approve(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        assert isinstance(request, CodexCommandApproval)
        assert request.item_id == "cmd"
        return CodexApprovalAccept()

    async with ctx.scope(
        "test",
        disposables=(Codex(binary=binary, credential=CodexApiKey(value="key"), handling=approve),),
    ):
        _ = [
            chunk
            async for chunk in codex_agent("approval", config=_config(tmp_path, "approval")).call(
                input="hi"
            )
        ]
    assert [event["reply"] for event in _events(tmp_path) if "reply" in event][-1]["result"] == {
        "decision": "accept"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "error"),
    [("malformed", CodexProtocolError), ("missing_thread", CodexProtocolError)],
)
async def test_bad_protocol(tmp_path: Path, scenario: str, error: type[Exception]) -> None:
    binary = write_fake_agent_codex(tmp_path)
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        with pytest.raises(error):
            _ = [
                chunk
                async for chunk in codex_agent("bad", config=_config(tmp_path, scenario)).call(
                    input="hi"
                )
            ]


@pytest.mark.asyncio
async def test_missing_dependencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with ctx.scope("test"):
        with pytest.raises(CodexUnavailable):
            _ = [
                chunk
                async for chunk in codex_agent("missing", config=_config(tmp_path)).call(input="hi")
            ]
    with pytest.raises(CodexUnavailable):
        async with Codex(binary=str(tmp_path / "missing"), credential=CodexApiKey(value="key")):
            pass
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(CodexUnavailable):
        async with Codex(binary=write_fake_agent_codex(tmp_path)):
            pass


@pytest.mark.asyncio
async def test_template_instructions_are_resolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[dict[str, Any]] = []

    def recording(**kwargs: Any) -> None:
        records.append(kwargs)

    monkeypatch.setattr(ctx, "record_info", recording)
    binary = write_fake_agent_codex(tmp_path)
    agent = codex_agent("coder", instructions=Template.of("coder_rules"), config=_config(tmp_path))

    async with ctx.scope(
        "test",
        TemplatesRepository.volatile(coder_rules="templated rules"),
        disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),),
    ):
        _ = [chunk async for chunk in agent.call(input="hi")]

    startup = _params(_events(tmp_path), "thread/start")
    assert startup["developerInstructions"] == "templated rules"
    assert {"attributes": {"instructions.template": "coder_rules"}} in records


@pytest.mark.asyncio
async def test_a_call_without_a_thread_is_refused(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    agent = codex_agent("coder", config=_config(tmp_path))

    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        # ``Agent`` binds the thread of every call, only its executor runs without one
        stream = agent._executing(AgentMessage.of("hello"))  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(AgentException, match="AgentThread is not available") as failure:
            await anext(stream)

    # the failure every agent raises, not one of a Codex run
    assert not isinstance(failure.value, CodexException)


@pytest.mark.asyncio
async def test_relative_binary_is_resolved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_fake_agent_codex(tmp_path)
    monkeypatch.chdir(tmp_path)
    async with ctx.scope(
        "test", disposables=(Codex(binary="./agent-codex", credential=CodexApiKey(value="key")),)
    ):
        _ = [
            chunk
            async for chunk in codex_agent("relative", config=_config(tmp_path)).call(input="hi")
        ]
    assert _params(_events(tmp_path), "turn/start")["threadId"]


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_permissions_profile_survives_turn(tmp_path: Path, override: bool) -> None:
    binary = write_fake_agent_codex(tmp_path)
    config = _config(tmp_path).updating(
        thread_options={"permissions": "profile"},
        turn_options={"sandboxPolicy": {"type": "readOnly"}} if override else {},
    )
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        _ = [chunk async for chunk in codex_agent("profile", config=config).call(input="hi")]
    events = _events(tmp_path)
    start = _params(events, "thread/start")
    turn = _params(events, "turn/start")
    assert start["permissions"] == "profile"
    assert "sandbox" not in start
    if override:
        assert turn["sandboxPolicy"] == {"type": "readOnly"}
    else:
        assert "sandboxPolicy" not in turn


@pytest.mark.asyncio
async def test_session_lock_wait_obeys_deadline(tmp_path: Path) -> None:
    from draive.codex.sessions import session_lock
    from draive.codex.types import CodexTimedOut
    from draive.utils._deadline import Deadline

    binary = write_fake_agent_codex(tmp_path)
    root = tmp_path / "state"
    sessions = CodexSessions(state_directory=str(root))
    thread = uuid4()
    agent = codex_agent("lock", sessions=sessions, config=_config(tmp_path).updating(timeout=0.1))
    key = sessions.identifier(agent.identity.uri, thread)
    async with session_lock(root, key, deadline=Deadline.after(30)):
        async with ctx.scope(
            "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
        ):
            with pytest.raises(CodexTimedOut, match="session lock"):
                _ = [chunk async for chunk in agent.call(thread=thread, input="hi")]
    assert not (tmp_path / "events").exists()


@pytest.mark.asyncio
async def test_resume_rejects_mismatched_thread_and_preserves_mapping(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    root = tmp_path / "state"
    sessions = CodexSessions(state_directory=str(root))
    thread = uuid4()
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        agent = codex_agent("resume", sessions=sessions, config=_config(tmp_path))
        _ = [chunk async for chunk in agent.call(thread=thread, input="hi")]
        mapping = root / "threads" / f"{sessions.identifier(agent.identity.uri, thread)}.json"
        original = mapping.read_text()
        bad = codex_agent("resume", sessions=sessions, config=_config(tmp_path, "mismatch"))
        with pytest.raises(CodexProtocolError, match="unexpected thread"):
            _ = [chunk async for chunk in bad.call(thread=thread, input="hi")]
        assert mapping.read_text() == original
    assert _params(_events(tmp_path), "thread/resume")["excludeTurns"] is True


@pytest.mark.asyncio
async def test_changed_tools_rejects_resume(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        agent = codex_agent("tools", sessions=sessions, config=_config(tmp_path))
        _ = [chunk async for chunk in agent.call(thread=thread, input="hi")]
        changed = codex_agent(
            "tools", sessions=sessions, config=_config(tmp_path), tools=(read_marker,)
        )
        with pytest.raises(ValueError, match="tools changed"):
            _ = [chunk async for chunk in changed.call(thread=thread, input="hi")]
    assert len([event for event in _events(tmp_path) if event.get("method") == "initialize"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_scenario", ["text", "missing_rollout"])
async def test_pending_thread_resume_or_recreate(tmp_path: Path, resume_scenario: str) -> None:
    binary = write_fake_agent_codex(tmp_path)
    root = tmp_path / "state"
    sessions = CodexSessions(state_directory=str(root))
    thread = uuid4()
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        agent = codex_agent("pending", sessions=sessions, config=_config(tmp_path, "before_turn"))
        with pytest.raises(CodexFailed):
            _ = [chunk async for chunk in agent.call(thread=thread, input="hi")]
        mapping = root / "threads" / f"{sessions.identifier(agent.identity.uri, thread)}.json"
        pending = json.loads(mapping.read_text())
        assert pending["pending"] is True
        retry = codex_agent("pending", sessions=sessions, config=_config(tmp_path, resume_scenario))
        _ = [chunk async for chunk in retry.call(thread=thread, input="hi")]
        committed = json.loads(mapping.read_text())
        assert committed["pending"] is False
        assert (committed["thread_id"] == pending["thread_id"]) is (resume_scenario == "text")
    events = _events(tmp_path)
    assert _params(events, "thread/resume")["threadId"] == pending["thread_id"]
    assert len([e for e in events if e.get("method") == "thread/start"]) == (
        2 if resume_scenario == "missing_rollout" else 1
    )


@pytest.mark.asyncio
async def test_missing_committed_thread_does_not_recreate(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    thread = uuid4()
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        agent = codex_agent("committed", sessions=sessions, config=_config(tmp_path))
        _ = [chunk async for chunk in agent.call(thread=thread, input="hi")]
        retry = codex_agent(
            "committed", sessions=sessions, config=_config(tmp_path, "missing_rollout")
        )
        with pytest.raises(CodexUnavailable):
            _ = [chunk async for chunk in retry.call(thread=thread, input="hi")]
    assert len([e for e in _events(tmp_path) if e.get("method") == "thread/start"]) == 1


@pytest.mark.asyncio
async def test_stalled_turn_timeout_cleans_process(tmp_path: Path) -> None:
    from draive.codex.types import CodexTimedOut

    binary = write_fake_agent_codex(tmp_path)
    config = _config(tmp_path, "stall").updating(timeout=1.0, stop_grace=0.1)
    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        with pytest.raises(CodexTimedOut):
            _ = [chunk async for chunk in codex_agent("stall", config=config).call(input="hi")]
    event = _events(tmp_path)[0]
    with pytest.raises(ProcessLookupError):
        os.kill(event["pid"], 0)
    assert not Path(event["home"]).exists()


@pytest.mark.asyncio
async def test_concurrent_sessions_have_isolated_settings(tmp_path: Path) -> None:
    binary = write_fake_agent_codex(tmp_path)
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    first = codex_agent(
        "one", sessions=sessions, config=_config(tmp_path).updating(settings={"model": "first"})
    )
    second = codex_agent(
        "two", sessions=sessions, config=_config(tmp_path).updating(settings={"model": "second"})
    )

    async def consume(agent_name: str) -> None:
        agent = first if agent_name == "one" else second
        _ = [chunk async for chunk in agent.call(input="hi")]

    async with ctx.scope(
        "test", disposables=(Codex(binary=binary, credential=CodexApiKey(value="key")),)
    ):
        await asyncio.gather(consume("one"), consume("two"))
    starts = [event for event in _events(tmp_path) if "config" in event]
    assert len(starts) == 2
    assert len({event["home"] for event in starts}) == 2
    assert {tomllib.loads(event["config"])["model"] for event in starts} == {"first", "second"}
