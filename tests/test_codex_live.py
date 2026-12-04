import asyncio
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from haiway import State, ctx

from draive import (
    Agent,
    ArtifactContent,
    Template,
    TemplatesRepository,
    TextContent,
)
from draive.codex import (
    Codex,
    CodexApiKey,
    CodexAuthenticationFailed,
    CodexConfig,
    CodexErrored,
    CodexHTTPMCPServer,
    CodexIsolatedProject,
    CodexProjectContext,
    CodexProjectInstructions,
    CodexSessions,
    CodexStdioMCPServer,
    CodexTrustedProject,
    codex_agent,
)
from draive.tools import Tool, Toolbox, tool
from draive.utils import ProcessingEvent
from tests._codex_live_provider import (
    LiveProvider,
    advertised_names,
    advertised_tools,
    bundled_model_slugs,
    codex_config,
    live_provider,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("DRAIVE_CODEX_SMOKE") != "1" or shutil.which("codex") is None,
        reason="requires DRAIVE_CODEX_SMOKE=1 and an installed codex CLI",
    ),
]


class Marker(State):
    value: str


@tool(description="Read the scoped marker.")
async def read_marker() -> str:
    return ctx.state(Marker).value


async def run(
    config: CodexConfig,
    *,
    instructions: Template | str = "",
    tools: Toolbox | Iterable[Tool] = Toolbox.empty,
) -> None:
    agent = codex_agent("smoke", config=config, instructions=instructions, tools=tools)
    chunks = [chunk async for chunk in agent.call(input="SMOKE_PROMPT")]
    assert "".join(chunk.text for chunk in chunks if isinstance(chunk, TextContent)) == "SMOKE_OK"


def inputs(request: dict[str, Any]) -> str:
    return json.dumps(request["input"])


async def test_defaults_and_instructions(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            TemplatesRepository.volatile(rules="TEMPLATE_MARKER"),
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        await run(codex_config(tmp_path, provider), instructions=Template.of("rules"))
        await run(codex_config(tmp_path, provider), instructions="LITERAL_INSTRUCTION_MARKER")
    assert "LITERAL_INSTRUCTION_MARKER" in inputs(provider.requests[1])
    request = provider.requests[0]
    assert advertised_tools(request) == []
    text = inputs(request)
    assert "TEMPLATE_MARKER" in text
    assert "read-only" in text
    assert "Network access is restricted" in text
    assert "Approval policy is currently never" in text


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"shell": True}, "exec_command"),
        ({"settings": {"tools.update_plan.enabled": True}}, "update_plan"),
        ({"settings": {"features.view_image": True}}, "view_image"),
    ],
)
async def test_tool_options(tmp_path: Path, override: dict[str, Any], expected: str) -> None:
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        base = codex_config(tmp_path, provider)
        overrides = dict(override)
        if "settings" in overrides:
            overrides["settings"] = {**base.settings, **overrides["settings"]}
        await run(base.updating(**overrides))
    assert expected in {name.rpartition(".")[2] for name in advertised_names(provider.requests[0])}


@pytest.mark.parametrize("mode", ["disabled", "cached", "indexed", "live"])
async def test_web_search_and_model(tmp_path: Path, mode: str) -> None:
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        await run(
            codex_config(tmp_path, provider).updating(
                model="gpt-5.5", web_search=mode, effort="high"
            )
        )
    request = provider.requests[0]
    assert request["model"] == "gpt-5.5"
    assert request["reasoning"]["effort"] == "high"
    tools = advertised_tools(request)
    assert any(tool["type"] == "web_search" for tool in tools) is (mode != "disabled")
    if mode != "disabled":
        search = next(tool for tool in tools if tool["type"] == "web_search")
        assert search["external_web_access"] is (mode in ("indexed", "live"))
        assert search.get("indexed_web_access", False) is (mode == "indexed")


@pytest.mark.parametrize(
    ("project", "instructions", "settings"),
    [
        (CodexIsolatedProject(), False, False),
        (CodexProjectInstructions(), True, False),
        (CodexTrustedProject(instructions=False), False, True),
        (CodexTrustedProject(), True, True),
    ],
)
async def test_project_loading(
    tmp_path: Path, project: CodexProjectContext, instructions: bool, settings: bool
) -> None:
    (tmp_path / "AGENTS.md").write_text("PROJECT_INSTRUCTION_MARKER")
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "config.toml").write_text('model_reasoning_effort = "high"\n')
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        await run(codex_config(tmp_path, provider).updating(project=project))
    request = provider.requests[0]
    assert ("PROJECT_INSTRUCTION_MARKER" in inputs(request)) is instructions
    assert (request["reasoning"].get("effort") == "high") is settings


@pytest.mark.parametrize("project", [CodexProjectInstructions(), CodexTrustedProject()])
async def test_instruction_limit_in_settings(tmp_path: Path, project: CodexProjectContext) -> None:
    (tmp_path / "AGENTS.md").write_text("PROJECT_INSTRUCTION_MARKER")
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        base = codex_config(tmp_path, provider)
        await run(
            base.updating(project=project, settings={**base.settings, "project_doc_max_bytes": 0})
        )
    assert "PROJECT_INSTRUCTION_MARKER" not in inputs(provider.requests[0])


async def test_instruction_only_sessions_keep_one_initial_snapshot(tmp_path: Path) -> None:
    guidance = tmp_path / "AGENTS.md"
    guidance.write_text("INITIAL_PROJECT_MARKER")
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        agent = codex_agent(
            "snapshot",
            config=codex_config(tmp_path, provider).updating(project=CodexProjectInstructions()),
            sessions=CodexSessions(state_directory=str(tmp_path / "state")),
        )
        thread = uuid4()
        _ = [chunk async for chunk in agent.call(thread=thread, input="FIRST")]
        guidance.write_text("CHANGED_PROJECT_MARKER")
        _ = [chunk async for chunk in agent.call(thread=thread, input="SECOND")]
    assert inputs(provider.requests[0]).count("INITIAL_PROJECT_MARKER") == 1
    assert inputs(provider.requests[1]).count("INITIAL_PROJECT_MARKER") == 1
    assert "CHANGED_PROJECT_MARKER" not in inputs(provider.requests[1])


async def test_project_guidance_is_included_with_raw_turn_input(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("PROJECT_INSTRUCTION_MARKER")
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        await run(
            codex_config(tmp_path, provider).updating(
                project=CodexProjectInstructions(),
                turn_options={"input": [{"type": "text", "text": "RAW_PROMPT_MARKER"}]},
            )
        )
    assert "PROJECT_INSTRUCTION_MARKER" in inputs(provider.requests[0])
    assert "RAW_PROMPT_MARKER" in inputs(provider.requests[0])


async def test_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        sessions = CodexSessions(state_directory=str(tmp_path / "state"))
        first = codex_agent("first", sessions=sessions, config=codex_config(tmp_path, provider))
        second = codex_agent("second", sessions=sessions, config=codex_config(tmp_path, provider))
        thread = uuid4()
        for agent, thread_id, prompt in (
            (first, thread, "FIRST_HISTORY_MARKER"),
            (first, thread, "SECOND_PROMPT"),
            (first, uuid4(), "OTHER_THREAD"),
            (second, thread, "OTHER_AGENT"),
        ):
            _ = [chunk async for chunk in agent.call(thread=thread_id, input=prompt)]
    assert "FIRST_HISTORY_MARKER" in inputs(provider.requests[1])
    assert "FIRST_HISTORY_MARKER" not in inputs(provider.requests[2])
    assert "FIRST_HISTORY_MARKER" not in inputs(provider.requests[3])
    assert not list(tmp_path.rglob("auth.json"))
    assert not list(tmp_path.glob("draive-codex-*"))


async def test_dynamic_tool(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            Marker(value="SCOPED_MARKER"),
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        provider.responses.append(
            (
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "namespace": "draive",
                    "name": "read_marker",
                    "arguments": "{}",
                },
            )
        )
        await run(codex_config(tmp_path, provider), tools=(read_marker,))
    assert advertised_names(provider.requests[0]) == {"draive.read_marker"}
    assert "SCOPED_MARKER" in inputs(provider.requests[1])


async def test_dynamic_tool_events_precede_the_execution(tmp_path: Path) -> None:
    executed: list[str] = []

    @tool(name="observed_marker", description="Read the marker.")
    async def observed_marker() -> str:
        executed.append("observed_marker")
        return "OBSERVED"

    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        provider.responses.append(
            (
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "namespace": "draive",
                    "name": "observed_marker",
                    "arguments": "{}",
                },
            )
        )
        agent = codex_agent(
            "ordering", config=codex_config(tmp_path, provider), tools=(observed_marker,)
        )
        seen = [
            (chunk.event, list(executed), dict(chunk.meta), chunk.content.to_str())
            async for chunk in agent.call(input="SMOKE_PROMPT")
            if isinstance(chunk, ProcessingEvent) and chunk.event.startswith("codex.tool_")
        ]
    assert seen == [
        (
            "codex.tool_use",
            [],
            {"tool": "observed_marker", "identifier": "call_1", "arguments": "{}"},
            "",
        ),
        (
            "codex.tool_result",
            ["observed_marker"],
            {"tool": "observed_marker", "identifier": "call_1", "failed": False, "duration_ms": 0},
            "OBSERVED",
        ),
    ]


async def test_plain_run_emits_no_warning_event(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        chunks = [
            chunk
            async for chunk in codex_agent("plain", config=codex_config(tmp_path, provider)).call(
                input="SMOKE_PROMPT"
            )
        ]
    assert [
        c for c in chunks if isinstance(c, ProcessingEvent) and c.event == "codex.warning"
    ] == []


async def test_reasoning_summary_and_structured_output(tmp_path: Path) -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        provider.responses.append(
            (
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "SUMMARY_TEXT"}],
                },
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": '{"answer": "42"}', "annotations": []}
                    ],
                },
            )
        )
        agent = codex_agent(
            "structured",
            config=codex_config(tmp_path, provider).updating(
                reasoning_summary="detailed", output_schema=schema
            ),
        )
        chunks = [chunk async for chunk in agent.call(input="SMOKE_PROMPT")]
    request = provider.requests[0]
    assert request["reasoning"]["summary"] == "detailed"
    assert request["text"]["format"]["schema"] == schema
    artifacts = [chunk for chunk in chunks if isinstance(chunk, ArtifactContent)]
    assert len(artifacts) == 1
    assert artifacts[0].category == "codex.structured_output"
    assert artifacts[0].artifact == {"answer": "42"}
    events = [chunk for chunk in chunks if isinstance(chunk, ProcessingEvent)]
    (result,) = [event for event in events if event.event == "codex.result"]
    assert chunks.index(artifacts[0]) < chunks.index(result)
    assert {"duration_ms", "thread_total_tokens"} <= set(result.meta)
    reasoning = [event.content.to_str() for event in events if event.event == "codex.reasoning"]
    assert reasoning == ["SUMMARY_TEXT"]


@pytest.mark.parametrize(
    ("status", "error", "expected", "kind"),
    [
        (
            401,
            {"message": "SENTINEL_AUTH_REJECTED", "code": "invalid_api_key"},
            CodexAuthenticationFailed,
            "authentication",
        ),
        (
            429,
            {"message": "SENTINEL_RATE_LIMITED", "code": "rate_limit_exceeded"},
            CodexErrored,
            "rate_limit",
        ),
        (
            429,
            {"message": "SENTINEL_QUOTA_EXHAUSTED", "type": "insufficient_quota"},
            CodexErrored,
            "usage_limit",
        ),
        (
            503,
            {"message": "SENTINEL_SERVER_BUSY", "type": "server_error"},
            CodexErrored,
            "overloaded",
        ),
        (
            404,
            {"message": "SENTINEL_MODEL_MISSING", "code": "model_not_found"},
            CodexErrored,
            "model_unavailable",
        ),
        (
            400,
            {"message": "SENTINEL_CONTEXT_TOO_LONG", "code": "context_length_exceeded"},
            CodexErrored,
            "context_overflow",
        ),
        (400, {"message": "SENTINEL_OTHER_FAILURE", "code": "other"}, CodexErrored, "other"),
    ],
)
async def test_provider_errors_are_typed(
    tmp_path: Path, status: int, error: dict[str, str], expected: type[CodexErrored], kind: str
) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        provider.failures.append((status, error))
        with pytest.raises(expected) as raised:
            _ = [
                chunk
                async for chunk in codex_agent(
                    "failing", config=codex_config(tmp_path, provider)
                ).call(input="SMOKE_PROMPT")
            ]
    assert raised.value.kind == kind
    assert error["message"] not in str(raised.value)


async def test_raw_turn_and_thread_options(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        await run(
            codex_config(tmp_path, provider).updating(
                model="gpt-5.2-codex",
                thread_options={"model": "gpt-5.3-codex"},
                turn_options={"effort": "low"},
            )
        )
    request = provider.requests[0]
    assert request["model"] == "gpt-5.3-codex"
    assert request["reasoning"]["effort"] == "low"


async def test_read_only_permission_profile(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        await run(
            codex_config(tmp_path, provider).updating(
                experimental_api=True, thread_options={"permissions": ":read-only"}
            )
        )
    text = inputs(provider.requests[0])
    assert "read-only" in text
    assert "Network access is restricted" in text


@pytest.mark.parametrize("slug", bundled_model_slugs())
async def test_no_tools_advertised_on_bundled_models(tmp_path: Path, slug: str) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        await run(codex_config(tmp_path, provider).updating(model=slug))
    request = provider.requests[0]
    assert request["model"] == slug
    assert advertised_tools(request) == []


async def test_shell_on_default_model_advertises_only_direct_execution(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        await run(codex_config(tmp_path, provider).updating(shell=True))
    names = advertised_names(provider.requests[0])
    assert "functions.exec_command" in names
    assert not {name for name in names if "spawn_agent" in name or "collaboration" in name}
    assert not {name for name in names if name.rpartition(".")[2] == "exec"}


async def test_disabled_features_are_known_to_the_installed_codex() -> None:
    binary = shutil.which("codex")
    assert binary is not None
    process = await asyncio.create_subprocess_exec(
        binary,
        "features",
        "list",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=30)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 0
    listing = output.decode()
    stages = {columns[0]: columns[1:-1] for columns in map(str.split, listing.splitlines())}
    features = CodexConfig().options()["features"]
    assert isinstance(features, dict)
    for name in features:
        assert name in stages, f"unknown feature {name}"
        assert stages[name] != ["removed"], f"removed feature {name}"


async def test_commentary_phase_is_progress_not_answer(tmp_path: Path) -> None:
    from draive.utils import ProcessingEvent

    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        provider.responses.append(
            (
                {
                    "type": "message",
                    "id": "msg_commentary",
                    "role": "assistant",
                    "status": "completed",
                    "phase": "commentary",
                    "content": [
                        {"type": "output_text", "text": "PROGRESS_NOTE", "annotations": []}
                    ],
                },
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "ls"}),
                },
            )
        )
        agent = codex_agent(
            "commentary", config=codex_config(tmp_path, provider).updating(shell=True)
        )
        chunks = [chunk async for chunk in agent.call(input="SMOKE_PROMPT")]
    assert "".join(c.text for c in chunks if isinstance(c, TextContent)) == "SMOKE_OK"
    notes = [c for c in chunks if isinstance(c, ProcessingEvent) and c.event == "codex.commentary"]
    assert [note.meta["text"] for note in notes] == ["PROGRESS_NOTE"]


async def test_stdio_mcp_servers_are_configured_and_start_failures_reported(
    tmp_path: Path,
) -> None:
    server = Path(__file__).with_name("_codex_mcp_server.py")
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        config = codex_config(tmp_path, provider).updating(
            mcp_servers={
                "good": CodexStdioMCPServer(command=sys.executable, arguments=(str(server),)),
                "broken": CodexStdioMCPServer(command=str(tmp_path / "missing-binary")),
            }
        )
        agent = codex_agent("smoke", config=config)
        chunks = [chunk async for chunk in agent.call(input="SMOKE_PROMPT")]
    # MCP tools are deferred behind tool search, advertised only when a server is configured
    assert {"functions.list_mcp_resources", "tool_search"} <= advertised_names(provider.requests[0])
    failed = [
        chunk
        for chunk in chunks
        if isinstance(chunk, ProcessingEvent) and chunk.event == "codex.mcp_server"
    ]
    assert {str(event.meta["name"]) for event in failed} == {"broken"}


async def test_stdio_mcp_server_environment_holds_only_its_own_secrets(tmp_path: Path) -> None:
    server = Path(__file__).with_name("_codex_mcp_server.py")
    environments = {"first": tmp_path / "first.json", "second": tmp_path / "second.json"}
    async with (
        live_provider() as provider,
        ctx.scope(
            "smoke",
            disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
        ),
    ):
        config = codex_config(tmp_path, provider).updating(
            mcp_servers={
                "first": CodexStdioMCPServer(
                    command=sys.executable,
                    arguments=(str(server), str(environments["first"])),
                    secrets={"KEY": "first-secret"},
                ),
                "second": CodexStdioMCPServer(
                    command=sys.executable,
                    arguments=(str(server), str(environments["second"])),
                    secrets={"KEY": "second-secret"},
                ),
                "remote": CodexHTTPMCPServer(url="http://127.0.0.1:9/mcp", bearer_token="tok"),
            }
        )
        await run(config)
    first = json.loads(environments["first"].read_text())
    second = json.loads(environments["second"].read_text())
    assert {k: v for k, v in first.items() if k.startswith("DRAIVE_MCP_")} == {
        "DRAIVE_MCP_0_KEY": "first-secret"
    }
    assert {k: v for k, v in second.items() if k.startswith("DRAIVE_MCP_")} == {
        "DRAIVE_MCP_1_KEY": "second-secret"
    }
    assert "smoke-not-real" not in json.dumps([first, second])


async def test_http_mcp_server_receives_the_bearer_token_from_the_environment(
    tmp_path: Path,
) -> None:
    heads: list[bytes] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            heads.append(await reader.readuntil(b"\r\n\r\n"))
        except asyncio.IncompleteReadError, ConnectionResetError:
            pass
        writer.write(b"HTTP/1.1 500 Failure\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    assert server.sockets
    port = server.sockets[0].getsockname()[1]
    try:
        async with (
            live_provider() as provider,
            ctx.scope(
                "smoke",
                disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),),
            ),
        ):
            config = codex_config(tmp_path, provider).updating(
                mcp_servers={
                    "remote": CodexHTTPMCPServer(
                        url=f"http://127.0.0.1:{port}/mcp", bearer_token="smoke-mcp-token"
                    )
                }
            )
            await run(config)
    finally:
        server.close()
        await server.wait_closed()
    assert any(b"Bearer smoke-mcp-token" in head for head in heads)


def configuration(path: Path, provider: LiveProvider, managed: bool) -> CodexConfig:
    # a managed workspace lives within the root of the session, a configured one is shared
    config = codex_config(path, provider)
    return config.updating(directory=None) if managed else config


async def say(agent: Agent, thread: UUID, word: str) -> None:
    _ = [chunk async for chunk in agent.call(input=f"WORD_{word}", thread=thread)]


def sent(provider: LiveProvider, word: str) -> str:
    # the input of the latest request which carries the word
    requests = [
        json.dumps(request["input"])
        for request in provider.requests
        if f"WORD_{word}" in json.dumps(request["input"])
    ]
    assert requests, f"no request carried {word}"
    return requests[-1]


@pytest.mark.parametrize("managed", [False, True], ids=["configured", "managed"])
async def test_forks_share_the_history_until_they_diverge(tmp_path: Path, managed: bool) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    first, second = uuid4(), uuid4()
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        config = configuration(tmp_path, provider, managed)
        agent = codex_agent("fork", sessions=sessions, config=config)
        await say(agent, first, "ALPHA")
        info = await sessions.fork(agent.identity.uri, first, into=second)
        assert info.thread == second
        source_key = CodexSessions.identifier(agent.identity.uri, first)
        copied = tmp_path / "state" / "runs" / CodexSessions.identifier(agent.identity.uri, second)
        rollouts = list((copied / "codex" / "sessions").rglob("*.jsonl"))
        assert rollouts  # the history of the thread is copied ...
        for path in (path for path in (copied / "codex").rglob("*") if path.is_file()):
            assert source_key.encode() not in path.read_bytes()  # ... pointing at the new root
        await say(agent, second, "BRAVO")
        await say(agent, first, "CHARLIE")
        listed = await sessions.threads(agent.identity.uri)

    forked = sent(provider, "BRAVO")
    assert "WORD_ALPHA" in forked  # the fork continues the history it was made from
    assert "WORD_CHARLIE" not in forked
    original = sent(provider, "CHARLIE")
    assert "WORD_ALPHA" in original
    assert "WORD_BRAVO" not in original  # and the threads diverge from there
    assert {item.thread for item in listed} == {first, second}
    assert not list((tmp_path / "state" / "runs").glob(".*"))
    assert tmp_path.exists()  # a configured directory is shared, never removed


@pytest.mark.parametrize("managed", [False, True], ids=["configured", "managed"])
async def test_a_deleted_session_leaves_its_fork_and_starts_again(
    tmp_path: Path, managed: bool
) -> None:
    sessions = CodexSessions(state_directory=str(tmp_path / "state"))
    first, second = uuid4(), uuid4()
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        config = configuration(tmp_path, provider, managed)
        agent = codex_agent("fork", sessions=sessions, config=config)
        await say(agent, first, "ALPHA")
        await sessions.fork(agent.identity.uri, first, into=second)
        await sessions.delete(agent.identity.uri, first)
        assert [item.thread for item in await sessions.threads()] == [second]
        await say(agent, second, "BRAVO")  # the fork does not depend on the deleted root
        await say(agent, first, "DELTA")  # a new session of the deleted thread

    assert "WORD_ALPHA" in sent(provider, "BRAVO")
    fresh = sent(provider, "DELTA")
    assert "WORD_ALPHA" not in fresh
    assert "WORD_BRAVO" not in fresh
