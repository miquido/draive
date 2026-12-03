import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from haiway import State, ctx

from draive import Template, TemplatesRepository, TextContent
from draive.codex import (
    Codex,
    CodexApiKey,
    CodexConfig,
    CodexIsolatedProject,
    CodexProjectContext,
    CodexProjectInstructions,
    CodexSessions,
    CodexTrustedProject,
    codex_agent,
)
from draive.tools import tool
from tests._codex_live_provider import (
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


async def run(config: CodexConfig, **kwargs: Any) -> None:
    agent = codex_agent("smoke", config=config, **kwargs)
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


async def test_raw_turn_and_thread_options(tmp_path: Path) -> None:
    async with (
        live_provider() as provider,
        ctx.scope("smoke", disposables=(Codex(credential=CodexApiKey(value="smoke-not-real")),)),
    ):
        await run(
            codex_config(tmp_path, provider).updating(
                model="gpt-5.2-codex",
                thread_options={"model": "gpt-5.3-codex"},
                turn_options={
                    "effort": "low",
                    "outputSchema": {
                        "type": "object",
                        "properties": {"result": {"type": "string"}},
                        "required": ["result"],
                        "additionalProperties": False,
                    },
                },
            )
        )
    request = provider.requests[0]
    assert request["model"] == "gpt-5.3-codex"
    assert request["reasoning"]["effort"] == "low"
    assert request["text"]["format"]["schema"]["properties"] == {"result": {"type": "string"}}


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
