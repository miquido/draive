import inspect
from collections.abc import AsyncIterable, MutableSequence, Sequence
from typing import Any
from uuid import uuid4

import pytest
from haiway import Meta, ctx

from draive import (
    Agent,
    Skill,
    SkillResource,
    SkillResourceMissing,
    SkillVerificationFailed,
    Toolbox,
)
from draive.agents import AgentMemory
from draive.models import (
    GenerativeModel,
    ModelContextElement,
    ModelInput,
    ModelOutputChunk,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
)
from draive.multimodal import TextContent
from draive.resources import ResourceContent

_SKILL_MD = b"---\nname: demo\ndescription: Demo skill.\n---\nFollow the demo."


def _dynamic_skill(files: dict[str, bytes], calls: MutableSequence[str]) -> Skill:
    async def loading(path: str, /) -> ResourceContent:
        calls.append(path)
        return ResourceContent.of(files[path])

    def unlisted(skill: str, /, *, source: str, path: str) -> SkillResourceMissing:
        raise AssertionError("a dynamic skill lists no files")

    # the private construction path remote skills of draive.mcp are built through
    return Skill(
        name="demo",
        description="Demo skill.",
        resources="dynamic",
        meta=Meta.empty,
        _loading=loading,
        _source="test",
        _unlisted=unlisted,
    )


def _reading_model(
    path: str,
    *,
    seen_instructions: MutableSequence[str],
    responses: MutableSequence[ModelToolResponse],
) -> GenerativeModel:
    async def generating(
        *,
        instructions: str,
        tools: ModelTools,
        context: Sequence[ModelContextElement],
        output: Any,
        **extra: Any,
    ) -> AsyncIterable[ModelOutputChunk]:
        seen_instructions.append(instructions)
        last = context[-1]
        if isinstance(last, ModelInput) and last.tool_responses:
            responses.extend(last.tool_responses)
            yield TextContent.of("done")

        else:
            yield ModelToolRequest.of("read", tool="read_resource", arguments={"path": path})

    return GenerativeModel(generating=generating)


@pytest.mark.asyncio
async def test_agent_from_skill_loads_instructions_at_every_turn() -> None:
    calls: MutableSequence[str] = []
    skill = _dynamic_skill({"SKILL.md": _SKILL_MD, "a.md": b"a"}, calls)

    agent = Agent.from_skill(skill)
    assert calls == []

    instructions: MutableSequence[str] = []
    responses: MutableSequence[ModelToolResponse] = []
    model = _reading_model("a.md", seen_instructions=instructions, responses=responses)
    async with ctx.scope("test", model):
        for _ in range(2):
            _ = [chunk async for chunk in agent.call(thread=uuid4(), input="hello")]

    assert calls.count("SKILL.md") == 2
    assert instructions == ["Follow the demo."] * 4  # two completions in each turn
    assert [response.status for response in responses] == ["success", "success"]


@pytest.mark.asyncio
async def test_agent_from_skill_turn_fails_with_instructions_failure() -> None:
    async def loading(path: str, /) -> ResourceContent:
        raise SkillVerificationFailed("demo", source="test", reason="digest")

    skill = Skill(
        name="demo",
        description="Demo skill.",
        resources={"SKILL.md": SkillResource.of("SKILL.md")},
        meta=Meta.empty,
        _loading=loading,
        _source="test",
        _unlisted=lambda skill, /, *, source, path: SkillResourceMissing(skill, path=path),
    )
    agent = Agent.from_skill(skill)

    model = _reading_model("a.md", seen_instructions=[], responses=[])
    async with ctx.scope("test", model):
        with pytest.raises(SkillVerificationFailed) as exc_info:
            _ = [chunk async for chunk in agent.call(thread=uuid4(), input="hello")]

    assert exc_info.value.reason == "digest"


def test_agent_generative_signature_is_unchanged() -> None:
    parameters = inspect.signature(Agent.generative).parameters

    assert {name: parameter.default for name, parameter in parameters.items()} == {
        "agent": inspect.Parameter.empty,
        "description": "",
        "instructions": inspect.Parameter.empty,
        "tools": Toolbox.empty,
        "memory": AgentMemory.disabled,
        "output": "auto",
        "max_iterations": 32,
        "guardrails": None,
        "meta": None,
    }
    assert [parameter.kind for parameter in parameters.values()] == [
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        *[inspect.Parameter.KEYWORD_ONLY] * 8,
    ]


@pytest.mark.asyncio
async def test_agents_from_one_dynamic_skill_cap_reads_separately() -> None:
    calls: MutableSequence[str] = []
    skill = _dynamic_skill(
        {"SKILL.md": _SKILL_MD, "big.bin": bytes(16_777_217), "small.bin": bytes(1_000)},
        calls,
    )
    first = Agent.from_skill(skill)
    second = Agent.from_skill(skill)

    first_responses: MutableSequence[ModelToolResponse] = []
    second_responses: MutableSequence[ModelToolResponse] = []
    async with ctx.scope(
        "test",
        _reading_model("big.bin", seen_instructions=[], responses=first_responses),
    ):
        _ = [chunk async for chunk in first.call(thread=uuid4(), input="read big")]

    async with ctx.scope(
        "test",
        _reading_model("small.bin", seen_instructions=[], responses=first_responses),
    ):
        _ = [chunk async for chunk in first.call(thread=uuid4(), input="read small")]

    async with ctx.scope(
        "test",
        _reading_model("small.bin", seen_instructions=[], responses=second_responses),
    ):
        _ = [chunk async for chunk in second.call(thread=uuid4(), input="read small")]

    assert [response.status for response in first_responses] == ["error", "error"]
    assert "size verification failed" in first_responses[0].content.to_str()
    assert [response.status for response in second_responses] == ["success"]
