"""Boundaries of several answers given in one stream."""

from collections.abc import AsyncGenerator, MutableSequence, Sequence
from typing import Any
from uuid import uuid4

import pytest
from haiway import ctx

from draive.agents import Agent, AgentGuardrails, AgentIdentity, AgentMemory, AgentsGroup
from draive.guardrails import GuardrailsPrivacy, guardrails_regex_pii_detector
from draive.models import ModelInput
from draive.multimodal import MultimodalContent
from draive.tools import Tool, Toolbox, tool
from draive.utils import ProcessingEvent
from tests._agent_turns import (
    IDENTITY,
    Interruption,
    ScriptedModel,
    agent_with,
    collected,
    hooked,
    is_final,
    message,
    raising_on,
    request,
    text,
)


@tool(handling="output")
async def handover(key: str) -> str:
    return f"output of {key}"


@tool
async def lookup(key: str) -> str:
    return f"result of {key}"


OUTPUT = request("o", "handover", key="o")
LOOKUP = request("a", "lookup", key="a")


async def _received(stream: AsyncGenerator[Any]) -> Sequence[Any]:
    """Texts, with identifiers of messages in place of the event ahead of their answer."""
    received: MutableSequence[Any] = []
    async for chunk in stream:
        if isinstance(chunk, ProcessingEvent):
            assert chunk.event == "agent.answer"
            assert chunk.content == MultimodalContent.empty
            received.append(chunk.meta["messages"])

        else:
            received.append(chunk.to_str())

    return received


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.asyncio
async def test_event_precedes_each_further_answer(held: bool) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start, *sent = (message(name, thread) for name in ("start", "a", "b", "c"))
    personal_data = GuardrailsPrivacy(mode="redacting", detecting=guardrails_regex_pii_detector())
    agent = Agent.generative(
        IDENTITY,
        instructions="",
        tools=Toolbox.of((lookup, handover)),
        memory=memory,
        guardrails=AgentGuardrails(output=(personal_data,)) if held else None,
    )

    async def send() -> None:
        while sent:
            await agent.send(sent.pop())
            if len(sent) != 1:
                break

    c, b, a = (str(item.identifier) for item in reversed(sent))
    model = ScriptedModel(
        (text("about it"), LOOKUP),  # not an answer
        (send, text("first")),
        (send, text("second"), OUTPUT),  # the message sent meanwhile stays behind the output
        (text("third"),),
    )
    async with ctx.scope("test", model.state):
        received = await _received(agent.respond(start))

    assert received == ["about it", "first", (c,), "second", "output of o", (b, a), "third"]


@pytest.mark.parametrize("ahead", [(), ("checking",)])
@pytest.mark.asyncio
async def test_empty_answers_keep_the_boundaries(ahead: Sequence[str]) -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    start, second, third = (message(name, thread) for name in ("start", "second", "third"))
    agent = agent_with(memory, lookup)
    model = ScriptedModel(
        *(((*map(text, ahead), LOOKUP),) if ahead else ()),
        (lambda: agent.send(second),),
        (lambda: agent.send(third),),
        (text("done"),),
    )
    async with ctx.scope("test", model.state):
        received = await _received(agent.respond(start))

    assert received == [*ahead, (str(second.identifier),), (str(third.identifier),), "done"]


@pytest.mark.asyncio
async def test_no_event_without_an_answer_before_it() -> None:
    memory, thread = AgentMemory.volatile(), uuid4()
    model = ScriptedModel((OUTPUT,), (text("first"),))
    async with ctx.scope("test", model.state):
        interrupted = agent_with(hooked(memory, recording=raising_on(is_final)), handover)
        with pytest.raises(Interruption):
            await collected(interrupted.respond(message("start", thread)))

        agent = agent_with(memory, handover)
        await agent.send(message("sent", thread))
        # the answer to the first message was streamed before, it is only stored now
        assert await _received(agent.resume(thread=thread)) == ["first"]


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("handling", ["response", "output"])
@pytest.mark.asyncio
async def test_answers_of_an_agent_used_as_a_tool_are_separated(
    handling: Any,
    grouped: bool,
) -> None:
    async def send() -> None:
        await inner.send(message("sent", thread))

    thread = uuid4()
    inner = agent_with(AgentMemory.volatile(), identity=AgentIdentity.of(name="inner"))
    used: Tool = (
        AgentsGroup.of(inner).as_tool(name="ask", handling=handling)
        if grouped
        else inner.as_tool(name="ask", handling=handling)
    )
    arguments = {"agent": "inner"} if grouped else {}
    model = ScriptedModel(
        (request("i", "ask", message="go", **arguments),),
        (send, text("first")),
        (text("second"),),
        (text("done"),),
    )
    async with ctx.scope("test", model.state):
        outer = agent_with(AgentMemory.volatile(), used)
        received = "".join(await _received(outer.respond(message("start", thread))))

    if handling == "output":
        assert received == "first\n\nsecond"

    else:
        assert received == "done"
        responses = model.contexts[-1][-1]
        assert isinstance(responses, ModelInput)
        assert responses.tool_responses[0].content.to_str() == "first\n\nsecond"
