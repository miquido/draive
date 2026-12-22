from asyncio import sleep
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from haiway import Meta, ctx

from draive.agents import AgentGuardrails, AgentIdentity, AgentMemory, AgentThread
from draive.agents.agent import _generative_step  # pyright: ignore[reportPrivateUsage]
from draive.conversation import Conversation
from draive.conversation.state import ConversationMemory
from draive.conversation.types import (
    ConversationAssistantTurn,
    ConversationEvent,
    ConversationUserTurn,
)
from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelContextElement,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelOutputChunk,
    ModelReasoning,
    ModelReasoningChunk,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
)
from draive.multimodal import MultimodalContent, TextContent
from draive.steps import Step, StepState
from draive.tools import Tool, Toolbox, tool
from draive.tools.types import ToolOutputChunk
from draive.utils import ProcessingEvent

_EPOCH: datetime = datetime(2000, 1, 1, tzinfo=UTC)

_REASONING_1 = ModelReasoningChunk.of(TextContent.of("thinking"))
_TEXT_1 = TextContent.of("Let me check")
_REASONING_2 = ModelReasoningChunk.of(TextContent.of("still thinking"))
_REQUEST = ModelToolRequest.of("call-1", tool="lookup", arguments={"value": "x"})
_TEXT_2 = TextContent.of("Waiting")
_FINAL_TEXT = TextContent.of("Final answer")

_FIRST_ROUND: Sequence[ModelOutputChunk] = (
    _REASONING_1,
    _TEXT_1,
    _REASONING_2,
    _REQUEST,
    _TEXT_2,
)
_SECOND_ROUND: Sequence[ModelOutputChunk] = (_FINAL_TEXT,)

_FIRST_OUTPUT = ModelOutput.of(
    ModelReasoning.of((_REASONING_1,)),
    MultimodalContent.of(_TEXT_1),
    ModelReasoning.of((_REASONING_2,)),
    _REQUEST,
    MultimodalContent.of(_TEXT_2),
)
_SECOND_OUTPUT = ModelOutput.of(MultimodalContent.of(_FINAL_TEXT))
_RESPONSE = ModelToolResponse.of("call-1", tool="lookup", content="TOOL:x")
_TOOL_META = Meta.of({"tool": "lookup", "request": "call-1"})
_TOOL_OUTPUT_PART = TextContent.of("OUT:x", meta=_TOOL_META)
_TOOL_OUTPUT_RESPONSE = ModelToolResponse.of("call-1", tool="lookup", content="OUT:x")
_TOOL_OUTPUT = ModelOutput.of(MultimodalContent.of(_TOOL_OUTPUT_PART))
_TOOL_EVENT = ProcessingEvent(
    event="progress",
    created=_EPOCH,
    content=MultimodalContent.of("half"),
    meta=_TOOL_META,
)

_INPUT = ModelInput.of(MultimodalContent.of("Hi"))


@tool(name="lookup")
async def _response_tool(value: str) -> str:
    return f"TOOL:{value}"


@tool(name="lookup", handling="output")
async def _output_tool(value: str) -> str:
    return f"OUT:{value}"


@tool(name="lookup")
async def _event_tool(value: str) -> AsyncGenerator[ToolOutputChunk]:
    yield ProcessingEvent.of("progress", "half")
    yield f"TOOL:{value}"


def _scripted_model(
    *rounds: Sequence[ModelOutputChunk],
) -> tuple[GenerativeModel, list[ModelContext]]:
    contexts: list[ModelContext] = []
    remaining: list[Sequence[ModelOutputChunk]] = list(rounds)

    async def generating(
        *,
        instructions: ModelInstructions,
        tools: ModelTools,
        context: Sequence[ModelContextElement],
        output: Any,
        **extra: Any,
    ) -> AsyncIterator[ModelOutputChunk]:
        contexts.append(tuple(context))
        for chunk in remaining.pop(0):
            yield chunk

    return GenerativeModel(generating=generating), contexts


def _normalized(item: object) -> object:
    # events carry their creation time, everything else is compared as it is
    match item:
        case StepState():
            return ("state", item.context)

        case ProcessingEvent():
            return item.updating(created=_EPOCH)

        case ConversationEvent(event="tool_request", content=content) if content is not None:
            return ("conversation", "tool_request", content.to_state(ModelToolRequest))

        case ConversationEvent(event="tool_response", content=content) if content is not None:
            return ("conversation", "tool_response", content.to_state(ModelToolResponse))

        case ConversationEvent(event="tool_event", content=content) if content is not None:
            return (
                "conversation",
                "tool_event",
                content.to_state(ProcessingEvent).updating(created=_EPOCH),
            )

        case _:
            return item


_SCENARIOS: dict[str, tuple[Tool, Sequence[Sequence[ModelOutputChunk]]]] = {
    "response": (_response_tool, (_FIRST_ROUND, _SECOND_ROUND)),
    "output": (_output_tool, (_FIRST_ROUND,)),
    "event": (_event_tool, (_FIRST_ROUND, _SECOND_ROUND)),
}


def _expected_step_stream(scenario: str) -> list[object]:
    first: ModelContext = (_INPUT, _FIRST_OUTPUT)
    match scenario:
        case "response":
            return [
                *_FIRST_ROUND,
                ("state", first),
                _RESPONSE,
                ("state", (*first, ModelInput.of(_RESPONSE))),
                *_SECOND_ROUND,
                ("state", (*first, ModelInput.of(_RESPONSE), _SECOND_OUTPUT)),
            ]

        case "output":
            return [
                *_FIRST_ROUND,
                ("state", first),
                _TOOL_OUTPUT_PART,
                _TOOL_OUTPUT_RESPONSE,
                ("state", (*first, ModelInput.of(_TOOL_OUTPUT_RESPONSE), _TOOL_OUTPUT)),
            ]

        case _:
            return [
                *_FIRST_ROUND,
                ("state", first),
                _TOOL_EVENT,
                _RESPONSE,
                ("state", (*first, ModelInput.of(_RESPONSE))),
                *_SECOND_ROUND,
                ("state", (*first, ModelInput.of(_RESPONSE), _SECOND_OUTPUT)),
            ]


def _expected_model_contexts(scenario: str) -> list[ModelContext]:
    match scenario:
        case "output":
            return [(_INPUT,)]

        case _:
            return [(_INPUT,), (_INPUT, _FIRST_OUTPUT, ModelInput.of(_RESPONSE))]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", tuple(_SCENARIOS))
async def test_looping_completion_stream_order(scenario: str) -> None:
    lookup, rounds = _SCENARIOS[scenario]
    model, contexts = _scripted_model(*rounds)

    async with ctx.scope("test", model):
        stream = Step.looping_completion(tools=(lookup,))._executing(  # pyright: ignore[reportPrivateUsage]
            state=StepState.of((_INPUT,))
        )
        items = [_normalized(item) async for item in stream]

    assert items == _expected_step_stream(scenario)
    assert contexts == _expected_model_contexts(scenario)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", tuple(_SCENARIOS))
async def test_generative_agent_step_stream_order(scenario: str) -> None:
    lookup, rounds = _SCENARIOS[scenario]
    model, contexts = _scripted_model(*rounds)
    memory = AgentMemory.volatile()
    thread = AgentThread.of(uuid4(), agent_uri="agent://helper")

    async def instructions() -> ModelInstructions:
        return "Use tools"

    async with ctx.scope("test", model, thread):
        stream = _generative_step(
            identity=AgentIdentity.of(name="helper"),
            instructions=instructions,
            toolbox=Toolbox.of(lookup),
            memory=memory,
            output="auto",
            max_iterations=None,
            guardrails=AgentGuardrails(),
        )._executing(  # pyright: ignore[reportPrivateUsage]
            state=StepState.of((_INPUT,))
        )
        items = [_normalized(item) async for item in stream]
        remembered = await memory.recall(thread=thread, context=())

    expected = _expected_step_stream(scenario)
    assert items == expected
    assert contexts == _expected_model_contexts(scenario)
    final_state = expected[-1]
    assert isinstance(final_state, tuple)
    assert ("state", tuple(remembered)) == final_state


def _expected_conversation_stream(scenario: str) -> list[object]:
    request_event = ("conversation", "tool_request", _REQUEST)
    match scenario:
        case "response":
            return [
                _REASONING_1,
                _TEXT_1,
                _REASONING_2,
                request_event,
                _TEXT_2,
                ("conversation", "tool_response", _RESPONSE),
                _FINAL_TEXT,
            ]

        case "output":
            return [
                _REASONING_1,
                _TEXT_1,
                _REASONING_2,
                request_event,
                _TEXT_2,
                _TOOL_OUTPUT_PART,
                ("conversation", "tool_response", _TOOL_OUTPUT_RESPONSE),
            ]

        case _:
            return [
                _REASONING_1,
                _TEXT_1,
                _REASONING_2,
                request_event,
                _TEXT_2,
                ("conversation", "tool_event", _TOOL_EVENT),
                ("conversation", "tool_response", _RESPONSE),
                _FINAL_TEXT,
            ]


def _expected_assistant_turn(scenario: str) -> list[object]:
    first: list[object] = [
        ModelReasoning.of((_REASONING_1,)),
        MultimodalContent.of(_TEXT_1),
        ModelReasoning.of((_REASONING_2,)),
        ("conversation", "tool_request", _REQUEST),
        MultimodalContent.of(_TEXT_2),
    ]
    match scenario:
        case "response":
            return [
                *first,
                ("conversation", "tool_response", _RESPONSE),
                MultimodalContent.of(_FINAL_TEXT),
            ]

        case "output":
            return [
                *first,
                ("conversation", "tool_response", _TOOL_OUTPUT_RESPONSE),
                MultimodalContent.of(_TOOL_OUTPUT_PART),
            ]

        case _:
            return [
                *first,
                ("conversation", "tool_event", _TOOL_EVENT),
                ("conversation", "tool_response", _RESPONSE),
                MultimodalContent.of(_FINAL_TEXT),
            ]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", tuple(_SCENARIOS))
async def test_conversation_completion_stream_order(scenario: str) -> None:
    lookup, rounds = _SCENARIOS[scenario]
    model, contexts = _scripted_model(*rounds)
    memory = ConversationMemory.volatile()

    async with ctx.scope("test", model, Conversation()):
        received = [
            chunk
            async for chunk in Conversation.completion(
                message="Hi",
                tools=(lookup,),
                memory=memory,
            )
        ]
        turns = (await memory.fetch()).items

    assert [_normalized(item) for item in received] == _expected_conversation_stream(scenario)
    assert contexts == _expected_model_contexts(scenario)

    assert len(turns) == 2
    user_turn, assistant_turn = turns
    assert isinstance(user_turn, ConversationUserTurn)
    assert user_turn.content == (MultimodalContent.of("Hi"),)
    assert isinstance(assistant_turn, ConversationAssistantTurn)
    assert [_normalized(element) for element in assistant_turn.content] == (
        _expected_assistant_turn(scenario)
    )
    # stored events are the very events the consumer received, not recreated copies
    stored_events = [
        element for element in assistant_turn.content if isinstance(element, ConversationEvent)
    ]
    received_events = [chunk for chunk in received if isinstance(chunk, ConversationEvent)]
    assert len(stored_events) == len(received_events)
    assert all(stored is sent for stored, sent in zip(stored_events, received_events, strict=True))


async def _endless_model(
    released: list[str],
) -> AsyncIterator[ModelOutputChunk]:
    try:
        index: int = 0
        while True:
            yield TextContent.of(f"chunk-{index}")
            index += 1
            await sleep(0)

    finally:
        released.append("model")


@pytest.mark.asyncio
async def test_conversation_completion_releases_model_stream_when_closed_early() -> None:
    released: list[str] = []

    def generating(**_: object) -> AsyncIterator[ModelOutputChunk]:
        return _endless_model(released)

    async with ctx.scope("test", GenerativeModel(generating=generating), Conversation()):
        async with ctx.closing(
            Conversation.completion(message="Hi", memory=ConversationMemory.disabled)
        ) as stream:
            received: int = 0
            async for _ in stream:
                received += 1
                if received > 2:
                    break  # stop while the model still streams

            assert released == []

    assert released == ["model"]


@pytest.mark.asyncio
async def test_conversation_completion_releases_tools_stream_when_closed_early() -> None:
    released: list[str] = []

    @tool(name="endless", handling="output")
    async def endless() -> AsyncGenerator[ToolOutputChunk]:
        try:
            index: int = 0
            while True:
                yield TextContent.of(f"tool-{index}")
                index += 1
                await sleep(0)

        finally:
            released.append("tool")

    async def generating(**_: object) -> AsyncIterator[ModelOutputChunk]:
        try:
            yield ModelToolRequest.of("call-1", tool="endless", arguments={})

        finally:
            released.append("model")

    async with ctx.scope("test", GenerativeModel(generating=generating), Conversation()):
        stream = Conversation.completion(
            message="Hi",
            tools=(endless,),
            memory=ConversationMemory.disabled,
        )
        tool_chunks: int = 0
        async for chunk in stream:
            if isinstance(chunk, TextContent):
                tool_chunks += 1
                if tool_chunks > 2:
                    break  # stop while the tool still streams

        assert released == ["model"]
        await stream.aclose()

    assert released == ["model", "tool"]


def _extras_capturing_model(extras: list[dict[str, Any]]) -> GenerativeModel:
    async def generating(
        *,
        instructions: ModelInstructions,
        tools: ModelTools,
        context: Sequence[ModelContextElement],
        output: Any,
        **extra: Any,
    ) -> AsyncIterator[ModelOutputChunk]:
        extras.append(extra)
        yield _FINAL_TEXT

    return GenerativeModel(generating=generating)


@pytest.mark.asyncio
async def test_looping_completion_forwards_extras_named_like_round_parameters() -> None:
    extras: list[dict[str, Any]] = []

    async with ctx.scope("test", _extras_capturing_model(extras)):
        stream = Step.looping_completion(
            tools=(),
            toolbox="user toolbox",
            iteration="user iteration",
        )._executing(  # pyright: ignore[reportPrivateUsage]
            state=StepState.of((_INPUT,))
        )
        _ = [item async for item in stream]

    assert extras == [{"toolbox": "user toolbox", "iteration": "user iteration"}]


@pytest.mark.asyncio
async def test_conversation_completion_forwards_extras_named_like_round_parameters() -> None:
    extras: list[dict[str, Any]] = []

    async with ctx.scope("test", _extras_capturing_model(extras), Conversation()):
        _ = [
            chunk
            async for chunk in Conversation.completion(
                message="Hi",
                iteration="user iteration",
            )
        ]

    assert extras == [{"iteration": "user iteration"}]
