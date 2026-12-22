import logging
from collections.abc import AsyncGenerator, Sequence
from typing import Any
from uuid import uuid4

import pytest
from haiway import Pagination, ctx

from draive.agents import AgentMemory, AgentThread
from draive.conversation import Conversation
from draive.conversation.state import ConversationMemory
from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelOutputChunk,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
)
from draive.models._context import interruption_response
from draive.multimodal import MultimodalContent, TextContent
from draive.steps import Step, StepState

_REQUEST_A = ModelToolRequest.of("a", tool="lookup", arguments={"value": "secret-value"})
_REQUEST_B = ModelToolRequest.of("b", tool="lookup")
_RESPONSE_A = ModelToolResponse.of("a", tool="lookup", content="secret-value")
_RESPONSE_X = ModelToolResponse.of("x", tool="lookup", content="secret-value")
_REQUESTING = ModelOutput.of(_REQUEST_A, _REQUEST_B)
_EARLIER_ANSWER = ModelOutput.of(MultimodalContent.of("earlier"))
_ANSWER = ModelOutput.of(MultimodalContent.of("answer"))
_MESSAGE = ModelInput.of(MultimodalContent.of("Hi"))

# the response of b is missing, that of x answers no request and that of a is behind content
_UNPAIRED: ModelContext = (
    _REQUESTING,
    ModelInput.of(MultimodalContent.of("note"), _RESPONSE_A, _RESPONSE_X),
    _EARLIER_ANSWER,
)
_CORRECTED: ModelContext = (
    _REQUESTING,
    ModelInput.of(_RESPONSE_A, interruption_response(_REQUEST_B), MultimodalContent.of("note")),
    _EARLIER_ANSWER,
)
_PAIRED: ModelContext = (
    ModelOutput.of(_REQUEST_A),
    ModelInput.of(_RESPONSE_A),
    _EARLIER_ANSWER,
)


def _answering_model() -> tuple[GenerativeModel, list[ModelContext]]:
    contexts: list[ModelContext] = []

    async def generating(
        *,
        instructions: ModelInstructions,
        tools: ModelTools,
        context: ModelContext,
        output: Any,
        **extra: Any,
    ) -> AsyncGenerator[ModelOutputChunk]:
        contexts.append(tuple(context))
        yield TextContent.of("answer")

    return GenerativeModel(generating=generating), contexts


def _warnings(caplog: pytest.LogCaptureFixture) -> Sequence[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "unpaired" in record.getMessage()
    ]


def _assert_one_correction_logged(caplog: pytest.LogCaptureFixture) -> None:
    (warning,) = _warnings(caplog)
    assert "added: 1, dropped: 1, moved: 1" in warning
    assert "secret-value" not in warning


# FR-47 acceptance 6, and that the correction is never part of the state of the steps
@pytest.mark.asyncio
async def test_looping_completion_passes_paired_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    model, contexts = _answering_model()

    async with ctx.scope("test", model):
        state = await Step.looping_completion().process(StepState.of((*_UNPAIRED, _MESSAGE)))

    assert contexts == [(*_CORRECTED, _MESSAGE)]
    assert state.context == (*_UNPAIRED, _MESSAGE, _ANSWER)
    _assert_one_correction_logged(caplog)


# FR-47 acceptance 6
@pytest.mark.asyncio
async def test_conversation_completion_passes_paired_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    model, contexts = _answering_model()

    async def unused(*args: Any, **extra: Any) -> Any:
        return None

    async def recalling(pagination: Pagination | None = None, **extra: Any) -> ModelContext:
        return _UNPAIRED

    async with ctx.scope("test", model, Conversation()):
        async for _ in Conversation.completion(
            message="Hi",
            memory=ConversationMemory(fetching=unused, recalling=recalling, remembering=unused),
        ):
            pass

    assert contexts == [(*_CORRECTED, _MESSAGE)]
    _assert_one_correction_logged(caplog)


# FR-47 acceptance 2
@pytest.mark.asyncio
async def test_memory_keeps_the_context_without_the_correction() -> None:
    model, contexts = _answering_model()
    memory = AgentMemory.volatile()
    thread = AgentThread.of(uuid4(), agent_uri="agent://helper")

    async with ctx.scope("test", model, thread):
        await memory.remember(thread=thread, context=_UNPAIRED)
        await Step.sequence(
            memory.recall_step(),
            Step.looping_completion(),
            memory.remember_step(),
        ).process(StepState.of((_MESSAGE,)))
        recalled = await memory.recall(thread=thread, context=())

    assert contexts == [(*_CORRECTED, _MESSAGE)]
    assert tuple(recalled) == (*_UNPAIRED, _MESSAGE, _ANSWER)


# FR-47 acceptance 1
@pytest.mark.asyncio
async def test_paired_context_is_passed_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    model, contexts = _answering_model()

    async with ctx.scope("test", model):
        await Step.looping_completion().process(StepState.of((*_PAIRED, _MESSAGE)))

    assert contexts == [(*_PAIRED, _MESSAGE)]
    assert not _warnings(caplog)


# FR-47 acceptance 7
@pytest.mark.asyncio
async def test_responses_are_passed_in_request_order(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    model, contexts = _answering_model()
    response_b = ModelToolResponse.of("b", tool="lookup", content="other")
    context: ModelContext = (_REQUESTING, ModelInput.of(response_b, _RESPONSE_A))
    memory = AgentMemory.volatile()
    thread = AgentThread.of(uuid4(), agent_uri="agent://helper")

    async with ctx.scope("test", model, thread):
        await memory.remember(thread=thread, context=context)
        await Step.sequence(
            memory.recall_step(),
            Step.looping_completion(),
            memory.remember_step(),
        ).process()
        recalled = await memory.recall(thread=thread, context=())

    assert contexts == [(_REQUESTING, ModelInput.of(_RESPONSE_A, response_b))]
    assert tuple(recalled) == (*context, _ANSWER)
    (warning,) = _warnings(caplog)
    assert "added: 0, dropped: 0, moved: 2" in warning
