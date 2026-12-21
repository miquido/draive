from collections.abc import AsyncGenerator, Iterator, MutableSequence
from typing import Any

from haiway import ctx

from draive.conversation.state import ConversationMemory
from draive.conversation.types import (
    ConversationAssistantTurn,
    ConversationEvent,
    ConversationException,
    ConversationOutputStream,
    ConversationUserTurn,
    merged_model_context,
)
from draive.models import (
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelReasoning,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import Multimodal, MultimodalContent
from draive.tools import Toolbox
from draive.tools._round import RoundItem, completion_round
from draive.utils import ProcessingEvent
from draive.utils.limits import DEFAULT_MAX_ITERATIONS

__all__ = ("conversation_completion",)


async def conversation_completion(
    *,
    instructions: ModelInstructions,
    toolbox: Toolbox,
    memory: ConversationMemory,
    message: Multimodal,
    max_iterations: int | None = DEFAULT_MAX_ITERATIONS,
    **extra: Any,
) -> ConversationOutputStream:
    message = MultimodalContent.of(message)
    model_context: ModelContext = merged_model_context(
        (*await memory.recall(), ModelInput.of(message))
    )
    assistant_turn_accumulator: MutableSequence[
        MultimodalContent | ModelReasoning | ConversationEvent
    ] = []

    iteration: int = 0
    while True:  # loop until the context ends with ModelOutput
        if max_iterations is not None and iteration >= max_iterations:
            raise ConversationException(
                f"Conversation completion exceeded the limit of {max_iterations} iterations"
            )

        async with ctx.scope(f"conversation.loop_{iteration}"):
            request_events: MutableSequence[ConversationEvent] = []
            round_stream: AsyncGenerator[RoundItem] = completion_round(
                instructions=instructions,
                toolbox=toolbox,
                context=model_context,
                output="auto",
                iteration=iteration,
                **extra,
            )
            try:
                async for item in round_stream:
                    if isinstance(item, ModelToolRequest):  # TODO: start handling immediately
                        event: ConversationEvent = ConversationEvent.tool_request(item)
                        request_events.append(event)
                        yield event

                    elif isinstance(item, ModelToolResponse):
                        event: ConversationEvent = ConversationEvent.tool_response(item)
                        assistant_turn_accumulator.append(event)
                        yield event

                    elif isinstance(item, ProcessingEvent):
                        event: ConversationEvent = ConversationEvent.tool_event(item)
                        assistant_turn_accumulator.append(event)
                        yield event

                    elif isinstance(item, ModelInput):
                        model_context = (*model_context, item)

                    elif isinstance(item, ModelOutput):
                        model_context = (*model_context, item)
                        # blocks keep the stream order of requests,
                        # the turn holds the events sent for them
                        events: Iterator[ConversationEvent] = iter(request_events)
                        assistant_turn_accumulator.extend(
                            next(events) if isinstance(block, ModelToolRequest) else block
                            for block in item.output
                        )

                    else:
                        yield item

            finally:
                await round_stream.aclose()

            if isinstance(model_context[-1], ModelOutput):
                break  # model output without tools or tools output, end of loop

        iteration += 1

    await memory.remember(
        ConversationUserTurn.of(message),
        ConversationAssistantTurn.of(*assistant_turn_accumulator),
    )
