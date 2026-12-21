from collections.abc import AsyncGenerator, Iterator, MutableMapping, MutableSequence, Sequence
from typing import Any

from haiway import as_list, ctx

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
    GenerativeModel,
    ModelContextElement,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelOutputChunk,
    ModelReasoning,
    ModelToolRequest,
    ModelToolResponse,
    model_output_blocks,
)
from draive.models.types import ModelOutputStream
from draive.multimodal import Multimodal, MultimodalContent, MultimodalContentPart
from draive.tools import Toolbox
from draive.utils import ProcessingEvent

__all__ = ("conversation_completion",)

_MAX_ITERATIONS: int = 32


async def conversation_completion(  # noqa: C901, PLR0912, PLR0915
    *,
    instructions: ModelInstructions,
    toolbox: Toolbox,
    memory: ConversationMemory,
    message: Multimodal,
    **extra: Any,
) -> ConversationOutputStream:
    message = MultimodalContent.of(message)
    model_context: MutableSequence[ModelContextElement] = as_list(
        merged_model_context((*await memory.recall(), ModelInput.of(message)))
    )
    assistant_turn_accumulator: MutableSequence[
        MultimodalContent | ModelReasoning | ConversationEvent
    ] = []

    iteration: int = 0
    while True:  # loop until we get ModelOutput without tools
        if iteration >= _MAX_ITERATIONS:
            raise ConversationException(
                f"Conversation completion exceeded the limit of {_MAX_ITERATIONS} iterations"
            )

        async with ctx.scope(f"conversation.loop_{iteration}"):
            chunks_accumulator: MutableSequence[ModelOutputChunk] = []
            request_events: MutableSequence[ConversationEvent] = []

            completion_stream: ModelOutputStream = GenerativeModel.completion(
                instructions=instructions,
                tools=toolbox.model_tools(iteration=iteration),
                context=model_context,
                output="auto",
                **extra,
            )
            try:
                async for chunk in completion_stream:
                    chunks_accumulator.append(chunk)
                    if isinstance(chunk, ModelToolRequest):  # TODO: start handling immediately
                        event: ConversationEvent = ConversationEvent.tool_request(chunk)
                        request_events.append(event)
                        yield event

                    else:
                        yield chunk

            finally:
                await completion_stream.aclose()

            model_output: ModelOutput = ModelOutput.of(*model_output_blocks(chunks_accumulator))
            model_context.append(model_output)
            # blocks keep the stream order of requests, the turn holds the events sent for them
            events: Iterator[ConversationEvent] = iter(request_events)
            for block in model_output.output:
                if isinstance(block, ModelToolRequest):
                    assistant_turn_accumulator.append(next(events))

                else:
                    assistant_turn_accumulator.append(block)

            tool_requests: Sequence[ModelToolRequest] = model_output.tool_requests
            if not tool_requests:
                break  # end of loop

            responses: MutableSequence[ModelToolResponse] = []
            tools_output_accumulator: MutableMapping[
                str, MutableSequence[MultimodalContentPart]
            ] = {}
            tools_stream: AsyncGenerator[
                ModelToolResponse | ProcessingEvent | MultimodalContentPart
            ] = toolbox.handle(tool_requests)
            try:
                async for chunk in tools_stream:
                    if isinstance(chunk, ModelToolResponse):
                        responses.append(chunk)
                        event: ConversationEvent = ConversationEvent.tool_response(chunk)
                        assistant_turn_accumulator.append(event)
                        yield event

                    elif isinstance(chunk, ProcessingEvent):
                        event: ConversationEvent = ConversationEvent.tool_event(chunk)
                        assistant_turn_accumulator.append(event)
                        yield event

                    else:
                        tools_output_accumulator.setdefault(
                            chunk.meta.get_str("request", default=""), []
                        ).append(chunk)
                        yield chunk

            finally:
                await tools_stream.aclose()

            ctx.log_debug("...received tool responses...")

            if tools_output_accumulator:  # tools direct result
                ctx.log_debug("...tools generated output...")
                tools_output = MultimodalContent.of(
                    *(part for parts in tools_output_accumulator.values() for part in parts)
                )
                model_context.append(ModelInput.of(*responses))
                model_context.append(ModelOutput.of(tools_output))
                assistant_turn_accumulator.append(tools_output)
                break  # end of loop

            else:  # regular tools result
                model_context.append(ModelInput.of(*responses))
                iteration += 1  # continue next iteration

    await memory.remember(
        ConversationUserTurn.of(message),
        ConversationAssistantTurn.of(*assistant_turn_accumulator),
    )
