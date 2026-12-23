from collections.abc import (
    AsyncGenerator,
    Collection,
    Mapping,
    MutableMapping,
    MutableSequence,
    Sequence,
)
from typing import Any

from haiway import ctx

from draive.models import (
    GenerativeModel,
    ModelContext,
    ModelInput,
    ModelInstructions,
    ModelOutput,
    ModelOutputChunk,
    ModelOutputSelection,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
    model_output_blocks,
)
from draive.models._context import (
    ContextAwaitingModel,
    ContextAwaitingTools,
    ContextComplete,
    ContextPairing,
    context_continuation,
    context_paired,
    context_pairing,
)
from draive.models.types import ModelOutputStream
from draive.multimodal import MultimodalContent, MultimodalContentPart
from draive.tools.toolbox import (
    Toolbox,
    ToolResponseRecording,
    handled_requests,
    recorded_output,
    resumed_requests,
)
from draive.utils import ProcessingEvent

__all__ = (
    "RoundItem",
    "ToolsRoundItem",
    "completion_round",
    "model_round",
    "recorded_direct_output",
    "resumed_round",
    "tools_round",
)

type ToolsRoundItem = (
    ModelToolResponse | ProcessingEvent | MultimodalContentPart | ModelInput | ModelOutput
)
type RoundItem = ModelOutputChunk | ToolsRoundItem


async def completion_round(
    *,
    instructions: ModelInstructions,
    toolbox: Toolbox,
    context: ModelContext,
    output: ModelOutputSelection,
    iteration: int,
    extra: Mapping[str, Any],
    recording: ToolResponseRecording | None = None,
) -> AsyncGenerator[RoundItem]:
    # Streams the model chunks and yields the assembled ModelOutput, then the items
    # of tools_round when the output requests tools. The round ends with a ModelOutput
    # when the loop is finished and with a ModelInput when another round is needed.
    ctx.log_debug("Generating completion...")
    model_output: ModelOutput | None = None
    model_stream: AsyncGenerator[ModelOutputChunk | ModelOutput] = model_round(
        instructions=instructions,
        tools=toolbox.model_tools(iteration=iteration),
        context=context,
        output=output,
        extra=extra,
    )
    try:
        async for item in model_stream:
            if isinstance(item, ModelOutput):
                model_output = item

            yield item

    finally:
        await model_stream.aclose()

    if model_output is None or not model_output.tool_requests:
        return  # no tools requested, the round ends with the model output

    ctx.log_debug("...handling tool requests...")
    tools_stream: AsyncGenerator[ToolsRoundItem] = tools_round(
        toolbox,
        model_output.tool_requests,
        recording=recording,
    )
    try:
        async for item in tools_stream:
            yield item

    finally:
        await tools_stream.aclose()


async def model_round(
    *,
    instructions: ModelInstructions,
    tools: ModelTools,
    context: ModelContext,
    output: ModelOutputSelection,
    extra: Mapping[str, Any],
) -> AsyncGenerator[ModelOutputChunk | ModelOutput]:
    # Streams the model chunks, then yields the ModelOutput assembled from them.
    # Providers reject tool requests separated from their responses, so the completion gets
    # the paired context. It is used for this request only, never stored.
    pairing: ContextPairing = context_pairing(context)
    if pairing.context is not context:
        ctx.log_warning(
            "Model context had unpaired tool requests or responses,"
            f" corrected for the completion - added: {pairing.added},"
            f" dropped: {pairing.dropped}, moved: {pairing.moved}"
        )

    chunks: MutableSequence[ModelOutputChunk] = []
    completion_stream: ModelOutputStream = GenerativeModel.completion(
        instructions=instructions,
        tools=tools,
        context=pairing.context,
        output=output,
        **extra,
    )
    try:
        async for chunk in completion_stream:
            yield chunk
            # TODO: start handling tool requests immediately
            chunks.append(chunk)

    finally:
        await completion_stream.aclose()

    yield ModelOutput.of(*model_output_blocks(chunks))


def tools_round(
    toolbox: Toolbox,
    requests: Collection[ModelToolRequest],
    /,
    *,
    recording: ToolResponseRecording | None = None,
) -> AsyncGenerator[ToolsRoundItem]:
    # Streams the tool responses, events and direct output parts, then yields
    # ModelInput with the responses followed by ModelOutput with the direct output
    # when any tool produced it - tools output ends the loop.
    return _tools_round(
        handled_requests(toolbox, requests, recording=recording),
        recorded_parts=(),
    )


def resumed_round(
    toolbox: Toolbox,
    context: ModelContext,
    /,
    *,
    recording: ToolResponseRecording,
) -> AsyncGenerator[ToolsRoundItem]:
    # Completes the last round of the context as tools_round does. Only the requests without
    # a response are resumed, the output of the others is not streamed again, but it is a part
    # of the direct output.
    unanswered: Sequence[ModelToolRequest] = ()
    match context_continuation(context):
        case ContextAwaitingTools() as awaiting:
            unanswered = awaiting.requests

        case ContextAwaitingModel() | ContextComplete():
            pass  # nothing to resume, but the direct output can be missing

    return _tools_round(
        resumed_requests(toolbox, unanswered, recording=recording),
        recorded_parts=recorded_direct_output(toolbox, context),
    )


def recorded_direct_output(
    toolbox: Toolbox,
    context: ModelContext,
    /,
) -> Sequence[MultimodalContentPart]:
    # Parts of the direct output of the last round, rebuilt from its recorded responses.
    requests: Sequence[ModelToolRequest] = ()
    responses: Sequence[ModelToolResponse] = ()
    # paired - each request has its response, the ones not finished that of an interrupted call
    for element in context_paired(context):
        match element:
            case ModelOutput():
                requests = element.tool_requests
                responses = ()

            case ModelInput():
                responses = (*responses, *element.tool_responses)

    return tuple(
        part
        for request, response in zip(requests, responses, strict=True)
        for part in recorded_output(toolbox, request, response)
    )


async def _tools_round(
    tools_stream: AsyncGenerator[ModelToolResponse | ProcessingEvent | MultimodalContentPart],
    /,
    *,
    recorded_parts: Sequence[MultimodalContentPart],
) -> AsyncGenerator[ToolsRoundItem]:
    responses: MutableSequence[ModelToolResponse] = []
    tools_output: MutableMapping[str, MutableSequence[MultimodalContentPart]] = {}
    try:
        async for chunk in tools_stream:
            if isinstance(chunk, ModelToolResponse):
                responses.append(chunk)

            elif not isinstance(chunk, ProcessingEvent):
                tools_output.setdefault(chunk.meta.get_str("request", default=""), []).append(chunk)

            yield chunk

    finally:
        await tools_stream.aclose()

    ctx.log_debug("...received tool responses...")
    yield ModelInput.of(*responses)

    if recorded_parts or tools_output:
        ctx.log_debug("...tools generated output...")
        yield ModelOutput.of(
            MultimodalContent.of(
                *recorded_parts,
                *(part for parts in tools_output.values() for part in parts),
            )
        )
