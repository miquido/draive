from collections import deque
from collections.abc import Iterable, Iterator, MutableMapping, MutableSequence, Sequence
from typing import Final, NamedTuple, final

from haiway import State

from draive.models.types import (
    ModelContext,
    ModelContextElement,
    ModelInput,
    ModelOutput,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.multimodal import MultimodalContent, MultimodalContentPart

__all__ = (
    "ContextAwaitingModel",
    "ContextAwaitingTools",
    "ContextComplete",
    "ContextContinuation",
    "ContextItem",
    "ContextPairing",
    "answered_requests",
    "context_continuation",
    "context_merged",
    "context_pairing",
    "interruption_response",
    "is_interruption",
    "only_content_parts",
)

type ContextItem = ModelInput | ModelOutput | ModelToolResponse


@final
class ContextComplete(State):
    pass


@final
class ContextAwaitingModel(State):
    pass


@final
class ContextAwaitingTools(State):
    requests: Sequence[ModelToolRequest]  # never empty, in request order


type ContextContinuation = ContextComplete | ContextAwaitingModel | ContextAwaitingTools


class ContextPairing(NamedTuple):
    context: ModelContext  # the given one itself when nothing had to change
    added: int  # responses generated for requests without one
    dropped: int  # responses answering no request of their round
    moved: int  # kept responses not already at their place directly after the output


_INTERRUPTION_CONTENT: Final[MultimodalContent] = MultimodalContent.of(
    "<error>Tool execution was interrupted. It may have partially run and its effects are"
    " unknown. Check what it changed before repeating it.</error>"
)


def interruption_response(request: ModelToolRequest, /) -> ModelToolResponse:
    # depends on the request only - repeated completions keep an equal prefix, which
    # provider prompt caching needs
    return ModelToolResponse(
        identifier=request.identifier,
        tool=request.tool,
        status="error",
        content=_INTERRUPTION_CONTENT,
    )


def is_interruption(response: ModelToolResponse, /) -> bool:
    return response == interruption_response(
        ModelToolRequest.of(response.identifier, tool=response.tool)
    )


def only_content_parts(output: ModelOutput, /) -> Sequence[MultimodalContentPart]:
    # empty also when the output has any block other than content
    parts: MutableSequence[MultimodalContentPart] = []
    for block in output.output:
        if not isinstance(block, MultimodalContent):
            return ()

        parts.extend(block.parts)

    return parts


def context_merged(
    context: ModelContext,
    items: Iterable[ContextItem],
    /,
) -> ModelContext:
    requests, inputs = _open_round(context)
    merged: MutableSequence[ModelContextElement] = [*context[: len(context) - len(inputs)]]
    # collected to rebuild the response input once, not for each of the responses
    responses: MutableSequence[ModelToolResponse] = []
    for item in items:
        match item:
            case ModelToolResponse():
                responses.append(item)

            case ModelInput():
                if item.contains_tools:  # its responses must not precede the collected ones
                    inputs = _with_responses(requests, inputs, responses)
                    responses = []

                inputs.append(item)

            case ModelOutput():
                inputs = _with_responses(requests, inputs, responses)
                responses = []
                if _is_direct_output(item, requests):
                    response_input, unanswered = _split_response_input(inputs)
                    if response_input is not None:
                        merged.append(response_input)

                    merged.append(item)
                    inputs = [*unanswered]  # messages the output does not answer

                else:
                    merged.extend(inputs)
                    merged.append(item)
                    inputs = []

                requests = item.tool_requests

    merged.extend(_with_responses(requests, inputs, responses))
    return tuple(merged)


def context_continuation(
    context: ModelContext,
    /,
) -> ContextContinuation:
    requests, inputs = _open_round(context)
    unanswered: Sequence[ModelToolRequest] = _unanswered(requests, inputs)
    if unanswered:
        return ContextAwaitingTools(requests=unanswered)

    if inputs:
        return ContextAwaitingModel()

    return ContextComplete()


def answered_requests(
    context: ModelContext,
    /,
) -> Sequence[tuple[ModelToolRequest, ModelToolResponse]]:
    # requests of the last output which have a response, in request order
    requests, inputs = _open_round(context)
    return tuple(
        (request, response)
        for request, response in zip(requests, _matched(requests, _responses(inputs)), strict=True)
        if response is not None
    )


def context_pairing(
    context: ModelContext,
    /,
) -> ContextPairing:
    paired: MutableSequence[ModelContextElement] = []
    added: int = 0
    dropped: int = 0
    moved: int = 0
    for output, inputs in _rounds(context):
        if output is not None:
            paired.append(output)

        pairing: ContextPairing = _round_pairing(
            output.tool_requests if output is not None else (),
            inputs,
        )
        paired.extend(pairing.context)
        added += pairing.added
        dropped += pairing.dropped
        moved += pairing.moved

    return ContextPairing(
        context=tuple(paired) if added or dropped or moved else context,
        added=added,
        dropped=dropped,
        moved=moved,
    )


def _rounds(
    context: ModelContext,
    /,
) -> Iterator[tuple[ModelOutput | None, Sequence[ModelInput]]]:
    # each output with the inputs after it, inputs ahead of the first output have none
    output: ModelOutput | None = None
    inputs: MutableSequence[ModelInput] = []
    for element in context:
        if isinstance(element, ModelInput):
            inputs.append(element)

        else:
            yield (output, inputs)
            output = element
            inputs = []

    yield (output, inputs)


def _round_pairing(
    requests: Sequence[ModelToolRequest],
    inputs: Sequence[ModelInput],
    /,
) -> ContextPairing:
    responses: Sequence[ModelToolResponse] = _responses(inputs)
    # responses ahead of any content directly after the output, the first ones of all responses
    leading: MutableSequence[ModelToolResponse] = []
    for block in inputs[0].input if inputs else ():
        if not isinstance(block, ModelToolResponse):
            break

        leading.append(block)

    matched: Sequence[ModelToolResponse | None] = _matched(requests, responses)
    kept: Sequence[ModelToolResponse] = tuple(
        response for response in matched if response is not None
    )
    in_place: int = sum(
        response is current for response, current in zip(kept, leading, strict=False)
    )
    if in_place == len(requests) == len(responses):
        return ContextPairing(context=inputs, added=0, dropped=0, moved=0)

    paired: MutableSequence[ModelContextElement] = []
    remaining: Sequence[ModelInput] = inputs
    if requests:
        response_input, remaining = _split_response_input(inputs)
        paired.append(
            _response_input(
                (
                    response if response is not None else interruption_response(request)
                    for request, response in zip(requests, matched, strict=True)
                ),
                response_input,
            )
        )

    for element in remaining:
        content: ModelInput = element.without_tools() if element.contains_tools else element
        # an input is removed only when it held nothing but responses
        if content.input or not element.input:
            paired.append(content)

    return ContextPairing(
        context=paired,
        added=len(requests) - len(kept),
        dropped=len(responses) - len(kept),
        moved=len(kept) - in_place,
    )


def _open_round(
    context: ModelContext,
    /,
) -> tuple[Sequence[ModelToolRequest], MutableSequence[ModelInput]]:
    # requests of the last output and the inputs after it
    inputs: MutableSequence[ModelInput] = []
    for element in reversed(context):
        if isinstance(element, ModelOutput):
            inputs.reverse()
            return (element.tool_requests, inputs)

        inputs.append(element)

    inputs.reverse()
    return ((), inputs)


def _matched(
    requests: Sequence[ModelToolRequest],
    responses: Iterable[ModelToolResponse],
    /,
) -> Sequence[ModelToolResponse | None]:
    # The one rule pairing requests with responses: the response of each request, in request
    # order. Requests sharing an identifier take one response each, in order.
    available: MutableMapping[str, deque[ModelToolResponse]] = {}
    for response in responses:
        available.setdefault(response.identifier, deque()).append(response)

    return tuple(
        matching.popleft() if (matching := available.get(request.identifier)) else None
        for request in requests
    )


def _responses(
    inputs: Sequence[ModelInput],
    /,
) -> Sequence[ModelToolResponse]:
    return tuple(response for element in inputs for response in element.tool_responses)


def _unanswered(
    requests: Sequence[ModelToolRequest],
    inputs: Sequence[ModelInput],
    /,
) -> Sequence[ModelToolRequest]:
    return tuple(
        request
        for request, response in zip(requests, _matched(requests, _responses(inputs)), strict=True)
        if response is None
    )


def _split_response_input(
    inputs: Sequence[ModelInput],
    /,
) -> tuple[ModelInput | None, Sequence[ModelInput]]:
    if inputs and inputs[0].contains_tools:
        return (inputs[0], inputs[1:])

    return (None, inputs)


def _response_input(
    responses: Iterable[ModelToolResponse],
    current: ModelInput | None,
    /,
) -> ModelInput:
    if current is None:
        return ModelInput.of(*responses)

    return ModelInput.of(
        *responses,
        *current.without_tools().input,
        meta=current.meta,
    )


def _with_responses(
    requests: Sequence[ModelToolRequest],
    inputs: MutableSequence[ModelInput],
    responses: Sequence[ModelToolResponse],
    /,
) -> MutableSequence[ModelInput]:
    if not responses:
        return inputs

    accepted: Sequence[ModelToolResponse] = tuple(
        response
        for response in _matched(_unanswered(requests, inputs), responses)
        if response is not None
    )
    if not accepted:
        return inputs

    response_input, remaining = _split_response_input(inputs)
    current: Sequence[ModelToolResponse] = (
        response_input.tool_responses if response_input is not None else ()
    )
    return [
        _response_input(
            (
                response
                for response in _matched(requests, (*current, *accepted))
                if response is not None
            ),
            response_input,
        ),
        *remaining,
    ]


def _is_direct_output(
    output: ModelOutput,
    requests: Sequence[ModelToolRequest],
    /,
) -> bool:
    # built by the tools round from the content of tools, stamped with their request
    identifiers: Sequence[str] = tuple(request.identifier for request in requests)
    parts: Sequence[MultimodalContentPart] = only_content_parts(output)
    return bool(parts) and all(part.meta.get("request") in identifiers for part in parts)
