import sys
from asyncio import create_subprocess_exec
from asyncio.subprocess import PIPE
from collections.abc import Sequence
from random import Random

import pytest

from draive.models import (
    ModelContext,
    ModelInput,
    ModelOutput,
    ModelReasoning,
    ModelToolRequest,
    ModelToolResponse,
)
from draive.models._context import (
    ContextAwaitingModel,
    ContextAwaitingTools,
    ContextComplete,
    ContextContinuation,
    ContextItem,
    answered_requests,
    context_continuation,
    context_merged,
    context_pairing,
    interruption_response,
)
from draive.multimodal import MultimodalContent, TextContent


def _request(identifier: str, tool: str = "lookup") -> ModelToolRequest:
    return ModelToolRequest.of(identifier, tool=tool)


def _requesting(*identifiers: str) -> ModelOutput:
    return ModelOutput.of(*(_request(identifier) for identifier in identifiers))


def _response(identifier: str, content: str = "done") -> ModelToolResponse:
    return ModelToolResponse.of(identifier, tool="lookup", content=content)


def _interrupted(identifier: str) -> ModelToolResponse:
    return interruption_response(_request(identifier))


def _text(value: str) -> MultimodalContent:
    return MultimodalContent.of(value)


def _message(value: str) -> ModelInput:
    return ModelInput.of(_text(value), meta={"identifier": value})


def _direct(*requests: str) -> ModelOutput:
    return ModelOutput.of(
        MultimodalContent.of(
            *(
                TextContent.of(f"output {request}", meta={"request": request, "tool": "lookup"})
                for request in requests
            )
        )
    )


_A, _B = _response("a"), _response("b")
_M, _N = _message("m"), _message("n")
_FINAL = ModelOutput.of(_text("final"))
_REASONED_DIRECT = ModelOutput.of(ModelReasoning.of("thinking"), *_direct("a").output)
_PARTLY_STAMPED = ModelOutput.of(*_direct("a").output, _text("plain"))
_ODD_STAMP = ModelOutput.of(
    MultimodalContent.of(TextContent.of("odd", meta={"request": {"id": ["a"]}}))
)

_MERGES: dict[str, tuple[ModelContext, Sequence[ContextItem], ModelContext]] = {
    "unordered, repeated and unknown responses": (
        (),
        (_requesting("a", "b"), _B, _M, _A, _response("a", "again"), _response("x")),
        (_requesting("a", "b"), ModelInput.of(_A, _B), _M),
    ),
    "interruption response behind a message": (
        (),
        (_requesting("a"), _M, _interrupted("a")),
        (_requesting("a"), ModelInput.of(_interrupted("a")), _M),
    ),
    "direct output ahead of a message": (
        (),
        (_requesting("a"), _M, _A, _direct("a")),
        (_requesting("a"), ModelInput.of(_A), _direct("a"), _M),
    ),
    "nothing": ((), (), ()),
    "no items": ((_M, _FINAL), (), (_M, _FINAL)),
    "round opened by the context": (
        (_M, _requesting("a", "b"), ModelInput.of(_B)),
        (_N, _A),
        (_M, _requesting("a", "b"), ModelInput.of(_A, _B), _N),
    ),
    "content and meta of the response input stay": (
        (_requesting("a", "b"), ModelInput.of(_B, _text("note"), meta={"k": "v"})),
        (_A,),
        (_requesting("a", "b"), ModelInput.of(_A, _B, _text("note"), meta={"k": "v"})),
    ),
    "shared identifiers take one response each": (
        (),
        (
            _requesting("a", "b", "a"),
            _response("a", "1"),
            _response("a", "2"),
            _response("a", "3"),
            _B,
        ),
        (
            _requesting("a", "b", "a"),
            ModelInput.of(_response("a", "1"), _B, _response("a", "2")),
        ),
    ),
    "response recorded in a later input is not taken twice": (
        (_requesting("a", "b"), _M, ModelInput.of(_A)),
        (_response("a", "again"), _B),
        (_requesting("a", "b"), ModelInput.of(_B), _M, ModelInput.of(_A)),
    ),
    "input holding responses after collected ones": (
        (_requesting("a"),),
        (_A, ModelInput.of(_response("a", "input"))),
        (_requesting("a"), ModelInput.of(_A), ModelInput.of(_response("a", "input"))),
    ),
    "responses without a round": ((_M,), (_A, _N, _FINAL, _B), (_M, _N, _FINAL)),
    "response of a closed round": (
        (_requesting("a"), ModelInput.of(_A), _FINAL),
        (_response("a", "late"),),
        (_requesting("a"), ModelInput.of(_A), _FINAL),
    ),
    "empty elements": (
        (ModelOutput.of(), ModelInput.of()),
        (ModelInput.of(), ModelOutput.of(), _requesting("a"), ModelInput.of(), _A),
        (
            ModelOutput.of(),
            ModelInput.of(),
            ModelInput.of(),
            ModelOutput.of(),
            _requesting("a"),
            ModelInput.of(_A),
            ModelInput.of(),
        ),
    ),
    "direct output of several requests": (
        (),
        (_requesting("a", "b"), _M, _A, _B, _N, _direct("a", "b")),
        (_requesting("a", "b"), ModelInput.of(_A, _B), _direct("a", "b"), _M, _N),
    ),
    "direct output closes the round": (
        (_requesting("a"),),
        (_M, _A, _direct("a"), _response("a", "late"), _direct("a")),
        (_requesting("a"), ModelInput.of(_A), _direct("a"), _M, _direct("a")),
    ),
    "request metadata naming no request of the round": (
        (_requesting("a"),),
        (_A, _M, _direct("x")),
        (_requesting("a"), ModelInput.of(_A), _M, _direct("x")),
    ),
    "output naming one unknown request": (
        (_requesting("a"),),
        (_A, _M, _direct("a", "x")),
        (_requesting("a"), ModelInput.of(_A), _M, _direct("a", "x")),
    ),
    "output of a model with reasoning": (
        (_requesting("a"),),
        (_A, _M, _REASONED_DIRECT),
        (_requesting("a"), ModelInput.of(_A), _M, _REASONED_DIRECT),
    ),
    "output stamped in part": (
        (_requesting("a"),),
        (_A, _M, _PARTLY_STAMPED),
        (_requesting("a"), ModelInput.of(_A), _M, _PARTLY_STAMPED),
    ),
    "request metadata of another type": (
        (_requesting("a"),),
        (_A, _M, _ODD_STAMP),
        (_requesting("a"), ModelInput.of(_A), _M, _ODD_STAMP),
    ),
    "output without content parts": (
        (_requesting("a"),),
        (_A, _M, ModelOutput.of(MultimodalContent.empty), ModelOutput.of()),
        (
            _requesting("a"),
            ModelInput.of(_A),
            _M,
            ModelOutput.of(MultimodalContent.empty),
            ModelOutput.of(),
        ),
    ),
}


@pytest.mark.parametrize("name", _MERGES)
def test_context_merged_applies_items(name: str) -> None:
    context, items, expected = _MERGES[name]

    assert context_merged(context, items) == expected


@pytest.mark.parametrize("name", _MERGES)
def test_context_merged_one_by_one_equals_together(name: str) -> None:
    context, items, expected = _MERGES[name]
    for item in items:
        context = context_merged(context, (item,))

    assert context == expected


_CONTINUATIONS: dict[str, tuple[ModelContext, ContextContinuation]] = {
    "empty context": ((), ContextComplete()),
    "final output": ((_M, _FINAL), ContextComplete()),
    "one message": ((_M,), ContextAwaitingModel()),
    "one response missing": (
        (_requesting("a", "b"), ModelInput.of(_B), _M),
        ContextAwaitingTools(requests=(_request("a"),)),
    ),
    "output with requests as the last element": (
        (_M, _requesting("b", "a")),
        ContextAwaitingTools(requests=(_request("b"), _request("a"))),
    ),
    "all responses": ((_requesting("a"), ModelInput.of(_A)), ContextAwaitingModel()),
    "shared identifier answered once": (
        (_requesting("a", "a"), ModelInput.of(_A)),
        ContextAwaitingTools(requests=(_request("a"),)),
    ),
    "response in a later input": (
        (_requesting("a"), _M, ModelInput.of(_A)),
        ContextAwaitingModel(),
    ),
    "unknown response": (
        (_requesting("a"), ModelInput.of(_response("x"))),
        ContextAwaitingTools(requests=(_request("a"),)),
    ),
    "earlier round without a response": ((_requesting("a"), _FINAL), ContextComplete()),
    "direct output": (
        (_requesting("a"), ModelInput.of(_A), _direct("a")),
        ContextComplete(),
    ),
    "message behind a direct output": (
        (_requesting("a"), ModelInput.of(_A), _direct("a"), _M),
        ContextAwaitingModel(),
    ),
    "empty output": ((_M, ModelOutput.of()), ContextComplete()),
    "empty input": ((_FINAL, ModelInput.of()), ContextAwaitingModel()),
}


@pytest.mark.parametrize("name", _CONTINUATIONS)
def test_context_continuation(name: str) -> None:
    context, expected = _CONTINUATIONS[name]

    assert context_continuation(context) == expected


_PAIRED: dict[str, ModelContext] = {
    "empty": (),
    "messages": (_M, _N, _FINAL),
    "rounds": (
        _M,
        _requesting("a", "b"),
        ModelInput.of(_A, _B),
        _requesting("a"),
        ModelInput.of(_A, _text("note"), meta={"k": "v"}),
        _N,
        _FINAL,
    ),
    "direct output": (_requesting("a"), ModelInput.of(_A), _direct("a"), _M),
    "shared identifiers": (
        _requesting("a", "a"),
        ModelInput.of(_response("a", "1"), _response("a", "2")),
    ),
    "empty elements": (ModelInput.of(), ModelOutput.of(), ModelInput.of(), _FINAL),
    "empty input behind a round": (_requesting("a"), ModelInput.of(_A), ModelInput.of()),
}


@pytest.mark.parametrize("name", _PAIRED)
def test_context_pairing_leaves_paired_rounds(name: str) -> None:
    context = _PAIRED[name]
    pairing = context_pairing(context)

    assert pairing.context is context
    assert (pairing.added, pairing.dropped, pairing.moved) == (0, 0, 0)


# context, paired context, numbers of added, dropped and moved responses
_UNPAIRED: dict[str, tuple[ModelContext, ModelContext, tuple[int, int, int]]] = {
    "earlier round without a response": (
        (_requesting("a", "b"), ModelInput.of(_A), _FINAL, _M),
        (_requesting("a", "b"), ModelInput.of(_A, _interrupted("b")), _FINAL, _M),
        (1, 0, 0),
    ),
    "message ahead of the response": (
        (_requesting("a"), _M, ModelInput.of(_A)),
        (_requesting("a"), ModelInput.of(_A), _M),
        (0, 0, 1),
    ),
    "responses in two inputs": (
        (_requesting("a", "b"), ModelInput.of(_B, _text("one")), ModelInput.of(_A, _text("two"))),
        (_requesting("a", "b"), ModelInput.of(_A, _B, _text("one")), ModelInput.of(_text("two"))),
        (0, 0, 2),
    ),
    # complete, but not in request order
    "responses in another order": (
        (_requesting("a", "b"), ModelInput.of(_B, _A, meta={"k": "v"}), _M),
        (_requesting("a", "b"), ModelInput.of(_A, _B, meta={"k": "v"}), _M),
        (0, 0, 2),
    ),
    "content ahead of the response in one input": (
        (_requesting("a"), ModelInput.of(_text("note"), _A, meta={"k": "v"})),
        (_requesting("a"), ModelInput.of(_A, _text("note"), meta={"k": "v"})),
        (0, 0, 1),
    ),
    "response of a dropped request": (
        (_M, ModelInput.of(_A), _N, _FINAL),
        (_M, _N, _FINAL),
        (0, 1, 0),
    ),
    "response behind a final output": (
        (_FINAL, ModelInput.of(_A, _text("note"), meta={"k": "v"})),
        (_FINAL, ModelInput.of(_text("note"), meta={"k": "v"})),
        (0, 1, 0),
    ),
    "unknown response in the response input": (
        (_requesting("a"), ModelInput.of(_response("x"), _text("note"), _A)),
        (_requesting("a"), ModelInput.of(_A, _text("note"))),
        (0, 1, 1),
    ),
    "first of several responses": (
        (_requesting("a"), ModelInput.of(_A, _response("a", "again")), ModelInput.of(_A)),
        (_requesting("a"), ModelInput.of(_A)),
        (0, 2, 0),
    ),
    "shared identifier answered once": (
        (_requesting("a", "a"), ModelInput.of(_A)),
        (_requesting("a", "a"), ModelInput.of(_A, _interrupted("a"))),
        (1, 0, 0),
    ),
    "message directly behind the requests": (
        (_requesting("a"), _M),
        (_requesting("a"), ModelInput.of(_interrupted("a")), _M),
        (1, 0, 0),
    ),
    "requests as the last element": (
        (_M, _requesting("a", "b")),
        (_M, _requesting("a", "b"), ModelInput.of(_interrupted("a"), _interrupted("b"))),
        (2, 0, 0),
    ),
    "several rounds": (
        (
            _requesting("a"),
            _requesting("a", "b"),
            _M,
            ModelInput.of(_B),
            _requesting("b"),
            ModelInput.of(_B),
            _N,
        ),
        (
            _requesting("a"),
            ModelInput.of(_interrupted("a")),
            _requesting("a", "b"),
            ModelInput.of(_interrupted("a"), _B),
            _M,
            _requesting("b"),
            ModelInput.of(_B),
            _N,
        ),
        (2, 0, 1),
    ),
    "response behind a direct output": (
        (_requesting("a"), _direct("a"), ModelInput.of(_A)),
        (_requesting("a"), ModelInput.of(_interrupted("a")), _direct("a")),
        (1, 1, 0),
    ),
    "empty input behind the requests": (
        (_requesting("a"), ModelInput.of(), ModelInput.of(_A)),
        (_requesting("a"), ModelInput.of(_A), ModelInput.of()),
        (0, 0, 1),
    ),
}


@pytest.mark.parametrize("name", _UNPAIRED)
def test_context_pairing_rebuilds_unpaired_rounds(name: str) -> None:
    context, expected, counts = _UNPAIRED[name]
    pairing = context_pairing(context)

    assert pairing.context == expected
    assert (pairing.added, pairing.dropped, pairing.moved) == counts


@pytest.mark.parametrize("name", _UNPAIRED)
def test_context_pairing_is_idempotent(name: str) -> None:
    paired = context_pairing(_UNPAIRED[name][0]).context

    assert context_pairing(paired).context is paired


def _random_item(random: Random) -> ContextItem:
    identifiers = random.choices("abx", k=random.randint(1, 3))
    text = str(random.randint(0, 99))
    match random.randint(0, 7):
        case 0:
            return _requesting(*identifiers)

        case 1:
            return _direct(*identifiers)

        case 2:
            return random.choice((_FINAL, ModelOutput.of(), ModelInput.of()))

        case 3:
            return _message(text)

        case 4:
            blocks = [*(_response(identifier, text) for identifier in identifiers), _text(text)]
            random.shuffle(blocks)
            return ModelInput.of(*blocks)

        case _:
            return _response(identifiers[0], text)


# generated sequences, repeated with the same seeds
@pytest.mark.parametrize("seed", range(200))
def test_context_functions_hold_for_generated_items(seed: int) -> None:
    random = Random(seed)
    context: ModelContext = tuple(
        item
        for item in (_random_item(random) for _ in range(6))
        if not isinstance(item, ModelToolResponse)
    )
    items = [_random_item(random) for _ in range(12)]
    split = random.randint(0, len(items))

    merged = context_merged(context, items)
    one_by_one = context
    for item in items:
        one_by_one = context_merged(one_by_one, (item,))

    assert one_by_one == merged
    assert context_merged(context_merged(context, items[:split]), items[split:]) == merged

    paired = context_pairing(merged).context
    assert context_pairing(paired).context is paired
    # everything but responses stays, in its order
    assert _without_responses(paired) == _without_responses(merged)
    # a paired context has no request left without a response
    assert not isinstance(context_continuation(paired), ContextAwaitingTools)
    assert answered_requests(merged) == _answered(paired)


def _answered(paired: ModelContext) -> Sequence[tuple[ModelToolRequest, ModelToolResponse]]:
    # requests of the last output and responses directly after it, except for the added ones
    last = max(
        (index for index, element in enumerate(paired) if isinstance(element, ModelOutput)),
        default=None,
    )
    if last is None or not (requests := paired[last].tool_requests):
        return ()

    return tuple(
        (request, response)
        for request, response in zip(requests, paired[last + 1].tool_responses, strict=True)
        if response != interruption_response(request)
    )


def _without_responses(context: ModelContext) -> Sequence[object]:
    return [
        block
        for element in context
        for block in (element.input if isinstance(element, ModelInput) else element.output)
        if not isinstance(block, ModelToolResponse)
    ]


# a journal of complete rounds needs no correction
def test_merged_rounds_are_paired() -> None:
    merged = context_merged(
        (_M,),
        (_requesting("a", "b"), _N, _B, _A, _requesting("a"), _M, _A, _direct("a"), _FINAL),
    )

    assert context_pairing(merged).context is merged


def test_interruption_response_depends_on_the_request_only() -> None:
    request = ModelToolRequest.of("call-1", tool="write", arguments={"path": "x"}, meta={"k": "v"})
    response = interruption_response(request)

    assert response == ModelToolResponse(
        identifier="call-1",
        tool="write",
        status="error",
        content=MultimodalContent.of(
            "<error>Tool execution was interrupted. It may have partially run and its effects are"
            " unknown. Check what it changed before repeating it.</error>"
        ),
    )
    assert not response.meta
    assert context_pairing((ModelOutput.of(request),)).context[1] == ModelInput.of(response)


_SERIALIZING = """
from draive.models import ModelOutput, ModelToolRequest
from draive.models._context import context_pairing

request = ModelToolRequest.of("call-1", tool="write", arguments={"path": "x"})
print(context_pairing((ModelOutput.of(request),)).context[1].to_json(), end="")
"""


@pytest.mark.asyncio
async def test_interruption_response_serializes_equally_across_processes() -> None:
    outputs: list[bytes] = []
    for hash_seed in ("1", "2"):
        process = await create_subprocess_exec(
            sys.executable,
            "-c",
            _SERIALIZING,
            env={"PYTHONHASHSEED": hash_seed},
            stdout=PIPE,
        )
        output, _ = await process.communicate()
        assert process.returncode == 0
        outputs.append(output)

    assert outputs[0]
    assert outputs[0] == outputs[1]
