import asyncio
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from enum import Enum, Flag, IntEnum, ReprEnum, StrEnum
from functools import wraps
from typing import Annotated, Any, Literal, Protocol

import pytest
from haiway import Meta

from draive import (
    ArtifactContent,
    CoroutineTool,
    ModelToolRequest,
    ModelToolResponse,
    ModelTools,
    Multimodal,
    MultimodalContent,
    MultimodalContentPart,
    MultimodalTag,
    ProcessingEvent,
    ResourceContent,
    ResourceReference,
    State,
    TextContent,
    Toolbox,
    ToolOutputChunk,
    ToolsProvider,
    ctx,
    tool,
)


def _text_of(parts: Sequence[MultimodalContentPart]) -> str:
    return "".join(part.to_str() for part in parts)


def _multimodal_text_of(*elements: object) -> str:
    parts: list[Multimodal] = []
    for element in elements:
        assert isinstance(element, MultimodalContentPart)
        parts.append(element)

    return MultimodalContent.of(*parts).to_str()


@pytest.mark.asyncio
async def test_empty_toolbox_model_tools_returns_model_tools_none() -> None:
    async with ctx.scope("test"):
        model_tools = Toolbox.empty.model_tools(iteration=0)

    assert model_tools == ModelTools.none


@pytest.mark.asyncio
async def test_handle_without_requests_yields_no_chunks() -> None:
    async with ctx.scope("test"):
        chunks = [chunk async for chunk in Toolbox.empty.handle(())]

    assert chunks == []


@pytest.mark.asyncio
async def test_handle_returns_error_response_for_unknown_tool() -> None:
    async with ctx.scope("test"):
        chunks = [
            chunk
            async for chunk in Toolbox.empty.handle(
                (ModelToolRequest.of("r1", tool="missing", arguments={}),)
            )
        ]

    assert len(chunks) == 1
    response = chunks[0]
    assert isinstance(response, ModelToolResponse)
    assert response.identifier == "r1"
    assert response.tool == "missing"
    assert response.status == "error"
    assert response.content.to_str() == "<error>Requested unknown tool `missing`</error>"


@pytest.mark.asyncio
async def test_handle_response_tool_streams_events_and_returns_accumulated_response() -> None:
    async with ctx.scope("test"):

        @tool
        async def lookup(value: str):
            yield ProcessingEvent.of("progress", f"checking:{value}")
            yield TextContent.of("A:")
            yield TextContent.of(value)

        chunks = [
            chunk
            async for chunk in Toolbox.of(lookup).handle(
                (ModelToolRequest.of("r1", tool="lookup", arguments={"value": "x"}),)
            )
        ]

    assert len(chunks) == 2
    event = chunks[0]
    response = chunks[1]
    assert isinstance(event, ProcessingEvent)
    assert event.event == "progress"
    assert event.content.to_str() == "checking:x"
    assert event.meta["tool"] == "lookup"
    assert event.meta["request"] == "r1"
    assert isinstance(response, ModelToolResponse)
    assert response.status == "success"
    assert response.content.to_str() == "A:x"


@pytest.mark.asyncio
async def test_handle_response_tool_returns_error_response_with_partial_result() -> None:
    async with ctx.scope("test"):

        @tool
        async def unstable():
            yield ProcessingEvent.of("progress", "started")
            yield TextContent.of("partial")
            raise RuntimeError("boom")

        chunks = [
            chunk
            async for chunk in Toolbox.of(unstable).handle(
                (ModelToolRequest.of("r1", tool="unstable", arguments={}),)
            )
        ]

    assert len(chunks) == 2
    assert isinstance(chunks[0], ProcessingEvent)
    response = chunks[1]
    assert isinstance(response, ModelToolResponse)
    assert response.status == "error"
    assert (
        response.content.to_str() == "partial<error>Tool execution failed with RuntimeError</error>"
    )


@pytest.mark.asyncio
async def test_handle_output_tool_yields_event_then_output_parts_then_response() -> None:
    async with ctx.scope("test"):

        @tool(handling="output")
        async def amplify(value: str):
            yield ProcessingEvent.of("progress", "starting")
            yield TextContent.of("OUT:")
            yield TextContent.of(value)

        chunks = [
            chunk
            async for chunk in Toolbox.of(amplify).handle(
                (ModelToolRequest.of("r1", tool="amplify", arguments={"value": "x"}),)
            )
        ]

    assert len(chunks) == 4
    event = chunks[0]
    output_parts = chunks[1:3]
    response = chunks[3]
    assert isinstance(event, ProcessingEvent)
    assert event.event == "progress"
    assert event.meta["tool"] == "amplify"
    assert event.meta["request"] == "r1"
    assert _multimodal_text_of(*output_parts) == "OUT:x"
    assert isinstance(response, ModelToolResponse)
    assert response.status == "success"
    assert response.content.to_str() == "OUT:x"


@pytest.mark.asyncio
async def test_handle_output_tool_returns_error_response_with_partial_result() -> None:
    async with ctx.scope("test"):

        @tool(handling="output")
        async def unstable_output():
            yield TextContent.of("OUT:")
            raise RuntimeError("boom")

        chunks = [
            chunk
            async for chunk in Toolbox.of(unstable_output).handle(
                (ModelToolRequest.of("r1", tool="unstable_output", arguments={}),)
            )
        ]

    assert len(chunks) == 2
    assert _multimodal_text_of(*chunks[:1]) == "OUT:"
    response = chunks[1]
    assert isinstance(response, ModelToolResponse)
    assert response.status == "error"
    assert response.content.to_str() == "OUT:<error>Tool execution failed with RuntimeError</error>"


@pytest.mark.asyncio
async def test_filtered_with_empty_tool_names_returns_empty_toolbox() -> None:
    async with ctx.scope("test"):

        @tool
        async def ping() -> str:
            return "pong"

        filtered = Toolbox.of(ping).filtered(tools=set())

    assert filtered.tools == {}


@pytest.mark.asyncio
async def test_model_tools_keeps_specific_suggestion_after_replacing_tool_instance() -> None:
    async with ctx.scope("test"):

        @tool
        async def ping() -> str:
            return "pong"

        toolbox = Toolbox.of(ping, suggesting=ping)
        updated = ping.updating(description="Updated description")

        model_tools = toolbox.with_tools(updated).model_tools(iteration=0)

    assert model_tools.selection == updated.specification


@pytest.mark.asyncio
async def test_tools_provider_toolbox_accepts_tool_suggestion() -> None:
    async with ctx.scope("test"):

        @tool
        async def ping() -> str:
            return "pong"

        async def load_tools(**extra: Any) -> tuple[()]:
            return ()

        toolbox = await ToolsProvider(load_tools).toolbox(ping, suggesting=ping)

    assert toolbox.model_tools(iteration=0).selection == ping.specification


@pytest.mark.asyncio
async def test_tools_provider_toolbox_uses_provider_meta_by_default() -> None:
    async with ctx.scope("test"):

        async def load_tools(**extra: Any) -> tuple[()]:
            return ()

        toolbox = await ToolsProvider(
            load_tools,
            meta=Meta.of({"provider": "value"}),
        ).toolbox()

    assert toolbox.meta == Meta.of({"provider": "value"})


@pytest.mark.asyncio
async def test_of_existing_toolbox_returns_the_same_instance_without_meta() -> None:
    async with ctx.scope("test"):

        @tool
        async def ping() -> str:
            return "pong"

        toolbox = Toolbox.of(ping, meta={"tag": "value"})

    assert Toolbox.of(toolbox) is toolbox


@pytest.mark.asyncio
async def test_of_existing_toolbox_merges_provided_meta() -> None:
    async with ctx.scope("test"):

        @tool
        async def ping() -> str:
            return "pong"

        toolbox = Toolbox.of(ping, meta={"tag": "base", "kept": "value"})

    updated = Toolbox.of(toolbox, meta={"tag": "override", "added": "value"})

    assert updated is not toolbox
    assert toolbox.meta == Meta.of({"tag": "base", "kept": "value"})
    assert updated.meta == Meta.of({"tag": "override", "kept": "value", "added": "value"})
    assert updated.tools == toolbox.tools


@pytest.mark.asyncio
async def test_tools_provider_toolbox_allows_overriding_provider_meta() -> None:
    async with ctx.scope("test"):

        async def load_tools(**extra: Any) -> tuple[()]:
            return ()

        toolbox = await ToolsProvider(
            load_tools,
            meta=Meta.of({"provider": "value"}),
        ).toolbox(meta={"call": "value"})

    assert toolbox.meta == Meta.of({"call": "value"})


@pytest.mark.asyncio
async def test_tool_updating_allows_clearing_meta() -> None:
    async with ctx.scope("test"):

        @tool(meta={"tag": "value"})
        async def ping() -> str:
            return "pong"

        updated = ping.updating(meta=Meta.empty)

    assert ping.meta == Meta.of({"tag": "value"})
    assert updated.meta == Meta.empty


@pytest.mark.asyncio
async def test_handle_abandoned_mid_stream_leaves_no_pending_callback_errors() -> None:
    # cancelling the tool tasks fires their done callback, which must not ask a
    # cancelled task for its exception - doing so raises into the event loop
    loop_errors: list[str] = []

    def record_loop_error(loop: object, context: Mapping[str, Any]) -> None:
        loop_errors.append(str(context.get("message")))

    @tool(name="slow")
    async def slow() -> str:
        await asyncio.sleep(5)
        return "done"

    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(record_loop_error)
    try:
        async with ctx.scope("test"):
            stream = Toolbox.of(slow).handle(
                (
                    ModelToolRequest.of("r1", tool="slow", arguments={}),
                    ModelToolRequest.of("r2", tool="slow", arguments={}),
                )
            )
            pending = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0.01)  # let the tool tasks start
            pending.cancel()
            with suppress(asyncio.CancelledError):
                await pending

            await stream.aclose()

        await asyncio.sleep(0)  # let any pending callback run

    finally:
        loop.set_exception_handler(previous_handler)

    assert loop_errors == []


@pytest.mark.asyncio
async def test_handle_waits_for_every_request_to_respond() -> None:
    # the merged stream must not end with the first finished tool - every request
    # has to deliver its response, including the ones still running at that time
    async with ctx.scope("test"):

        @tool(name="fast", handling="output")
        async def fast():
            yield TextContent.of("fast-out")

        @tool(name="slow", handling="output")
        async def slow():
            await asyncio.sleep(0.05)
            yield TextContent.of("slow-out")

        chunks = [
            chunk
            async for chunk in Toolbox.of(fast, slow).handle(
                (
                    ModelToolRequest.of("r1", tool="fast", arguments={}),
                    ModelToolRequest.of("r2", tool="slow", arguments={}),
                )
            )
        ]

    responses = [chunk for chunk in chunks if isinstance(chunk, ModelToolResponse)]
    assert [response.identifier for response in responses] == ["r1", "r2"]
    assert all(response.status == "success" for response in responses)

    outputs = [chunk for chunk in chunks if isinstance(chunk, MultimodalContentPart)]
    assert [chunk.meta["request"] for chunk in outputs] == ["r1", "r2"]
    assert _text_of(outputs) == "fast-outslow-out"


@pytest.mark.asyncio
async def test_handle_keeps_output_contiguous_per_request() -> None:
    # the first request producing output streams it directly, the output of the
    # others is accumulated and appended once the streaming one finishes
    async with ctx.scope("test"):
        first_started = asyncio.Event()
        second_started = asyncio.Event()

        @tool(name="first", handling="output")
        async def first():
            yield TextContent.of("f1")
            first_started.set()
            await second_started.wait()
            yield TextContent.of("f2")

        @tool(name="second", handling="output")
        async def second():
            await first_started.wait()
            yield TextContent.of("s1")
            second_started.set()
            yield TextContent.of("s2")

        chunks = [
            chunk
            async for chunk in Toolbox.of(first, second).handle(
                (
                    ModelToolRequest.of("r1", tool="first", arguments={}),
                    ModelToolRequest.of("r2", tool="second", arguments={}),
                )
            )
        ]

    outputs = [chunk for chunk in chunks if isinstance(chunk, MultimodalContentPart)]
    assert [chunk.to_str() for chunk in outputs] == ["f1", "f2", "s1", "s2"]
    assert [chunk.meta["request"] for chunk in outputs] == ["r1", "r1", "r2", "r2"]

    responses = [chunk for chunk in chunks if isinstance(chunk, ModelToolResponse)]
    assert {response.identifier for response in responses} == {"r1", "r2"}
    assert all(response.status == "success" for response in responses)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"count": "many", "label": "x"}, "Validation of .count failed"),
        ({"label": "x"}, "missing 1 required positional argument: 'count'"),
        ({"count": 1, "label": "x", "extra": 1}, "Unexpected keyword argument 'extra'"),
    ],
)
async def test_handle_invalid_arguments_reports_actionable_error(
    arguments: Mapping[str, Any],
    expected: str,
) -> None:
    @tool
    async def counting(count: int, label: str) -> str:
        return label * count

    async with ctx.scope("test"):
        chunks = [
            chunk
            async for chunk in Toolbox.of(counting).handle(
                (ModelToolRequest.of("r1", tool="counting", arguments=arguments),)
            )
        ]

    (response,) = chunks
    assert isinstance(response, ModelToolResponse)
    assert response.status == "error"
    text = response.content.to_str()
    assert expected in text
    assert "Traceback" not in text


@pytest.mark.asyncio
async def test_handle_invalid_arguments_message_does_not_echo_values() -> None:
    @tool
    async def counting(count: int) -> str:
        return "x" * count

    async with ctx.scope("test"):
        chunks = [
            chunk
            async for chunk in Toolbox.of(counting).handle(
                (ModelToolRequest.of("r1", tool="counting", arguments={"count": "s3cr3t-value"}),)
            )
        ]

    (response,) = chunks
    assert isinstance(response, ModelToolResponse)
    assert "s3cr3t-value" not in response.content.to_str()


@pytest.mark.asyncio
async def test_handle_type_error_inside_tool_body_stays_opaque() -> None:
    @tool
    async def broken(value: int) -> str:
        raise TypeError(f"unsupported {value}")

    async with ctx.scope("test"):
        chunks = [
            chunk
            async for chunk in Toolbox.of(broken).handle(
                (ModelToolRequest.of("r1", tool="broken", arguments={"value": 1}),)
            )
        ]

    (response,) = chunks
    assert isinstance(response, ModelToolResponse)
    assert response.content.to_str() == "<error>Tool execution failed with TypeError</error>"


@pytest.mark.asyncio
async def test_handle_returns_responses_in_request_order() -> None:
    gates: Mapping[str, asyncio.Event] = {name: asyncio.Event() for name in ("a", "b", "c")}

    @tool
    async def waiting(name: str) -> str:
        await gates[name].wait()
        return name

    @tool
    async def eventful(name: str):
        yield ProcessingEvent.of("started", name)
        await gates[name].wait()
        yield TextContent.of(name)

    toolbox = Toolbox.of(waiting, eventful)
    async with ctx.scope("test"):
        stream = toolbox.handle(
            (
                ModelToolRequest.of("r1", tool="eventful", arguments={"name": "a"}),
                ModelToolRequest.of("r2", tool="waiting", arguments={"name": "b"}),
                ModelToolRequest.of("r3", tool="waiting", arguments={"name": "c"}),
            )
        )
        first = await asyncio.wait_for(anext(stream), 1)  # event is not held back
        assert isinstance(first, ProcessingEvent)
        gates["c"].set()
        gates["b"].set()
        await asyncio.sleep(0.05)
        gates["a"].set()
        rest = [chunk async for chunk in stream]

    responses = [chunk.identifier for chunk in rest if isinstance(chunk, ModelToolResponse)]
    assert responses == ["r1", "r2", "r3"]


@pytest.mark.asyncio
async def test_handle_generator_tool_reports_invalid_arguments_to_the_model() -> None:
    async with ctx.scope("test"):

        @tool
        async def amplify(value: str):
            yield TextContent.of(value)

        chunks = [
            chunk
            async for chunk in Toolbox.of(amplify).handle(
                (ModelToolRequest.of("r1", tool="amplify", arguments={}),)
            )
        ]

    assert len(chunks) == 1
    response = chunks[0]
    assert isinstance(response, ModelToolResponse)
    assert response.status == "error"
    assert "Invalid arguments of tool `amplify`" in response.content.to_str()


type _Number = int
type _Content = Multimodal
type _Nested = Sequence[_Nested | str]
type _Rec = _Rec | int  # pyright: ignore[reportGeneralTypeIssues]
type _GenericRec[T] = _GenericRec[T] | int  # pyright: ignore[reportGeneralTypeIssues]


class _Described(Protocol):
    def describe(self) -> str: ...


class _Kind(StrEnum):
    TEXT = "text"


async def _int() -> int:
    raise NotImplementedError


async def _none() -> None:
    raise NotImplementedError


async def _dict() -> dict[str, Any]:
    raise NotImplementedError


async def _list() -> list[str]:
    raise NotImplementedError


async def _parts() -> Sequence[TextContent]:
    raise NotImplementedError


async def _optional_int() -> int | None:
    raise NotImplementedError


async def _int_literal() -> Literal[1]:
    raise NotImplementedError


async def _annotated_int() -> Annotated[int, "number"]:
    raise NotImplementedError


async def _int_alias() -> _Number:
    raise NotImplementedError


async def _int_string():
    raise NotImplementedError


# string annotations as `from __future__ import annotations` leaves them
_int_string.__annotations__ = {"return": "int"}


@wraps(_int)
def _wrapped_int() -> Coroutine[None, None, int]:
    return _int()


async def _str() -> str:
    raise NotImplementedError


async def _content() -> MultimodalContent:
    raise NotImplementedError


async def _tag() -> MultimodalTag:
    raise NotImplementedError


async def _text() -> TextContent:
    raise NotImplementedError


async def _reference() -> ResourceReference:
    raise NotImplementedError


async def _resource() -> ResourceContent:
    raise NotImplementedError


async def _artifact() -> ArtifactContent:
    raise NotImplementedError


async def _str_subclass() -> _Kind:
    raise NotImplementedError


async def _forward_reference() -> _Later:
    raise NotImplementedError


async def _text_string():
    raise NotImplementedError


_text_string.__annotations__ = {"return": "TextContent"}


async def _multimodal() -> Multimodal:
    raise NotImplementedError


async def _multimodal_alias() -> _Content:
    raise NotImplementedError


async def _str_literal() -> Literal["done"]:
    raise NotImplementedError


async def _annotated_str() -> Annotated[str, "text"]:
    raise NotImplementedError


async def _optional_str() -> str | None:
    raise NotImplementedError


async def _text_or_int() -> TextContent | int:
    raise NotImplementedError


async def _str_sequence() -> Sequence[str]:
    raise NotImplementedError


async def _any_sequence() -> Sequence[Any]:
    raise NotImplementedError


async def _nested() -> _Nested:
    raise NotImplementedError


async def _state() -> State:
    raise NotImplementedError


async def _protocol() -> _Described:
    raise NotImplementedError


async def _any() -> Any:
    raise NotImplementedError


async def _object() -> object:
    raise NotImplementedError


async def _generic[Result: Multimodal](result: Result) -> Result:
    return result


async def _unannotated():
    raise NotImplementedError


@wraps(_str)
def _wrapped_str() -> Coroutine[None, None, str]:
    return _str()


def _declaring_coroutine() -> Coroutine[None, None, str]:
    return _str()


_declaring_coroutine.__wrapped__ = _str  # pyright: ignore[reportFunctionMemberAccess]


async def _stream() -> AsyncGenerator[ToolOutputChunk]:
    yield TextContent.of("chunk")


class _Later(StrEnum):
    TEXT = "text"


class _Plain(Enum):
    ONE = 1


class _Count(IntEnum):
    ONE = 1


class _Bits(Flag):
    ONE = 1


async def _rec():
    raise NotImplementedError


# the checker can't resolve a self-referencing alias, so it is not declared in the signature
_rec.__annotations__ = {"return": _Rec}


async def _generic_rec():
    raise NotImplementedError


_generic_rec.__annotations__ = {"return": _GenericRec[str]}


async def _enum() -> Enum:
    raise NotImplementedError


async def _repr_enum() -> ReprEnum:
    raise NotImplementedError


async def _plain_enum() -> _Plain:
    raise NotImplementedError


async def _int_enum() -> _Count:
    raise NotImplementedError


async def _flag() -> _Bits:
    raise NotImplementedError


@pytest.mark.parametrize(
    ("function", "declared"),
    [
        (_int, "`int`"),
        (_none, "`NoneType`"),
        (_dict, "`dict[str, typing.Any]`"),
        (_list, "`list[str]`"),
        (_parts, "`collections.abc.Sequence[draive.multimodal.text.TextContent]`"),
        (_optional_int, "`int | None`"),
        (_int_literal, "`Literal[1]`"),
        (_annotated_int, "`Annotated[int, 'number']`"),
        (_int_alias, "`_Number`"),
        (_int_string, "`int`"),
        (_wrapped_int, "`int`"),
        (_plain_enum, "`tests.test_toolbox._Plain`"),
        (_int_enum, "`tests.test_toolbox._Count`"),
        (_flag, "`tests.test_toolbox._Bits`"),
    ],
)
def test_tool_rejects_result_never_being_content(
    function: Callable[..., Coroutine[None, None, Any]],
    declared: str,
) -> None:
    with pytest.raises(TypeError) as exc_info:
        tool(name="checked")(function)

    assert str(exc_info.value) == (
        f"Unsupported result of tool `checked`, {declared} is never multimodal content,"
        " tools have to return one of MultimodalContent, MultimodalTag, TextContent,"
        " ResourceReference, ResourceContent, ArtifactContent, str"
        " - convert other values i.e. to a string"
    )


@pytest.mark.parametrize(
    "function",
    [
        _str,
        _content,
        _tag,
        _text,
        _reference,
        _resource,
        _artifact,
        _str_subclass,
        _forward_reference,
        _text_string,
        _multimodal,
        _multimodal_alias,
        _str_literal,
        _annotated_str,
        _optional_str,
        _text_or_int,
        _str_sequence,
        _any_sequence,
        _nested,
        _state,
        _protocol,
        _any,
        _object,
        _generic,
        _unannotated,
        _wrapped_str,
        _declaring_coroutine,
        _stream,
        _rec,
        _generic_rec,
        _enum,
        _repr_enum,
    ],
)
def test_tool_accepts_result_which_can_be_content(
    function: Callable[..., Any],
) -> None:
    assert tool(function).name == function.__name__


def _checked_tool() -> CoroutineTool[[], Any]:
    return CoroutineTool(
        _str,
        name="checked",
        description=None,
        parameters=None,
        handling="response",
        meta=Meta.empty,
    )


def test_coroutine_tool_rejects_result_never_being_content() -> None:
    function: Callable[..., Coroutine[None, None, Any]] = _int
    with pytest.raises(TypeError, match="`int` is never multimodal content"):
        CoroutineTool(
            function,  # pyright: ignore[reportArgumentType]
            name="checked",
            description=None,
            parameters=None,
            handling="response",
            meta=Meta.empty,
        )


def test_tool_updating_rejects_function_result_never_being_content() -> None:
    function: Callable[..., Coroutine[None, None, Any]] = _int
    with pytest.raises(TypeError, match="`int` is never multimodal content"):
        _checked_tool().updating(function=function)


@pytest.mark.asyncio
async def test_tool_updating_same_function_copies_without_checking_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _checked_tool()

    def fail(*_: Any) -> bool:
        raise AssertionError("result checked again")

    monkeypatch.setattr("draive.tools.function._excludes", fail)
    updated = original.updating(name="renamed", description="described")

    assert updated is not original
    assert (original.name, original.description) == ("checked", None)
    assert updated.name == "renamed"
    assert updated.specification.name == "renamed"
    assert updated.specification.description == "described"
    assert updated.parameters == original.parameters
    assert updated.handling == original.handling
    assert updated.execution == original.execution
    with pytest.raises(AssertionError):
        original.updating(function=_content)

    monkeypatch.undo()
    assert [part async for part in _ok_tool().updating(name="x").call()] == [TextContent.of("ok")]


async def _ok() -> str:
    return "ok"


def _ok_tool() -> CoroutineTool[[], str]:
    return CoroutineTool(
        _ok,
        name="ok",
        description=None,
        parameters=None,
        handling="response",
        meta=Meta.empty,
    )
