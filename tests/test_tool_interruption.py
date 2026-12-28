import asyncio
from collections.abc import AsyncGenerator, Callable
from typing import Any

import pytest
from haiway import BasicValue, ctx, retry, timeout

import draive
from draive import (
    Agent,
    AgentIdentity,
    AgentMessage,
    CoroutineTool,
    GeneratorTool,
    ModelToolHandling,
    ModelToolParametersSpecification,
    ModelToolRequest,
    ModelToolResponse,
    ModelToolSpecification,
    MultimodalContent,
    MultimodalContentPart,
    ProcessingEvent,
    TextContent,
    Tool,
    Toolbox,
    ToolExecution,
    ToolOutputChunk,
    tool,
)
from draive.agents import AgentsGroup
from draive.models._context import interruption_response
from draive.tools.function import is_repeatable

type _Chunk = ModelToolResponse | ProcessingEvent | MultimodalContentPart


@tool
async def _coroutine_tool() -> str:
    return "done"


@tool
async def _generator_tool() -> AsyncGenerator[MultimodalContentPart]:
    yield TextContent.of("done")


@tool
@retry
async def _rerun_coroutine_tool() -> str:
    return "done"


@tool
@retry
async def _rerun_generator_tool() -> AsyncGenerator[MultimodalContentPart]:
    yield TextContent.of("done")


def _request(
    identifier: str,
    name: str,
    **arguments: str,
) -> ModelToolRequest:
    return ModelToolRequest.of(identifier, tool=name, arguments=arguments)


async def _resumed(toolbox: Toolbox, *requests: ModelToolRequest) -> list[_Chunk]:
    async with ctx.scope("test"), asyncio.timeout(1):
        return [chunk async for chunk in toolbox.resume(requests)]


class _Service:
    @retry
    async def bound(self) -> str:
        return "done"

    @retry
    async def bound_generator(self) -> AsyncGenerator[MultimodalContentPart]:
        yield TextContent.of("done")

    async def bound_plain(self) -> str:
        return "done"


class _CustomTool:
    """Implements only what `Tool` requires."""

    name: str = "custom"
    description: str | None = None
    parameters: ModelToolParametersSpecification = _coroutine_tool.parameters
    specification: ModelToolSpecification = _coroutine_tool.specification
    handling: ModelToolHandling = "response"
    execution: ToolExecution = "inline"

    def __init__(self) -> None:
        self.calls: int = 0

    async def call(self, **arguments: BasicValue) -> AsyncGenerator[ToolOutputChunk]:
        self.calls += 1
        yield TextContent.of("done")


async def _plain() -> str:
    return "done"


async def _plain_generator() -> AsyncGenerator[MultimodalContentPart]:
    yield TextContent.of("done")


async def _is_run_again(target: Tool) -> bool:
    request = _request("1", target.name)
    (response,) = await _resumed(Toolbox.of(target), request)
    if response == interruption_response(request):
        return False

    assert response == ModelToolResponse.of("1", tool=target.name, content="done")
    return True


# When this fails after an upgrade of haiway, the way draive recognizes `retry` is broken: haiway
# has changed how `retry` wraps functions, and every interrupted call would be reported instead of
# run again. Fix `is_repeatable` in `draive/tools/function.py`.
@pytest.mark.parametrize("function", [_plain, _plain_generator])
@pytest.mark.parametrize("decorator", [retry, retry(limit=2)], ids=["bare", "configured"])
def test_haiway_retry_is_still_recognized_or_its_detection_is_broken(
    decorator: Callable[[Callable[..., Any]], Callable[..., Any]],
    function: Callable[..., Any],
) -> None:
    assert not is_repeatable(tool(function))
    assert is_repeatable(tool(decorator(function))), (
        "haiway's `retry` is no longer recognized, fix `is_repeatable`"
    )


async def _calling_retried() -> str:
    return await retry(_plain)()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("function", "expected"),
    [
        (_plain, False),
        (_plain_generator, False),
        (_calling_retried, False),
        (timeout(1)(_plain), False),
        (_Service().bound_plain, False),
        (retry(_plain), True),
        (retry(limit=3, delay=0.1, catching=ConnectionError)(_plain), True),
        (retry(_plain_generator), True),
        (retry(limit=3)(_plain_generator), True),
        (timeout(1)(retry(_plain)), True),
        (retry(timeout(1)(_plain)), True),
        (_Service().bound, True),
        (_Service().bound_generator, True),
    ],
    ids=[
        "plain",
        "plain-generator",
        "calling-retried",
        "timeout",
        "plain-method",
        "retry",
        "configured-retry",
        "retry-generator",
        "configured-retry-generator",
        "timeout-above-retry",
        "retry-above-timeout",
        "retry-method",
        "retry-generator-method",
    ],
)
async def test_only_tool_with_retry_is_run_again(
    function: Callable[..., Any],
    expected: bool,
) -> None:
    assert await _is_run_again(tool(function)) == expected
    assert await _is_run_again(tool(name="configured")(function)) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("original", [_coroutine_tool, _rerun_coroutine_tool])
async def test_updating_follows_the_function(original: CoroutineTool[[], str]) -> None:
    unchanged = original.updating(name="renamed", description="updated", handling="response")
    assert await _is_run_again(unchanged) == (original is _rerun_coroutine_tool)
    assert await _is_run_again(original.updating(function=retry(_plain)))
    assert not await _is_run_again(original.updating(function=_plain))


@pytest.mark.asyncio
@pytest.mark.parametrize("original", [_generator_tool, _rerun_generator_tool])
async def test_updating_follows_the_generator_function(original: GeneratorTool[[]]) -> None:
    unchanged = original.updating(name="renamed")
    assert await _is_run_again(unchanged) == (original is _rerun_generator_tool)
    assert await _is_run_again(original.updating(function=retry(_plain_generator)))
    assert not await _is_run_again(original.updating(function=_plain_generator))


@pytest.mark.asyncio
async def test_custom_tool_needs_nothing_and_is_reported() -> None:
    custom = _CustomTool()

    assert isinstance(custom, Tool)
    assert not await _is_run_again(custom)
    assert custom.calls == 0


@pytest.mark.asyncio
async def test_call_run_again_has_all_attempts() -> None:
    # the interrupted call has used its only retry already
    calls: list[int] = []
    retried = asyncio.Event()

    @tool
    @retry(limit=1, catching=ConnectionError)
    async def read() -> str:
        calls.append(len(calls) + 1)
        match len(calls):
            case 1 | 3:
                raise ConnectionError()

            case 2:
                retried.set()
                await asyncio.Event().wait()

            case _:
                pass

        return "done"

    request = _request("1", "read")

    async def consume() -> None:
        async for _ in Toolbox.of(read).handle((request,)):
            pass

    async with ctx.scope("test"), asyncio.timeout(1):
        consuming = asyncio.create_task(consume())
        await retried.wait()
        consuming.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consuming

    assert await _resumed(Toolbox.of(read), request) == [
        ModelToolResponse.of("1", tool="read", content="done")
    ]
    assert calls == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_failing_generator_run_again_is_not_retried() -> None:
    calls: list[str] = []

    @tool
    @retry(limit=3)
    async def stream() -> AsyncGenerator[MultimodalContentPart]:
        calls.append("stream")
        yield TextContent.of("partial")
        raise ConnectionError()

    (response,) = await _resumed(Toolbox.of(stream), _request("1", "stream"))

    assert isinstance(response, ModelToolResponse)
    assert response.status == "error"
    assert calls == ["stream"]


def test_retry_above_tool_is_not_a_tool() -> None:
    assert not isinstance(retry(_coroutine_tool), Tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("handling", ["response", "output"])
async def test_tool_without_retry_is_not_run(handling: ModelToolHandling) -> None:
    # an interrupted tool without `retry` yields only the interruption response
    calls: list[str] = []

    @tool(handling=handling)
    async def act() -> str:
        calls.append("act")
        return "done"

    request = _request("1", "act")
    chunks = await _resumed(Toolbox.of(act), request)

    assert chunks == [interruption_response(request)]
    assert calls == []


@pytest.mark.asyncio
async def test_removed_tool_is_reported() -> None:
    request = _request("1", "removed")

    assert await _resumed(Toolbox.of(_rerun_coroutine_tool), request) == [
        interruption_response(request)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("exposing", ["agent", "group"])
@pytest.mark.parametrize("handling", ["response", "output"])
async def test_agent_tools_are_reported(
    exposing: str,
    handling: ModelToolHandling,
) -> None:
    calls: list[AgentMessage] = []

    async def executing(message: AgentMessage) -> AsyncGenerator[MultimodalContentPart]:
        calls.append(message)
        yield TextContent.of("done")

    agent = Agent(identity=AgentIdentity.of(name="worker"), executing=executing)
    target: Tool = (
        agent.as_tool(handling=handling)
        if exposing == "agent"
        else AgentsGroup.of(agent).as_tool(handling=handling)
    )
    request = _request("1", target.name, agent="worker", message="work")

    assert await _resumed(Toolbox.of(target), request) == [interruption_response(request)]
    assert calls == []


@pytest.mark.asyncio
async def test_rerun_tool_gets_the_same_arguments_and_returns_its_result() -> None:
    received: list[str] = []

    @tool
    @retry
    async def read(path: str) -> str:
        received.append(path)
        return "content"

    chunks = await _resumed(Toolbox.of(read), _request("1", "read", path="a.txt"))

    assert received == ["a.txt"]
    assert chunks == [
        ModelToolResponse(
            identifier="1",
            tool="read",
            status="success",
            content=MultimodalContent.of("content"),
        )
    ]


@pytest.mark.asyncio
async def test_rerun_tools_run_concurrently_and_are_delivered_in_request_order() -> None:
    # each tool waits for the other one, running them one by one would time out
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    second_finishing = asyncio.Event()

    @tool
    @retry
    async def first() -> str:
        first_started.set()
        await second_started.wait()
        await second_finishing.wait()  # finish after the last request
        return "first"

    @tool
    @retry
    async def second() -> str:
        second_started.set()
        await first_started.wait()
        second_finishing.set()
        return "second"

    chunks = await _resumed(
        Toolbox.of(first, second, _coroutine_tool),
        _request("1", "first"),
        _request("2", _coroutine_tool.name),
        _request("3", "second"),
    )

    responses = [chunk for chunk in chunks if isinstance(chunk, ModelToolResponse)]
    assert [(response.identifier, response.status) for response in responses] == [
        ("1", "success"),
        ("2", "error"),
        ("3", "success"),
    ]


@pytest.mark.asyncio
async def test_rerun_output_tool_streams_stamped_parts_then_its_response() -> None:
    @tool(handling="output")
    @retry
    async def speak() -> AsyncGenerator[MultimodalContentPart]:
        yield TextContent.of("hello ")
        yield TextContent.of("there")

    chunks = await _resumed(Toolbox.of(speak), _request("1", "speak"))

    assert [
        (chunk.text, chunk.meta.get_str("tool"), chunk.meta.get_str("request"))
        for chunk in chunks
        if isinstance(chunk, TextContent)
    ] == [("hello ", "speak", "1"), ("there", "speak", "1")]
    assert len(chunks) == 3
    response = chunks[-1]
    assert isinstance(response, ModelToolResponse)
    assert response.status == "success"
    assert response.content.to_str() == "hello there"


@pytest.mark.asyncio
async def test_failing_rerun_tool_gives_error_response() -> None:
    @tool
    @retry
    async def fail() -> str:
        raise draive.ToolError("not available")

    request = _request("1", "fail")
    async with ctx.scope("test"):
        handled = [chunk async for chunk in Toolbox.of(fail).handle((request,))]

    chunks = await _resumed(Toolbox.of(fail), request)

    assert chunks == handled
    response = chunks[0]
    assert isinstance(response, ModelToolResponse)
    assert response.status == "error"
    assert response.content.to_str() == "<error>not available</error>"


@pytest.mark.asyncio
async def test_resume_closing_early_releases_running_tools() -> None:
    started = asyncio.Event()
    released: list[str] = []

    @tool
    @retry
    async def slow() -> str:
        started.set()
        try:
            await asyncio.Event().wait()

        finally:
            released.append("slow")

        return "unreachable"

    @tool
    @retry
    async def fast() -> str:
        await started.wait()
        return "fast"

    async with ctx.scope("test"), asyncio.timeout(1):
        stream = Toolbox.of(fast, slow).resume((_request("1", "fast"), _request("2", "slow")))
        chunk = await anext(stream)
        assert isinstance(chunk, ModelToolResponse)
        assert chunk.identifier == "1"
        await stream.aclose()
        assert released == ["slow"]


@pytest.mark.asyncio
async def test_cancelled_rerun_yields_no_response() -> None:
    # the request stays unanswered, so the next continuation can run it again
    started = asyncio.Event()
    received: list[_Chunk] = []
    released: list[str] = []

    @tool
    @retry
    async def slow() -> str:
        started.set()
        try:
            await asyncio.Event().wait()

        finally:
            released.append("slow")

        return "unreachable"

    async def consume() -> None:
        async for chunk in Toolbox.of(slow).resume((_request("1", "slow"),)):
            received.append(chunk)

    async with ctx.scope("test"), asyncio.timeout(1):
        consuming = asyncio.create_task(consume())
        await started.wait()
        consuming.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consuming

    assert received == []
    assert released == ["slow"]
