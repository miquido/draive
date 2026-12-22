import asyncio
from collections.abc import AsyncGenerator

import pytest
from haiway import ctx

import draive
from draive import (
    Agent,
    AgentIdentity,
    AgentMessage,
    CoroutineTool,
    GeneratorTool,
    ModelToolRequest,
    ModelToolResponse,
    MultimodalContent,
    MultimodalContentPart,
    ProcessingEvent,
    TextContent,
    Tool,
    Toolbox,
    ToolInterruption,
    tool,
)
from draive.agents import AgentsGroup
from draive.models._context import interruption_response

type _Chunk = ModelToolResponse | ProcessingEvent | MultimodalContentPart


@tool
async def _coroutine_tool() -> str:
    return "done"


@tool
async def _generator_tool() -> AsyncGenerator[MultimodalContentPart]:
    yield TextContent.of("done")


@tool(interruption="rerun")
async def _rerun_coroutine_tool() -> str:
    return "done"


@tool(interruption="rerun")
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


def test_interruption_type_is_exported() -> None:
    # FR-26, FR-27
    from draive.tools import ToolInterruption as exported

    assert exported is ToolInterruption
    assert "ToolInterruption" in draive.__all__
    assert "ToolInterruption" in draive.tools.__all__


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (_coroutine_tool, "report"),
        (_generator_tool, "report"),
        (_rerun_coroutine_tool, "rerun"),
        (_rerun_generator_tool, "rerun"),
    ],
)
def test_interruption_is_set_by_tool_and_reports_by_default(
    target: Tool,
    expected: ToolInterruption,
) -> None:
    # FR-26, FR-27
    assert target.interruption == expected


@pytest.mark.parametrize(
    ("original", "interruption", "expected"),
    [
        (_coroutine_tool, None, "report"),
        (_coroutine_tool, "rerun", "rerun"),
        (_rerun_coroutine_tool, None, "rerun"),
        (_rerun_coroutine_tool, "report", "report"),
        (_rerun_generator_tool, None, "rerun"),
        (_rerun_generator_tool, "report", "report"),
    ],
)
def test_updating_interruption(
    original: CoroutineTool[[], str] | GeneratorTool[[]],
    interruption: ToolInterruption | None,
    expected: ToolInterruption,
) -> None:
    # FR-26, FR-27
    assert original.updating(interruption=interruption).interruption == expected
    assert original.updating(name="renamed", interruption=interruption).interruption == expected


@pytest.mark.parametrize("interruption", ["report", "rerun"])
def test_updating_function_keeps_interruption(interruption: ToolInterruption) -> None:
    # FR-26, FR-27 - a replaced function builds a new tool instead of copying it
    async def replacement() -> str:
        return "replaced"

    original = _coroutine_tool.updating(interruption=interruption)
    assert original.updating(function=replacement).interruption == interruption


@pytest.mark.asyncio
@pytest.mark.parametrize("handling", ["response", "output"])
async def test_report_tool_is_not_run(handling: draive.ModelToolHandling) -> None:
    # FR-26, FR-28 - an interrupted "report" tool yields only the interruption response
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
    # FR-26
    request = _request("1", "removed")

    assert await _resumed(Toolbox.of(_rerun_coroutine_tool), request) == [
        interruption_response(request)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("exposing", ["agent", "group"])
@pytest.mark.parametrize("handling", ["response", "output"])
async def test_agent_tools_are_reported(
    exposing: str,
    handling: draive.ModelToolHandling,
) -> None:
    # FR-26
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
    request = _request("1", target.name, agent="worker", task="work")

    assert target.interruption == "report"
    assert await _resumed(Toolbox.of(target), request) == [interruption_response(request)]
    assert calls == []


@pytest.mark.asyncio
async def test_rerun_tool_gets_the_same_arguments_and_returns_its_result() -> None:
    # FR-27
    received: list[str] = []

    @tool(interruption="rerun")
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
    # FR-27 - each tool waits for the other one, running them one by one would time out
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    second_finishing = asyncio.Event()

    @tool(interruption="rerun")
    async def first() -> str:
        first_started.set()
        await second_started.wait()
        await second_finishing.wait()  # finish after the last request
        return "first"

    @tool(interruption="rerun")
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
    # FR-27, FR-28
    @tool(handling="output", interruption="rerun")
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
    # FR-27
    @tool(interruption="rerun")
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
    # FR-27
    started = asyncio.Event()
    released: list[str] = []

    @tool(interruption="rerun")
    async def slow() -> str:
        started.set()
        try:
            await asyncio.Event().wait()

        finally:
            released.append("slow")

        return "unreachable"

    @tool(interruption="rerun")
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
    # FR-27 - the request stays unanswered, so the next continuation can run it again
    started = asyncio.Event()
    received: list[_Chunk] = []
    released: list[str] = []

    @tool(interruption="rerun")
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
