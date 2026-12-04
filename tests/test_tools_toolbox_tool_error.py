import logging
from collections.abc import AsyncGenerator, Mapping
from types import SimpleNamespace
from typing import Any

import pytest
from haiway import ctx
from mcp.types import CallToolRequestParams, CallToolResult, TextContent

from draive import ModelToolRequest, ModelToolResponse, Toolbox, ToolError, ToolException, tool
from draive.codex._deadline import Deadline  # pyright: ignore[reportPrivateUsage]
from draive.codex.process import Turn
from draive.codex.runtime import _tool_result  # pyright: ignore[reportPrivateUsage]
from draive.mcp.server import MCPServer
from draive.tools import Tool

_MESSAGE = "unknown project 'Nope'"
_SECRET = "sk-secret-token-0123"


@tool
async def _reporting(value: str) -> str:
    raise ToolError(_MESSAGE)


@tool
async def _reporting_long(value: str) -> str:
    raise ToolError("x" * 700)


@tool
async def _stream_reporting(value: str) -> AsyncGenerator[str]:
    yield "partial"
    raise ToolError(_MESSAGE)


@tool
async def _leaking(value: str) -> str:
    raise RuntimeError(_SECRET)


@tool
async def _wrapping(value: str) -> str:
    try:
        raise RuntimeError(_SECRET)

    except RuntimeError:
        raise ToolError(_MESSAGE)  # noqa: B904


@tool
async def _stream_leaking(value: str) -> AsyncGenerator[str]:
    yield "partial"
    raise RuntimeError(_SECRET)


async def _responses(
    toolbox: Toolbox,
    name: str,
) -> list[ModelToolResponse]:
    async with ctx.scope("test"):
        return [
            chunk
            async for chunk in toolbox.handle(
                (ModelToolRequest.of("r1", tool=name, arguments={"value": "x"}),)
            )
            if isinstance(chunk, ModelToolResponse)
        ]


@pytest.mark.asyncio
async def test_tool_error_message_reaches_the_model(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    (response,) = await _responses(Toolbox.of(_reporting), "_reporting")

    assert response.status == "error"
    assert response.content.to_str() == f"<error>{_MESSAGE}</error>"
    assert _MESSAGE in caplog.text


@pytest.mark.asyncio
async def test_tool_error_raised_while_handling_another_failure_leaks_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    (response,) = await _responses(Toolbox.of(_wrapping), "_wrapping")

    assert response.content.to_str() == f"<error>{_MESSAGE}</error>"
    assert _MESSAGE in caplog.text
    assert _SECRET not in caplog.text


@pytest.mark.asyncio
async def test_tool_error_keeps_the_output_accumulated_before_it() -> None:
    (response,) = await _responses(Toolbox.of(_stream_reporting), "_stream_reporting")

    assert response.status == "error"
    assert response.content.to_str() == f"partial<error>{_MESSAGE}</error>"


@pytest.mark.asyncio
async def test_tool_error_message_is_truncated() -> None:
    (response,) = await _responses(Toolbox.of(_reporting_long), "_reporting_long")

    assert response.content.to_str() == f"<error>{'x' * 500}...</error>"


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [_leaking, _stream_leaking], ids=["coroutine", "generator"])
async def test_arbitrary_failure_is_reported_by_its_type_only(
    failing: Tool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    (response,) = await _responses(Toolbox.of(failing), failing.name)

    assert response.status == "error"
    assert "<error>Tool execution failed with RuntimeError</error>" in response.content.to_str()
    assert _SECRET not in response.content.to_str()
    assert _SECRET not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [_reporting, _stream_reporting], ids=["coroutine", "generator"])
async def test_call_raises_tool_exception_carrying_exactly_the_message(
    failing: Tool,
) -> None:
    with pytest.raises(ToolException) as exc_info:
        async with ctx.scope("test"):
            await Toolbox.of(failing).call(failing.name, {"value": "x"})

    assert str(exc_info.value) == _MESSAGE
    assert exc_info.value.tool == failing.name
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__


def test_tool_error_keeps_message_and_meta() -> None:
    error = ToolError("failed", meta={"key": "value"})

    assert error.message == "failed"
    assert str(error) == "failed"
    assert error.meta.get_str("key") == "value"


@pytest.mark.asyncio
async def test_mcp_server_handler_surfaces_the_tool_error_text() -> None:
    server = MCPServer(name="tools", tools=[_reporting])
    handler: Any = server._tool_handlers(Toolbox.of(_reporting))[1]  # pyright: ignore[reportPrivateUsage]

    async with ctx.scope("test"):
        result: CallToolResult = await handler(
            SimpleNamespace(lifespan_context=()),
            CallToolRequestParams(name="_reporting", arguments={"value": "x"}),
        )

    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == _MESSAGE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing", "expected"),
    [
        (_reporting, _MESSAGE),
        (_leaking, "Tool _leaking call failed with RuntimeError"),
    ],
    ids=["tool_error", "arbitrary"],
)
async def test_codex_tool_bridge_surfaces_reported_failures(
    failing: Tool,
    expected: str,
) -> None:
    request: Any = SimpleNamespace(
        tools=Toolbox.of(failing),
        config=SimpleNamespace(stop_grace=0.1),
    )
    connection: Any = SimpleNamespace(deadline=Deadline.after(5))
    parameters: Mapping[str, Any] = {
        "threadId": "t",
        "turnId": "u",
        "namespace": "draive",
        "tool": failing.name,
        "arguments": {"value": "x"},
    }

    async with ctx.scope("test"):
        result = await _tool_result(request, connection, Turn("t", "u", None), parameters)

    assert result["success"] is False
    assert expected in str(result)
    assert _SECRET not in str(result)
