import asyncio
import logging
import traceback
from collections.abc import AsyncGenerator

import pytest
from haiway import ctx

from draive import ModelToolRequest, Toolbox, ToolException, tool
from draive.tools import ToolArgumentsException

SECRET = "secret-token-value"


@tool
async def _failing(value: str) -> str:
    raise RuntimeError(SECRET)


@tool
async def _stream_failing(value: str) -> AsyncGenerator[str]:
    yield "partial"
    raise RuntimeError(SECRET)


@tool
async def _cancelled(value: str) -> str:
    raise asyncio.CancelledError


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [_failing, _stream_failing], ids=["coroutine", "generator"])
async def test_toolbox_call_redacts_tool_failure(
    failing: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    toolbox = Toolbox.of(failing)  # pyright: ignore[reportArgumentType]
    name: str = next(iter(toolbox.tools))

    with pytest.raises(ToolException) as exc_info:
        async with ctx.scope("test"):
            await toolbox.call(name, {"value": "x"})

    error: ToolException = exc_info.value
    assert not isinstance(error, ToolArgumentsException)
    assert error.tool == name
    assert name in str(error)
    assert "RuntimeError" in str(error)
    assert SECRET not in str(error)
    assert error.__cause__ is None
    assert error.__suppress_context__
    assert SECRET not in "".join(traceback.format_exception(error))
    assert SECRET not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["_failing", "missing"], ids=["failure", "unknown"])
async def test_toolbox_call_hides_exception_handled_by_caller(
    name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    toolbox = Toolbox.of(_failing)
    error: ToolException | None = None
    async with ctx.scope("test"):
        try:
            raise ValueError(f"caller {SECRET}")
        except ValueError:
            try:
                await toolbox.call(name, {"value": "x"})
            except ToolException as exc:
                error = exc

    assert error is not None
    assert error.__cause__ is None
    assert error.__suppress_context__
    assert SECRET not in "".join(traceback.format_exception(error))
    assert SECRET not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [_failing, _stream_failing], ids=["coroutine", "generator"])
async def test_toolbox_handle_does_not_log_tool_failure_details(
    failing: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    toolbox = Toolbox.of(failing)  # pyright: ignore[reportArgumentType]
    name: str = next(iter(toolbox.tools))

    async with ctx.scope("test"):
        chunks = [
            chunk
            async for chunk in toolbox.handle(
                (ModelToolRequest.of("r1", tool=name, arguments={"value": "x"}),)
            )
        ]

    assert chunks
    assert SECRET not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.asyncio
async def test_toolbox_call_keeps_arguments_exception() -> None:
    with pytest.raises(ToolArgumentsException) as exc_info:
        async with ctx.scope("test"):
            await Toolbox.of(_failing).call("_failing", {"value": 42, "extra": "x"})

    assert exc_info.value.tool == "_failing"
    assert "_failing" in str(exc_info.value)


@pytest.mark.asyncio
async def test_toolbox_call_propagates_cancellation() -> None:
    with pytest.raises(asyncio.CancelledError):
        async with ctx.scope("test"):
            await Toolbox.of(_cancelled).call("_cancelled", {"value": "x"})


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [_failing, _stream_failing], ids=["coroutine", "generator"])
async def test_toolbox_call_logs_failure_frames_at_debug(
    failing: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    toolbox = Toolbox.of(failing)  # pyright: ignore[reportArgumentType]
    name: str = next(iter(toolbox.tools))

    with pytest.raises(ToolException):
        async with ctx.scope("test"):
            await toolbox.call(name, {"value": "x"})

    debug = "\n".join(
        record.getMessage() for record in caplog.records if record.levelno == logging.DEBUG
    )
    assert "RuntimeError" in debug
    assert f"in {name}" in debug  # the frame of the failing tool body
    assert __file__.rsplit("/", 1)[-1] in debug
    assert SECRET not in caplog.text


@pytest.mark.asyncio
async def test_toolbox_handle_logs_failure_frames_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    toolbox = Toolbox.of(_failing)
    name: str = next(iter(toolbox.tools))

    async with ctx.scope("test"):
        _ = [
            response
            async for response in toolbox.handle(
                [ModelToolRequest.of("request", tool=name, arguments={"value": "x"})]
            )
        ]

    debug = "\n".join(
        record.getMessage() for record in caplog.records if record.levelno == logging.DEBUG
    )
    assert "RuntimeError" in debug
    assert f"in {name}" in debug
    assert SECRET not in caplog.text
