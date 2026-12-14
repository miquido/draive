import pytest
from haiway import ctx

from draive import (
    CoroutineTool,
    ModelToolRequest,
    ModelToolResponse,
    Toolbox,
    ToolExecution,
    tool,
)


@tool
async def _inline_tool() -> str:
    return "done"


@tool(execution="task")
async def _task_tool() -> str:
    return "done"


async def _output_of(target: CoroutineTool[[], str]) -> str:
    async with ctx.scope("test"):
        responses = [
            chunk
            async for chunk in Toolbox.of(target).handle(
                (ModelToolRequest.of("r1", tool=target.name, arguments={}),)
            )
            if isinstance(chunk, ModelToolResponse)
        ]

    assert len(responses) == 1
    assert responses[0].status == "success"
    return responses[0].content.to_str()


def test_execution_defaults_to_inline() -> None:
    assert _inline_tool.execution == "inline"


def test_execution_is_set_by_tool() -> None:
    assert _task_tool.execution == "task"


@pytest.mark.asyncio
async def test_toolbox_runs_task_tool_like_inline_tool() -> None:
    assert await _output_of(_task_tool) == await _output_of(_inline_tool) == "done"


@pytest.mark.parametrize(
    ("original", "execution", "expected"),
    [
        (_inline_tool, None, "inline"),
        (_task_tool, None, "task"),
        (_inline_tool, "task", "task"),
        (_task_tool, "inline", "inline"),
    ],
)
def test_updating_execution(
    original: CoroutineTool[[], str],
    execution: ToolExecution | None,
    expected: ToolExecution,
) -> None:
    assert original.updating(execution=execution).execution == expected


def test_updating_other_attributes_keeps_execution() -> None:
    assert _task_tool.updating(description="d").execution == "task"
