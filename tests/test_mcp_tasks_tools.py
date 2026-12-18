import asyncio
import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import pytest

from draive.mcp import MCPTasksClient
from draive.mcp.client import MCPClient
from draive.mcp.tasks.types import MCPTaskCreated
from draive.mcp.types import MCPProtocolError
from draive.models import ModelToolRequest, ModelToolResponse
from draive.multimodal import ArtifactContent, MultimodalContent
from draive.tools import Tool, Toolbox, ToolError
from tests.test_mcp_tasks_client import (
    Answer,
    Fail,
    Recorded,
    blocked,
    completed,
    entered,
    failing_after_its_time_limit,
    faked,
    hosting,
    listed,
    task,
)
from tests.test_mcp_tasks_server import failing_task, ok_task

# --- helpers ---


def arguments_of(name: str, task_id: str) -> Mapping[str, str]:
    # the arguments the handle names for each tool
    if name == "mcp_task_status":
        return {"server": "a", "tool": "t", "task_id": task_id}

    return {"server": "a", "task_id": task_id}


def named(tools: Sequence[Tool]) -> Mapping[str, Tool]:
    return {tool.name: tool for tool in tools}


async def loaded(*clients: MCPClient) -> Mapping[str, Tool]:
    return named(await MCPTasksClient.tools(*(MCPTasksClient(client) for client in clients)).load())


async def output(remote: Tool, /, **arguments: str) -> MultimodalContent:
    chunks: list[Any] = [chunk async for chunk in remote.call(**arguments)]
    return MultimodalContent.of(*chunks)


async def failure(remote: Tool, /, **arguments: str) -> str:
    with pytest.raises(ToolError) as raised:
        await output(remote, **arguments)

    return raised.value.message


@asynccontextmanager
async def two_faked(
    scripts: Mapping[str, Sequence[Answer]],
) -> AsyncGenerator[tuple[Recorded, Recorded, Mapping[str, Tool]]]:
    # clients a and b, each on its own fake server with the same scripts
    async with AsyncExitStack() as stack:
        url_a, recorded_a = await stack.enter_async_context(faked(scripts))
        url_b, recorded_b = await stack.enter_async_context(faked(scripts))
        client_a = await stack.enter_async_context(entered(url_a, "a"))
        client_b = await stack.enter_async_context(entered(url_b, "b"))
        yield recorded_a, recorded_b, await loaded(client_a, client_b)


# --- FR-44: the tools provider ---


@pytest.mark.asyncio
async def test_provider_loads_the_status_and_cancel_tools() -> None:
    async with two_faked({}) as (_, _, tools):
        pass

    assert set(tools) == {"mcp_task_status", "mcp_task_cancel"}
    for name, parameters in (
        ("mcp_task_status", ("server", "tool", "task_id")),
        ("mcp_task_cancel", ("server", "task_id")),
    ):
        specification = tools[name].parameters
        assert specification is not None
        properties: Mapping[str, Any] = specification["properties"]
        assert set(properties) == set(parameters)
        assert set(specification.get("required", ())) == set(parameters)
        assert all(properties[parameter]["type"] == "string" for parameter in parameters)


@pytest.mark.parametrize("identifiers", [(), ("a", "a")], ids=["no-client", "duplicate"])
def test_provider_refuses_no_client_and_duplicate_identifiers(
    identifiers: Sequence[str],
) -> None:
    clients = [
        MCPTasksClient(
            MCPClient.streamable_http(
                identifier,
                url="http://127.0.0.1:9/mcp",
                extensions=(MCPTasksClient,),
            )
        )
        for identifier in identifiers
    ]
    with pytest.raises(ValueError):
        MCPTasksClient.tools(*clients)


# --- FR-42: working tasks ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, "Task is working."),
        ({"statusMessage": "Indexing"}, "Task is working (Indexing)."),
        ({"pollIntervalMs": 2000}, "Task is working. Check again in 2000 ms."),
        (
            {"statusMessage": "Indexing", "pollIntervalMs": 2000},
            "Task is working (Indexing). Check again in 2000 ms.",
        ),
    ],
)
async def test_status_of_a_working_task(extra: Mapping[str, Any], expected: str) -> None:
    async with faked({"tasks/get": [task("working", **extra)]}) as (url, recorded):
        async with entered(url, "a") as client:
            status = (await loaded(client))["mcp_task_status"]
            text = (await output(status, server="a", tool="t", task_id="T")).to_str()

    assert text == expected
    assert recorded.sent("tasks/get") == [{"taskId": "T"}]


@pytest.mark.asyncio
async def test_status_of_a_working_task_of_a_real_server() -> None:
    release = asyncio.Event()
    async with hosting(blocked(release), poll_interval=2.0) as (url, _, _):
        async with entered(url, "a") as client:
            created = await MCPTasksClient(client).start("blocked", {})
            assert isinstance(created, MCPTaskCreated)
            status = (await loaded(client))["mcp_task_status"]
            text = (
                await output(status, server="a", tool="blocked", task_id=created.task_id)
            ).to_str()

        release.set()

    assert text == "Task is working. Check again in 2000 ms."


# --- FR-32: completed tasks ---


@pytest.mark.asyncio
async def test_status_of_a_completed_task_returns_its_output() -> None:
    async with hosting(ok_task) as (url, _, _):
        async with entered(url, "a") as client:
            created = await MCPTasksClient(client).start("ok_task", {})
            assert isinstance(created, MCPTaskCreated)
            await MCPTasksClient(client).wait(created.task_id, "ok_task", timeout=5)
            status = (await loaded(client))["mcp_task_status"]
            text = (
                await output(status, server="a", tool="ok_task", task_id=created.task_id)
            ).to_str()

    assert text == "ok"


@pytest.mark.asyncio
async def test_status_of_an_error_result_raises_the_tool_error() -> None:
    async with hosting(failing_task) as (url, _, _):
        async with entered(url, "a") as client:
            tasks = MCPTasksClient(client)
            created = await tasks.start("failing_task", {})
            assert isinstance(created, MCPTaskCreated)
            with pytest.raises(ToolError):
                await tasks.wait(created.task_id, "failing_task", timeout=5)

            status = (await loaded(client))["mcp_task_status"]
            message = await failure(
                status, server="a", tool="failing_task", task_id=created.task_id
            )

    assert message == "Remote tool failing_task failed: bad"


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [{}, {"a": 1}], ids=["schema-violating", "conforming"])
async def test_status_converts_structured_content_without_checking_the_output_schema(
    structured: Mapping[str, Any],
) -> None:
    result: Mapping[str, Any] = {
        "content": [],
        "structuredContent": structured,
        "isError": False,
    }
    scripts: Mapping[str, Sequence[Answer]] = {
        "tools/list": [
            listed("t", output_schema={"type": "object", "required": ["a"]}),
        ],
        "tasks/get": [task("completed", result=result)],
    }
    async with faked(scripts) as (url, _):
        async with entered(url, "a") as client:
            await client.tools_fetch()  # t listed with its outputSchema
            status = (await loaded(client))["mcp_task_status"]
            content = await output(status, server="a", tool="t", task_id="T")

    [artifact] = content.parts
    assert isinstance(artifact, ArtifactContent)
    assert artifact.category == "t"


# --- FR-33, FR-34, FR-66: failed, cancelled and input-required tasks ---


@pytest.mark.asyncio
async def test_status_of_a_failed_task_names_its_error_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, _, _):
        async with entered(url, "a") as client:
            tasks = MCPTasksClient(client)
            created = await failing_after_its_time_limit(tasks, monkeypatch)
            with pytest.raises(MCPProtocolError):
                await tasks.wait(created.task_id, "blocked", timeout=5)

            status = (await loaded(client))["mcp_task_status"]
            message = await failure(status, server="a", tool="blocked", task_id=created.task_id)

    assert message == "Remote task failed with error -32603"


@pytest.mark.asyncio
async def test_status_of_a_cancelled_task() -> None:
    release = asyncio.Event()
    async with hosting(blocked(release)) as (url, _, _):
        async with entered(url, "a") as client:
            tasks = MCPTasksClient(client)
            created = await tasks.start("blocked", {})
            assert isinstance(created, MCPTaskCreated)
            await tasks.cancel(created.task_id)
            status = (await loaded(client))["mcp_task_status"]
            message = await failure(status, server="a", tool="blocked", task_id=created.task_id)

        release.set()

    assert message == "Remote task was cancelled"


@pytest.mark.asyncio
async def test_status_of_an_input_required_task_sends_nothing_further() -> None:
    answer = task("input_required", inputRequests={"r": {"method": "elicitation/create"}})
    async with faked({"tasks/get": [answer]}) as (url, recorded):
        async with entered(url, "a") as client:
            status = (await loaded(client))["mcp_task_status"]
            message = await failure(status, server="a", tool="t", task_id="T")

    assert message == "Remote task is waiting for input this client cannot provide"
    assert recorded.methods() == ["server/discover", "tasks/get"]


# --- FR-47: failures of the tools ---


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["mcp_task_status", "mcp_task_cancel"])
async def test_tools_refuse_an_unknown_server_sending_nothing(name: str) -> None:
    async with two_faked({"tasks/get": [completed()], "tasks/cancel": [{}]}) as (
        recorded_a,
        recorded_b,
        tools,
    ):
        message = await failure(tools[name], **{**arguments_of(name, "T"), "server": "z"})

    assert message == "Unknown MCP server: z"
    assert recorded_a.methods() == recorded_b.methods() == ["server/discover"]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["mcp_task_status", "mcp_task_cancel"])
async def test_tools_escape_the_unknown_server_they_report(name: str) -> None:
    async with two_faked({"tasks/get": [completed()], "tasks/cancel": [{}]}) as (_, _, tools):
        message = await failure(tools[name], **{**arguments_of(name, "T"), "server": "z\nforged"})

    assert message == "Unknown MCP server: z\\nforged"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["mcp_task_status", "mcp_task_cancel"])
async def test_tools_report_an_unknown_task(name: str) -> None:
    async with hosting(ok_task) as (url, _, _):
        async with entered(url, "a") as client:
            tools = await loaded(client)
            message = await failure(tools[name], **arguments_of(name, "T" * 64))

    assert message == "Task is unknown or expired on MCP server a"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["mcp_task_status", "mcp_task_cancel"])
async def test_tools_let_other_failures_propagate(name: str) -> None:
    async with faked({"tasks/get": [Fail(-32603)], "tasks/cancel": [Fail(-32603)]}) as (url, _):
        async with entered(url, "a") as client:
            remote = (await loaded(client))[name]
            with pytest.raises(MCPProtocolError) as raised:
                await output(remote, **arguments_of(name, "T"))

    assert raised.value.code == -32603


# --- FR-43: the cancel tool ---


@pytest.mark.asyncio
async def test_cancel_tool_cancels_through_the_named_server_only() -> None:
    async with two_faked({"tasks/cancel": [{}]}) as (recorded_a, recorded_b, tools):
        text = (await output(tools["mcp_task_cancel"], server="a", task_id="T")).to_str()

    assert text == "Cancellation requested."
    assert recorded_a.sent("tasks/cancel") == [{"taskId": "T"}]
    assert recorded_b.methods() == ["server/discover"]


# --- FR-41: no task ID in logs and tool errors ---


@pytest.mark.asyncio
async def test_status_failures_through_a_toolbox_hold_no_task_id(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    release = asyncio.Event()
    responses: list[ModelToolResponse] = []
    task_ids: list[str] = ["T" * 64]
    async with hosting(blocked(release)) as (url, _, _):
        async with entered(url, "a") as client:
            tasks = MCPTasksClient(client)
            cancelled = await tasks.start("blocked", {})
            assert isinstance(cancelled, MCPTaskCreated)
            await tasks.cancel(cancelled.task_id)
            failed = await failing_after_its_time_limit(tasks, monkeypatch)
            with pytest.raises(MCPProtocolError):
                await tasks.wait(failed.task_id, "blocked", timeout=5)

            task_ids.extend((cancelled.task_id, failed.task_id))
            toolbox = Toolbox.of(await MCPTasksClient.tools(tasks).load())
            for index, task_id in enumerate(task_ids):
                responses.extend(
                    [
                        response
                        async for response in toolbox.response_stream(
                            ModelToolRequest.of(
                                f"call-{index}",
                                tool="mcp_task_status",
                                arguments={"server": "a", "tool": "blocked", "task_id": task_id},
                            )
                        )
                        if isinstance(response, ModelToolResponse)
                    ]
                )

        release.set()

    assert [response.status for response in responses] == ["error", "error", "error"]
    assert [response.content.to_str() for response in responses] == [
        "<error>Task is unknown or expired on MCP server a</error>",
        "<error>Remote task was cancelled</error>",
        "<error>Remote task failed with error -32603</error>",
    ]
    assert all(task_id not in caplog.text for task_id in task_ids)


# --- FR-45: tasks and the model ---


@pytest.mark.asyncio
async def test_model_gets_the_handle_and_reads_the_result_with_the_status_tool() -> None:
    async with hosting(ok_task) as (url, _, _):
        async with entered(url, "srv") as client:
            tasks = MCPTasksClient(client)
            toolbox = Toolbox.of(
                [*await client.tools_fetch(), *await MCPTasksClient.tools(tasks).load()]
            )
            [handle] = [
                response
                async for response in toolbox.response_stream(
                    ModelToolRequest.of("call-1", tool="ok_task", arguments={})
                )
                if isinstance(response, ModelToolResponse)
            ]
            task_id: str = handle.content.to_str().split(" ")[1]
            await tasks.wait(task_id, "ok_task", timeout=5)
            [status] = [
                response
                async for response in toolbox.response_stream(
                    ModelToolRequest.of(
                        "call-2",
                        tool="mcp_task_status",
                        arguments={"server": "srv", "tool": "ok_task", "task_id": task_id},
                    )
                )
                if isinstance(response, ModelToolResponse)
            ]

    assert handle.status == "success"
    assert handle.content.to_str().startswith(f"Task {task_id} of tool ok_task on MCP server srv")
    assert status.status == "success"
    assert status.content.to_str() == "ok"
