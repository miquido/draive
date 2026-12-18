import asyncio
import base64
import json
import socket
import sys
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from haiway import InMemoryJobsStore, Jobs, JobsMissing, JobsStore, Pagination, State, ctx

import draive.mcp.http
from draive import ToolError, tool
from draive.claude import ClaudeCodeUnavailable
from draive.claude._bridge import _ClaudeCodeBridgePrincipal
from draive.claude.tools import (
    TOOLS_SERVER_KEY,
    TOOLS_SERVER_RULE,
    ClaudeCodeToolsBridge,
)
from draive.mcp.client import MCPClient
from draive.mcp.server import MCPServer
from draive.mcp.tasks.client import MCPTasksClient
from draive.mcp.tasks.server import _task_run  # pyright: ignore[reportPrivateUsage]
from draive.mcp.tasks.types import MCPServerTasks, MCPTaskCreated
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_PROTOCOL_VERSION,
    MCPHTTPError,
    MCPProtocolError,
)
from draive.resources import ResourceContent
from draive.skills import Skill
from draive.tools import Tool, Toolbox
from tests._mcp_http import HTTPResult, request
from tests.test_mcp_tasks_job import Recorder
from tests.test_mcp_tasks_server import (
    argument_of,
    create,
    hosted,
    post,
    result_of,
    server_name,
    tasks_server,
)


class _Marker(State):
    value: str


@tool(description="Read the marker of the agent.")
async def read_marker() -> str:
    return ctx.state(_Marker).value


@tool(description="Read the principal of the call.")
async def read_principal() -> str:
    principal = ctx.state(_ClaudeCodeBridgePrincipal)
    assert _ClaudeCodeBridgePrincipal.from_json(principal.to_json()) == principal
    return principal.to_json()


@tool(description="Read the marker of the agent in a task.", execution="task")
async def read_marker_task() -> str:
    ctx.log_info("read_marker_task was called")
    return ctx.state(_Marker).value


@tool(description="Read the principal of the call in a task.", execution="task")
async def read_principal_task() -> str:
    return ctx.state(_ClaudeCodeBridgePrincipal).to_json()


@tool(description="Always fails.")
async def exploding() -> str:
    raise RuntimeError("tool exploded")


@tool(description="Reports a failure to the model.")
async def reporting() -> str:
    raise ToolError("unknown project 'Nope'")


@tool(description="Returns the result to the user.", handling="output")
async def outputting() -> str:
    return "output"


def test_server_constants() -> None:
    assert TOOLS_SERVER_KEY == "draive"
    assert TOOLS_SERVER_RULE == "mcp__draive"


def test_verify_accepts_response_tools() -> None:
    ClaudeCodeToolsBridge.verify(Toolbox.of(read_marker, exploding))


def test_verify_refuses_output_handling() -> None:
    with pytest.raises(ValueError, match="response"):
        ClaudeCodeToolsBridge.verify(Toolbox.of(read_marker, outputting))


@pytest.mark.parametrize(
    "name",
    (
        "a" * 116,  # with mcp__draive__ over 128 characters
        "with space",
        "dotted.name",
        "zażółć",
    ),
)
def test_verify_refuses_unsupported_names(name: str) -> None:
    with pytest.raises(ValueError, match="Tool name"):
        ClaudeCodeToolsBridge.verify(Toolbox.of(read_marker.updating(name=name)))


def test_verify_accepts_the_longest_name() -> None:
    ClaudeCodeToolsBridge.verify(Toolbox.of(read_marker.updating(name="a" * 115)))


def _url(bridge: ClaudeCodeToolsBridge) -> str:
    url = bridge.mcp_server["url"]
    assert isinstance(url, str)
    return url


def _authorization(bridge: ClaudeCodeToolsBridge) -> str:
    headers = bridge.mcp_server["headers"]
    assert isinstance(headers, Mapping)
    authorization = headers["Authorization"]
    assert isinstance(authorization, str)
    return authorization


def _token(bridge: ClaudeCodeToolsBridge) -> str:
    return _authorization(bridge).removeprefix("Bearer ")


def _port(bridge: ClaudeCodeToolsBridge) -> int:
    return int(_url(bridge).removeprefix("http://127.0.0.1:").removesuffix("/mcp"))


def _client(bridge: ClaudeCodeToolsBridge, *, authorized: bool = True) -> MCPClient:
    return MCPClient.streamable_http(
        url=_url(bridge),
        headers={"Authorization": _authorization(bridge)} if authorized else {},
        request_timeout=30,
    )


def _declaring(bridge: ClaudeCodeToolsBridge) -> MCPClient:
    return MCPClient.streamable_http(
        url=_url(bridge),
        headers={"Authorization": _authorization(bridge)},
        request_timeout=30,
        extensions=(MCPTasksClient,),
    )


async def _post(
    url: str,
    method: str,
    *,
    authorization: str | None,
    params: Mapping[str, Any] | None = None,
    name: str | None = None,
) -> HTTPResult:
    headers: list[tuple[str, str]] = [
        ("Content-Type", "application/json"),
        ("Accept", "application/json, text/event-stream"),
        ("MCP-Protocol-Version", "2026-07-28"),
        ("Mcp-Method", method),
    ]
    if authorization is not None:
        headers.append(("Authorization", authorization))

    if name is not None:
        headers.append(("Mcp-Name", name))

    return await request(
        "POST",
        url,
        headers=headers,
        body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {
                **(params or {}),
                "_meta": {
                    MCP_META_PROTOCOL_VERSION: "2026-07-28",
                    MCP_META_CLIENT_CAPABILITIES: {},
                },
            },
        },
    )


async def _refused(host: str, port: int) -> bool:
    try:
        _, writer = await asyncio.open_connection(host, port)

    # a listener closing during the handshake resets it instead of refusing
    except ConnectionRefusedError, ConnectionResetError:
        return True

    writer.close()
    return False


@pytest.mark.asyncio
async def test_tools_are_served_within_the_context_of_the_scope() -> None:
    async with ctx.scope("test", _Marker(value="from the agent")):
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(read_marker, read_principal, exploding, reporting), grace=1.0
        ) as bridge:
            client = _client(bridge)
            async with client:
                tools = Toolbox.of(await client.tools_fetch())
                assert set(tools.tools) == {
                    "read_marker",
                    "read_principal",
                    "exploding",
                    "reporting",
                }

                results = await asyncio.gather(
                    *(tools.call("read_marker", arguments={}) for _ in range(3))
                )
                assert all(result.to_str() == "from the agent" for result in results)

                principal = await tools.call("read_principal", arguments={})
                assert principal.to_str() == "{}"

                # a failing tool does not break the server, its message stays inside
                with pytest.raises(Exception) as redacted:
                    await tools.call("exploding", arguments={})

                assert "RuntimeError" in str(redacted.value)
                assert "tool exploded" not in str(redacted.value)

                # a failure reported by the tool reaches the model as it is
                with pytest.raises(Exception) as reported:
                    await tools.call("reporting", arguments={})

                assert "unknown project 'Nope'" in str(reported.value)

                again = await tools.call("read_marker", arguments={})
                assert again.to_str() == "from the agent"


@pytest.mark.asyncio
async def test_the_entry_is_an_http_server_on_loopback_with_a_bearer_token() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            assert set(bridge.mcp_server) == {"type", "url", "headers"}
            assert bridge.mcp_server["type"] == "http"
            assert _url(bridge).startswith("http://127.0.0.1:")
            assert _url(bridge).endswith("/mcp")
            assert _port(bridge) > 0
            assert _authorization(bridge).startswith("Bearer ")
            # 32 octets, base64url without padding
            token = _token(bridge)
            assert "=" not in token
            assert len(base64.urlsafe_b64decode(token + "=")) == 32
            # bound to the IPv4 loopback only
            assert await _refused("::1", _port(bridge))


@pytest.mark.asyncio
async def test_two_runs_get_different_tokens() -> None:
    async with ctx.scope("test"):
        async with (
            ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as first,
            ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as second,
        ):
            assert _token(first) != _token(second)
            assert _port(first) != _port(second)


_calls: list[str] = []


@tool(description="Records that it ran.")
async def recording() -> str:
    _calls.append("ran")
    return "ran"


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "Basic x", "Bearer"])
async def test_requests_without_the_token_are_refused(authorization: str | None) -> None:
    _calls.clear()
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(recording), grace=1.0) as bridge:
            result = await _post(
                _url(bridge),
                "tools/call",
                authorization=authorization,
                params={"name": "recording", "arguments": {}},
                name="recording",
            )

    assert result.status == 401
    assert result.headers.get("www-authenticate") == "Bearer"
    assert not _calls


@pytest.mark.asyncio
async def test_skills_are_served_without_tools() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(),
            skills=[Skill.of("notes", description="Notes.", instructions="Use the notes.")],
            grace=1.0,
        ) as bridge:
            discovered = await _post(
                _url(bridge), "server/discover", authorization=_authorization(bridge)
            )

    assert discovered.status == 200
    assert isinstance(discovered.json, Mapping)
    capabilities = discovered.json["result"]["capabilities"]
    assert "io.modelcontextprotocol/skills" in capabilities["extensions"]


@pytest.mark.asyncio
async def test_the_bridge_declares_the_tasks_extension() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker_task), grace=1.0) as bridge:
            discovered = await _post(
                _url(bridge), "server/discover", authorization=_authorization(bridge)
            )

    assert discovered.status == 200
    assert isinstance(discovered.json, Mapping)
    capabilities = discovered.json["result"]["capabilities"]
    assert "io.modelcontextprotocol/tasks" in capabilities["extensions"]


@pytest.mark.asyncio
async def test_task_tools_run_as_tasks_within_the_context_of_the_agent() -> None:
    recorder = Recorder()
    async with ctx.scope(
        "test", _Marker(value="from the agent"), observability=recorder.observability()
    ):
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(read_marker_task, read_principal_task), grace=1.0
        ) as bridge:
            client = _declaring(bridge)
            async with client:
                tasks = MCPTasksClient(client)
                marker = await tasks.start("read_marker_task", {})
                principal = await tasks.start("read_principal_task", {})
                assert isinstance(marker, MCPTaskCreated)
                assert isinstance(principal, MCPTaskCreated)
                marked = await tasks.wait(marker.task_id, "read_marker_task", timeout=30)
                assert marked.to_str() == "from the agent"
                read = await tasks.wait(principal.task_id, "read_principal_task", timeout=30)
                assert read.to_str() == "{}"

    # the task run records through the observability of the agent (TDS-003 FR-56)
    assert "read_marker_task was called" in recorder.logs


@tool(description="Check whether the task of the call was cancelled.")
async def checking_cancellation() -> str:
    return str(await MCPServerTasks.cancel_requested())


@pytest.mark.asyncio
async def test_a_call_through_the_bridge_of_a_task_run_is_outside_that_run() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    answers: list[str] = []

    @tool(execution="task")
    async def running_an_agent() -> str:
        # an agent run by a task tool calls back through its bridge, in the context of the run
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(checking_cancellation), grace=1.0
        ) as bridge:
            started.set()
            await cancelled.wait()
            answers.append(str(await MCPServerTasks.cancel_requested()))
            client = _client(bridge)
            async with client:
                tools = Toolbox.of(await client.tools_fetch())
                answers.append((await tools.call("checking_cancellation", arguments={})).to_str())

        return "done"

    async with hosted(
        tasks_server(server_name(), running_an_agent), store=InMemoryJobsStore()
    ) as url:
        created = await create(url, "running_an_agent")
        await asyncio.wait_for(started.wait(), 10)
        result_of(await post(url, "tasks/cancel", {"taskId": created["taskId"]}))
        cancelled.set()
        async with asyncio.timeout(10):
            while len(answers) < 2:
                await asyncio.sleep(0.01)

    # the run sees its cancellation, the call it serves on the bridge does not
    assert answers == ["True", "False"]


async def _jobs_listed() -> str:
    try:
        page = await Jobs.query(pagination=Pagination.of(limit=100))

    except JobsMissing:
        return "no jobs runtime"

    return json.dumps(sorted(str(summary.identifier) for summary in page.items))


@tool(description="List the jobs of the jobs runtime the tool sees.")
async def listing_jobs() -> str:
    return await _jobs_listed()


@tool(description="List the jobs of the jobs runtime the tool sees, in a task.", execution="task")
async def listing_jobs_task() -> str:
    return await _jobs_listed()


@pytest.mark.asyncio
async def test_tools_see_the_jobs_runtime_of_the_agent_in_calls_and_tasks() -> None:
    async with ctx.scope("test"), Jobs.scope(store=InMemoryJobsStore(), concurrency_limit=0):
        # a job of the agent's runtime, never claimed by this spawn-only one
        job = await Jobs.spawn(_task_run, argument_of(server_name()))
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(listing_jobs, listing_jobs_task), grace=1.0
        ) as bridge:
            client = _declaring(bridge)
            async with client:
                called = await Toolbox.of(await client.tools_fetch()).call(
                    "listing_jobs", arguments={}
                )
                tasks = MCPTasksClient(client)
                created = await tasks.start("listing_jobs_task", {})
                assert isinstance(created, MCPTaskCreated)  # the task of the bridge's runtime
                run = await tasks.wait(created.task_id, "listing_jobs_task", timeout=30)

    assert json.loads(called.to_str()) == [str(job.identifier)]
    assert json.loads(run.to_str()) == [str(job.identifier)]


@pytest.mark.asyncio
async def test_a_task_of_an_agent_with_jobs_runtime_is_cancelled_on_the_bridge() -> None:
    started = asyncio.Event()
    seen = asyncio.Event()

    @tool(execution="task")
    async def awaiting_cancellation() -> str:
        started.set()
        while not await MCPServerTasks.cancel_requested():
            await asyncio.sleep(0.01)

        seen.set()
        return "cancelled"

    async with ctx.scope("test"), Jobs.scope(store=InMemoryJobsStore(), concurrency_limit=0):
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(awaiting_cancellation), grace=1.0
        ) as bridge:
            client = _declaring(bridge)
            async with client:
                tasks = MCPTasksClient(client)
                created = await tasks.start("awaiting_cancellation", {})
                assert isinstance(created, MCPTaskCreated)
                await asyncio.wait_for(started.wait(), 10)
                # cancelled in the bridge's runtime, which holds the task, not the agent's
                await tasks.cancel(created.task_id)
                await asyncio.wait_for(seen.wait(), 10)


@pytest.mark.asyncio
async def test_tools_of_an_agent_without_jobs_runtime_see_none() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(listing_jobs), grace=1.0) as bridge:
            client = _client(bridge)
            async with client:
                called = await Toolbox.of(await client.tools_fetch()).call(
                    "listing_jobs", arguments={}
                )

    assert called.to_str() == "no jobs runtime"


@pytest.mark.asyncio
async def test_a_task_of_one_run_is_unknown_to_another() -> None:
    async with ctx.scope("test", _Marker(value="from the agent")):
        async with (
            ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker_task), grace=1.0) as first,
            ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker_task), grace=1.0) as second,
        ):
            first_client = _declaring(first)
            second_client = _declaring(second)
            async with first_client, second_client:
                created = await MCPTasksClient(first_client).start("read_marker_task", {})
                assert isinstance(created, MCPTaskCreated)
                with pytest.raises(MCPProtocolError) as unknown:
                    await MCPTasksClient(second_client).get(created.task_id)

    assert unknown.value.code == -32602


@pytest.mark.asyncio
async def test_a_skill_failing_to_prepare_fails_the_start_with_unavailable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "broken"
    root.mkdir()
    (root / "SKILL.md").write_bytes(
        b"---\nname: broken\ndescription: Broken.\nx: !!binary aGk=\n---\nBody.\n"
    )
    async with ctx.scope("test"):
        skill = await Skill.from_directory(root)
        with pytest.raises(ClaudeCodeUnavailable) as failed:
            async with ClaudeCodeToolsBridge.serve(Toolbox.of(), skills=[skill], grace=1.0):
                pytest.fail("served without prepared skills")

    assert isinstance(failed.value.__cause__, ValueError)


@pytest.mark.asyncio
async def test_a_client_without_the_token_fails_with_401() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            with pytest.raises(MCPHTTPError) as refused:
                async with _client(bridge, authorized=False):
                    pass

            assert refused.value.status == 401


@pytest.mark.asyncio
async def test_only_the_path_of_the_endpoint_is_served() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            url = _url(bridge)
            discovered = await _post(url, "server/discover", authorization=_authorization(bridge))
            assert discovered.status == 200
            assert isinstance(discovered.json, Mapping)
            assert "result" in discovered.json

            for other in (url + "/", url.removesuffix("/mcp") + "/other"):
                missing = await _post(
                    other, "server/discover", authorization=_authorization(bridge)
                )
                assert missing.status == 404
                assert missing.headers.get("location") is None


async def _stalled(
    port: int,
    *,
    authorization: str | None,
    length: int,
    sent: bytes,
    path: str = "/mcp",
) -> tuple[int, str, asyncio.StreamReader, asyncio.StreamWriter]:
    # a request whose body stops after its first part, returned once answered
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    head: str = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        "Content-Type: application/json\r\n"
        "MCP-Protocol-Version: 2026-07-28\r\n"
        "Mcp-Method: tools/list\r\n"
        f"Content-Length: {length}\r\n"
    )
    if authorization is not None:
        head += f"Authorization: {authorization}\r\n"

    writer.write(f"{head}\r\n".encode() + sent)
    await writer.drain()
    async with asyncio.timeout(5):
        response: bytes = await reader.readuntil(b"\r\n\r\n")

    status_line, _, headers = response.decode("latin-1").partition("\r\n")
    return int(status_line.split(" ")[1]), headers.lower(), reader, writer


async def _answered(
    port: int,
    *,
    authorization: str,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    # a complete request answered in full, its connection kept alive
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    body: bytes = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "server/discover",
            "params": {
                "_meta": {
                    MCP_META_PROTOCOL_VERSION: "2026-07-28",
                    MCP_META_CLIENT_CAPABILITIES: {},
                },
            },
        }
    ).encode()
    writer.write(
        (
            "POST /mcp HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\n"
            "Accept: application/json, text/event-stream\r\n"
            "MCP-Protocol-Version: 2026-07-28\r\n"
            "Mcp-Method: server/discover\r\n"
            f"Authorization: {authorization}\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode()
        + body
    )
    await writer.drain()
    async with asyncio.timeout(5):
        response: bytes = await reader.readuntil(b"\r\n\r\n")
        head: str = response.decode("latin-1").lower()
        assert head.startswith("http/1.1 200 ")
        assert "connection: close" not in head
        length: str = head.partition("content-length: ")[2].partition("\r\n")[0]
        await reader.readexactly(int(length))

    return reader, writer


async def _trickling(
    writer: asyncio.StreamWriter,
    data: bytes,
    *,
    interval: float,
) -> None:
    # the data a part at a time, for as long as the connection lasts
    try:
        while not writer.is_closing():
            writer.write(data)
            await writer.drain()
            await asyncio.sleep(interval)

    except ConnectionError:
        pass


async def _closed(
    reader: asyncio.StreamReader,
    *,
    timeout: float = 5.0,
) -> None:
    # the server ends the connection with its end or a reset, raises TimeoutError otherwise
    async with asyncio.timeout(timeout):
        try:
            while await reader.read(65_536):
                pass

        except ConnectionResetError:
            pass


@pytest.mark.asyncio
async def test_stalled_requests_without_the_token_are_refused_unread_and_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads: list[int] = []
    reading = draive.mcp.http._body

    async def recording(receive: Any, /, *, limit: int) -> Any:
        reads.append(limit)
        return await reading(receive, limit=limit)

    monkeypatch.setattr(draive.mcp.http, "_body", recording)
    writers: list[asyncio.StreamWriter] = []
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            try:
                refused: list[tuple[int, str]] = []
                for index in range(40):
                    status, headers, reader, writer = await _stalled(
                        _port(bridge),
                        authorization=None if index % 2 else "Bearer wrong",
                        length=8 * 1024 * 1024,
                        sent=b" " * 65_536,
                    )
                    writers.append(writer)
                    refused.append((status, headers))
                    # the server ends the connection, while the client keeps its end open
                    await _closed(reader)

                unread: list[int] = list(reads)
                discovered = await _post(
                    _url(bridge), "server/discover", authorization=_authorization(bridge)
                )

            finally:
                for writer in writers:
                    writer.transport.abort()

    assert all(status == 401 for status, _ in refused)
    assert all("www-authenticate: bearer\r\n" in headers for _, headers in refused)
    assert all("connection: close\r\n" in headers for _, headers in refused)
    assert unread == []  # no body was read
    assert discovered.status == 200


@pytest.mark.asyncio
async def test_a_websocket_upgrade_is_not_accepted() -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            reader, writer = await asyncio.open_connection("127.0.0.1", _port(bridge))
            try:
                writer.write(
                    (
                        "GET /mcp HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{_port(bridge)}\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                        "Sec-WebSocket-Version: 13\r\n\r\n"
                    ).encode()
                )
                await writer.drain()
                status_line: bytes = await asyncio.wait_for(reader.readline(), 5)

            finally:
                writer.close()

    # handled as the plain request it is, never handed to a protocol outside the limits
    assert status_line.startswith(b"HTTP/1.1 405 "), status_line


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "authorization", "expected"),
    [("/mcp", None, 401), ("/mcp", "Bearer wrong", 401), ("/other", None, 404)],
)
async def test_an_answer_leaving_the_body_unread_closes_the_connection(
    path: str,
    authorization: str | None,
    expected: int,
) -> None:
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            status, headers, reader, writer = await _stalled(
                _port(bridge),
                authorization=authorization,
                length=8 * 1024 * 1024,
                sent=b" " * 1024,
                path=path,
            )
            # the client goes on sending the body nobody reads
            sending = asyncio.create_task(_trickling(writer, b" " * 1024, interval=0.01))
            try:
                await _closed(reader)

            finally:
                sending.cancel()
                writer.transport.abort()

    assert status == expected
    assert "connection: close\r\n" in headers


@pytest.mark.asyncio
async def test_idle_connections_never_refuse_a_tool_call_and_are_closed_in_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude._bridge._HEADER_DEADLINE", 1.0)
    idle: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []
    trickled: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []
    sending: list[asyncio.Task[None]] = []
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_principal), grace=1.0) as bridge:
            try:
                for _ in range(80):  # sending nothing
                    idle.append(await asyncio.open_connection("127.0.0.1", _port(bridge)))

                for _ in range(4):  # sending headers a byte at a time
                    reader, writer = await asyncio.open_connection("127.0.0.1", _port(bridge))
                    writer.write(b"POST /mcp HTTP/1.1\r\nx-trickle: ")
                    trickled.append((reader, writer))
                    sending.append(asyncio.create_task(_trickling(writer, b"a", interval=0.05)))

                # nothing they hold refuses the run's own calls
                called = await _post(
                    _url(bridge),
                    "tools/call",
                    authorization=_authorization(bridge),
                    params={"name": "read_principal", "arguments": {}},
                    name="read_principal",
                )
                for reader, _ in (*idle, *trickled):
                    await _closed(reader)

                served = await _post(
                    _url(bridge), "server/discover", authorization=_authorization(bridge)
                )

            finally:
                for task in sending:
                    task.cancel()

                for _, writer in (*idle, *trickled):
                    writer.transport.abort()

    assert called.status == 200
    assert isinstance(called.json, Mapping)
    assert called.json["result"].get("isError") is not True
    assert served.status == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("trickled", [False, True])
async def test_a_kept_alive_connection_waits_for_its_next_request_until_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    trickled: bool,
) -> None:
    monkeypatch.setattr("draive.claude._bridge._HEADER_DEADLINE", 0.5)
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            reader, writer = await _answered(_port(bridge), authorization=_authorization(bridge))
            sending: asyncio.Task[None] | None = None
            if trickled:
                writer.write(b"POST /mcp HTTP/1.1\r\nx-trickle: ")
                sending = asyncio.create_task(_trickling(writer, b"a", interval=0.05))

            try:  # well before the keep-alive timeout of uvicorn, 5 s
                await _closed(reader, timeout=3.0)

            finally:
                if sending is not None:
                    sending.cancel()

                writer.transport.abort()


@pytest.mark.asyncio
async def test_a_body_unfinished_by_its_deadline_is_answered_with_408(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude._bridge._BODY_DEADLINE", 0.2)
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            started = time.monotonic()
            status, headers, _, writer = await _stalled(
                _port(bridge), authorization=_authorization(bridge), length=1000, sent=b'{"json'
            )
            elapsed = time.monotonic() - started
            writer.transport.abort()

    assert status == 408
    assert "connection: close\r\n" in headers
    assert elapsed >= 0.2


@tool(description="Outlasts the deadlines of the headers and the body.")
async def lasting() -> str:
    await asyncio.sleep(0.3)
    return "lasted"


@pytest.mark.asyncio
async def test_a_call_outlasting_the_deadlines_of_the_request_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("draive.claude._bridge._HEADER_DEADLINE", 0.1)
    monkeypatch.setattr("draive.claude._bridge._BODY_DEADLINE", 0.1)
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(lasting), grace=1.0) as bridge:
            result = await _post(
                _url(bridge),
                "tools/call",
                authorization=_authorization(bridge),
                params={"name": "lasting", "arguments": {}},
                name="lasting",
            )

    assert result.status == 200
    assert isinstance(result.json, Mapping)
    assert result.json["result"]["content"] == [{"type": "text", "text": "lasted"}]


_blocking: dict[str, Any] = {}


@tool(description="Blocks until cancelled.")
async def blocking() -> str:
    _blocking["started"].set()
    try:
        await asyncio.sleep(60)

    except asyncio.CancelledError:
        _blocking["cancelled"].set()
        raise

    return "unreachable"


@tool(description="Takes a while.")
async def slow() -> str:
    _blocking["started"].set()
    await asyncio.sleep(0.2)
    return "slow done"


@pytest.mark.asyncio
async def test_the_exit_closes_the_listener_at_once_and_cancels_the_call_after_the_grace() -> None:
    _blocking.clear()
    _blocking["started"] = asyncio.Event()
    _blocking["cancelled"] = asyncio.Event()
    async with ctx.scope("test"):
        serving = ClaudeCodeToolsBridge.serve(Toolbox.of(blocking), grace=0.1)
        bridge = await serving.__aenter__()
        port = _port(bridge)
        call = asyncio.create_task(
            _post(
                _url(bridge),
                "tools/call",
                authorization=_authorization(bridge),
                params={"name": "blocking", "arguments": {}},
                name="blocking",
            )
        )
        await asyncio.wait_for(_blocking["started"].wait(), 10)
        exiting = asyncio.create_task(serving.__aexit__(None, None, None))
        started = time.monotonic()
        while not await _refused("127.0.0.1", port):
            assert time.monotonic() - started < 0.5, "the listener is still open"
            await asyncio.sleep(0.02)

        await asyncio.wait_for(exiting, 10)
        await asyncio.wait_for(_blocking["cancelled"].wait(), 10)
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_call_within_the_grace_completes_before_the_listener_ends() -> None:
    _blocking.clear()
    _blocking["started"] = asyncio.Event()
    async with ctx.scope("test"):
        serving = ClaudeCodeToolsBridge.serve(Toolbox.of(slow), grace=1.0)
        bridge = await serving.__aenter__()
        call = asyncio.create_task(
            _post(
                _url(bridge),
                "tools/call",
                authorization=_authorization(bridge),
                params={"name": "slow", "arguments": {}},
                name="slow",
            )
        )
        await asyncio.wait_for(_blocking["started"].wait(), 10)
        exiting = asyncio.create_task(serving.__aexit__(None, None, None))
        await asyncio.wait((exiting,), timeout=10)
        assert exiting.done()
        assert call.done()  # answered before the listener ended
        result = call.result()

    assert result.status == 200
    assert isinstance(result.json, Mapping)
    assert result.json["result"]["content"] == [{"type": "text", "text": "slow done"}]


def _lasting_task(
    started: Mapping[str, asyncio.Event],
    released: Mapping[str, asyncio.Event],
    outcomes: dict[str, str],
) -> Tool:
    @tool(execution="task")
    async def lasting(key: str) -> str:
        started[key].set()
        try:
            await released[key].wait()

        except asyncio.CancelledError:
            outcomes[key] = "cancelled"
            raise

        outcomes[key] = "finished"
        return key

    return lasting


async def _tasks_started(bridge: ClaudeCodeToolsBridge, *keys: str) -> None:
    client = _declaring(bridge)
    async with client:
        tasks = MCPTasksClient(client)
        for key in keys:
            assert isinstance(await tasks.start("lasting", {"key": key}), MCPTaskCreated)


@pytest.mark.asyncio
async def test_the_exit_waits_the_grace_for_the_running_task_runs_and_starts_no_other() -> None:
    keys = ("first", "second", "pending")
    started = {key: asyncio.Event() for key in keys}
    released = {key: asyncio.Event() for key in keys}
    outcomes: dict[str, str] = {}
    async with ctx.scope("test"):
        serving = ClaudeCodeToolsBridge.serve(
            Toolbox.of(_lasting_task(started, released, outcomes)), grace=30.0
        )
        bridge = await serving.__aenter__()
        await _tasks_started(bridge, "first", "second")
        await asyncio.wait_for(started["first"].wait(), 10)
        await asyncio.wait_for(started["second"].wait(), 10)
        await _tasks_started(bridge, "pending")  # both slots of the run taken
        exiting = asyncio.create_task(serving.__aexit__(None, None, None))
        # without the grace the exit cancels the runs as soon as uvicorn stopped, well within it
        await asyncio.wait((exiting,), timeout=1.0)
        assert outcomes == {}
        released["first"].set()
        # a slot freed during the grace starts no pending task
        with suppress(TimeoutError):
            await asyncio.wait_for(started["pending"].wait(), 1.0)

        assert not started["pending"].is_set()
        released["second"].set()
        await asyncio.wait_for(exiting, 10)

    assert outcomes == {"first": "finished", "second": "finished"}


@pytest.mark.asyncio
async def test_the_exit_cancels_a_task_run_outlasting_the_grace() -> None:
    started = {"run": asyncio.Event()}
    outcomes: dict[str, str] = {}
    async with ctx.scope("test"):
        serving = ClaudeCodeToolsBridge.serve(
            Toolbox.of(_lasting_task(started, {"run": asyncio.Event()}, outcomes)), grace=0.1
        )
        bridge = await serving.__aenter__()
        await _tasks_started(bridge, "run")
        await asyncio.wait_for(started["run"].wait(), 10)
        await asyncio.wait_for(serving.__aexit__(None, None, None), 10)

    assert outcomes == {"run": "cancelled"}


@pytest.mark.asyncio
async def test_a_socket_failing_to_bind_fails_with_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refusing(self: socket.socket, address: Any) -> None:
        raise OSError(48, "Address already in use")

    monkeypatch.setattr(socket.socket, "bind", refusing)
    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeUnavailable) as failed:
            async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0):
                pytest.fail("served without a socket")

    assert isinstance(failed.value.__cause__, OSError)


@pytest.fixture
def _bound_ports(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    ports: list[int] = []
    binding = socket.socket.bind

    def recording(self: socket.socket, address: Any) -> None:
        binding(self, address)
        ports.append(self.getsockname()[1])

    monkeypatch.setattr(socket.socket, "bind", recording)
    return ports


@pytest.mark.asyncio
async def test_uvicorn_exiting_at_its_start_fails_with_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    _bound_ports: list[int],
) -> None:
    async def exiting(self: uvicorn.Server, sockets: Any = None) -> None:
        sys.exit(3)

    monkeypatch.setattr(uvicorn.Server, "startup", exiting)
    async with ctx.scope("test"):
        with pytest.raises(ClaudeCodeUnavailable) as failed:
            async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0):
                pytest.fail("served without starting")

    assert isinstance(failed.value.__cause__, RuntimeError)
    assert isinstance(failed.value.__cause__.__cause__, SystemExit)
    (port,) = _bound_ports
    assert await _refused("127.0.0.1", port)


@pytest.mark.asyncio
async def test_a_cancelled_start_completes_and_closes_the_port(
    monkeypatch: pytest.MonkeyPatch,
    _bound_ports: list[int],
) -> None:
    starting = asyncio.Event()
    release = asyncio.Event()
    startup = uvicorn.Server.startup

    async def held(self: uvicorn.Server, sockets: Any = None) -> None:
        await startup(self, sockets=sockets)
        starting.set()
        await release.wait()

    monkeypatch.setattr(uvicorn.Server, "startup", held)
    entered: list[ClaudeCodeToolsBridge] = []

    async def entering() -> None:
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            entered.append(bridge)

    async with ctx.scope("test"):
        task = asyncio.create_task(entering())
        await asyncio.wait_for(starting.wait(), 10)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()  # the start is not interrupted midway
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)

    assert not entered
    (port,) = _bound_ports
    assert await _refused("127.0.0.1", port)


def _slow_skill(loading: list[str]) -> Skill:
    async def slow(path: str, /) -> ResourceContent:
        loading.append("started")
        try:
            await asyncio.sleep(5)

        except asyncio.CancelledError:
            loading.append("cancelled")
            raise

        pytest.fail("the loader was not interrupted")

    return Skill.of("slow", description="Slow.", instructions="Use.").updating(_loading=slow)


@pytest.mark.asyncio
async def test_the_budget_of_the_run_interrupts_preparing_the_skills(
    _bound_ports: list[int],
) -> None:
    loading: list[str] = []
    async with ctx.scope("test"):
        others = asyncio.all_tasks()
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.3):
                async with ClaudeCodeToolsBridge.serve(
                    Toolbox.of(read_marker), skills=[_slow_skill(loading)], grace=1.0
                ):
                    pytest.fail("served without prepared skills")

        assert time.monotonic() - started < 2
        assert asyncio.all_tasks() == others

    assert loading == ["started", "cancelled"]
    assert not _bound_ports  # no listener was ever made


@pytest.mark.asyncio
async def test_a_cancellation_interrupts_preparing_the_skills(
    _bound_ports: list[int],
) -> None:
    loading: list[str] = []

    async def entering() -> None:
        async with ClaudeCodeToolsBridge.serve(
            Toolbox.of(read_marker), skills=[_slow_skill(loading)], grace=1.0
        ):
            pytest.fail("served without prepared skills")

    async with ctx.scope("test"):
        others = asyncio.all_tasks()
        task = asyncio.create_task(entering())
        while not loading:
            await asyncio.sleep(0.01)

        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)

        assert time.monotonic() - started < 1
        assert asyncio.all_tasks() == others

    assert loading == ["started", "cancelled"]
    assert not _bound_ports


@pytest.mark.asyncio
async def test_the_jobs_runtime_exits_after_the_listener_and_before_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exits: list[str] = []
    ports: list[int] = []

    def store() -> JobsStore:
        memory = InMemoryJobsStore()

        @asynccontextmanager
        async def opening() -> AsyncGenerator[Any]:
            async with memory.open() as session:
                yield session

            exits.append("jobs")
            assert await _refused("127.0.0.1", ports[0])  # the listener is closed already

        return JobsStore(opening=opening)

    exiting = MCPServer.__aexit__

    async def server_exiting(self: MCPServer, *args: Any) -> None:
        exits.append("server")
        await exiting(self, *args)

    monkeypatch.setattr("draive.claude._bridge.InMemoryJobsStore", store)
    monkeypatch.setattr(MCPServer, "__aexit__", server_exiting)
    async with ctx.scope("test"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            ports.append(_port(bridge))

    assert exits == ["jobs", "server"]


@pytest.mark.asyncio
async def test_a_missing_extra_fails_with_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "draive.claude._bridge", None)
    with pytest.raises(ClaudeCodeUnavailable, match=r"draive\[mcp\]"):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0):
            pytest.fail("served without the extra")
