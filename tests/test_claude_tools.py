import asyncio
import os
import shutil
import tempfile
from collections.abc import Callable, Coroutine
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import anyio
import pytest
from haiway import State, ctx

from draive import ToolError, tool
from draive.claude import ClaudeCodeUnavailable
from draive.claude.tools import (
    TOOLS_SERVER_KEY,
    TOOLS_SERVER_RULE,
    ClaudeCodeToolsBridge,
)
from draive.mcp import MCPClient
from draive.tools import Toolbox
from draive.utils._tasks import supervised


class _Marker(State):
    value: str


@tool(description="Read the marker of the agent.")
async def read_marker() -> str:
    return ctx.state(_Marker).value


@tool(description="Always fails.")
async def exploding() -> str:
    raise RuntimeError("tool exploded")


@tool(description="Reports a failure to the model.")
async def reporting() -> str:
    raise ToolError("unknown project 'Nope'")


@tool(description="Returns the result to the user.", handling="output")
async def outputting() -> str:
    return "output"


async def _relays(
    directory: str,
    /,
) -> list[str]:
    process = await asyncio.create_subprocess_exec(
        "pgrep",
        "-f",
        directory,
        stdout=asyncio.subprocess.PIPE,
    )
    stdout, _ = await process.communicate()
    return stdout.decode().split()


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


@pytest.mark.asyncio
async def test_tools_are_served_within_the_context_of_the_scope() -> None:
    async with ctx.scope("test", _Marker(value="from the agent")):
        async with AsyncExitStack() as stack:
            bridge = await stack.enter_async_context(
                ClaudeCodeToolsBridge.serve(
                    Toolbox.of(read_marker, exploding, reporting), grace=1.0
                )
            )
            command = bridge.mcp_server["command"]
            args = bridge.mcp_server["args"]
            assert isinstance(command, str)
            assert isinstance(args, list)
            directory = os.path.dirname(str(args[-1]))
            assert os.path.isdir(directory)
            assert oct(os.stat(directory).st_mode & 0o777) == "0o700"

            clients = [
                MCPClient.stdio(
                    command=command,
                    args=[str(arg) for arg in args],
                    request_timeout=10,
                )
                for _ in range(2)
            ]
            fetched: list[Any] = []
            for client in clients:
                await stack.enter_async_context(client)
                fetched.append(await client.tools_fetch())

            for tools in fetched:
                assert {tool.name for tool in tools} == {"read_marker", "exploding", "reporting"}

            results = await asyncio.gather(
                *(Toolbox.of(tools).call("read_marker", arguments={}) for tools in fetched)
            )
            assert all(result.to_str() == "from the agent" for result in results)

            assert await _relays(directory)  # relays are running

            # a failing tool does not break the server
            with pytest.raises(Exception) as redacted:
                await Toolbox.of(fetched[0]).call("exploding", arguments={})

            assert "Tool exploding call failed with RuntimeError" in str(redacted.value)
            assert "tool exploded" not in str(redacted.value)

            # a failure reported by the tool reaches the model as it is
            with pytest.raises(Exception) as reported:
                await Toolbox.of(fetched[0]).call("reporting", arguments={})

            assert "unknown project 'Nope'" in str(reported.value)

            again = await Toolbox.of(fetched[0]).call("read_marker", arguments={})
            assert again.to_str() == "from the agent"

    assert not os.path.exists(directory)


@pytest.mark.asyncio
async def test_exit_removes_the_socket_and_stops_the_relays() -> None:
    async with ctx.scope("test", _Marker(value="x")):
        bridge_context = ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0)
        bridge = await bridge_context.__aenter__()
        args = bridge.mcp_server["args"]
        assert isinstance(args, list)
        directory = os.path.dirname(str(args[-1]))
        command = bridge.mcp_server["command"]
        assert isinstance(command, str)
        async with MCPClient.stdio(
            command=command, args=[str(arg) for arg in args], request_timeout=10
        ) as _:
            assert await _relays(directory)
            await bridge_context.__aexit__(None, None, None)
            assert not os.path.exists(directory)
            for _ in range(40):
                if not await _relays(directory):
                    break

                await asyncio.sleep(0.05)

            assert not await _relays(directory)


@pytest.mark.asyncio
async def test_serve_refuses_too_long_socket_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    long_directory = tmp_path / ("d" * 120)
    long_directory.mkdir()
    monkeypatch.setattr("draive.claude._storage._parent_path", lambda: long_directory / "p")
    with pytest.raises(ClaudeCodeUnavailable):
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0):
            pass


@pytest.mark.asyncio
async def test_the_directory_of_the_tools_is_within_the_private_parent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # the sandbox of the runs hides the parent, so the sockets of the other runs are not reachable
    base = Path(tempfile.mkdtemp(prefix="dt-", dir="/tmp"))  # short, a socket path is limited
    parent = base / "p"
    monkeypatch.setattr("draive.claude._storage._parent_path", lambda: parent)
    try:
        async with ctx.scope("test", _Marker(value="x")):
            async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
                args = bridge.mcp_server["args"]
                assert isinstance(args, list)
                directory = Path(str(args[-1])).parent
                assert directory.parent == parent.resolve()  # canonical
                assert oct(parent.stat().st_mode & 0o777) == "0o700"

            assert not directory.exists()

    finally:
        shutil.rmtree(base)


_blocked: dict[str, asyncio.Event | bool] = {}


@tool(description="Blocks until cancelled.")
async def blocking() -> str:
    started = _blocked["started"]
    assert isinstance(started, asyncio.Event)
    try:
        started.set()
        await asyncio.sleep(60)

    finally:
        _blocked["cancelled"] = True

    return "unreachable"


async def _hold_with_call_in_flight(
    holding: Callable[[asyncio.Event, list[ClaudeCodeToolsBridge]], Coroutine[Any, Any, None]],
    cancelling: Callable[[asyncio.Task[None]], object],
) -> tuple[ClaudeCodeToolsBridge, str]:
    _blocked.clear()
    _blocked["started"] = asyncio.Event()
    _blocked["cancelled"] = False
    ready = asyncio.Event()
    bridges: list[ClaudeCodeToolsBridge] = []
    holder = asyncio.create_task(holding(ready, bridges))
    async with ctx.scope("test", _Marker(value="x")):
        await asyncio.wait_for(ready.wait(), 10)
        bridge = bridges[0]
        command = bridge.mcp_server["command"]
        args = bridge.mcp_server["args"]
        assert isinstance(command, str)
        assert isinstance(args, list)
        directory = os.path.dirname(str(args[-1]))
        client = MCPClient.stdio(
            command=command, args=[str(arg) for arg in args], request_timeout=60
        )
        async with client:
            tools = await client.tools_fetch()
            call = asyncio.create_task(Toolbox.of(tools).call("blocking", arguments={}))
            await asyncio.wait_for(_started().wait(), 10)
            assert len(bridge._connections) == 1  # pyright: ignore[reportPrivateUsage]
            cancelling(holder)
            try:
                await asyncio.wait_for(asyncio.shield(holder), 10)

            except asyncio.CancelledError:
                pass

            # right after the bridge is gone, nothing is left behind
            assert not bridge._connections  # pyright: ignore[reportPrivateUsage]
            assert not os.path.exists(directory)
            assert _blocked["cancelled"] is True
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)

    return bridge, directory


def _started() -> asyncio.Event:
    started = _blocked["started"]
    assert isinstance(started, asyncio.Event)
    return started


@pytest.mark.asyncio
async def test_cancelling_the_bridge_completes_the_teardown_with_a_call_in_flight() -> None:
    async def holding(ready: asyncio.Event, bridges: list[ClaudeCodeToolsBridge]) -> None:
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(blocking), grace=1.0) as bridge:
            bridges.append(bridge)
            ready.set()
            await asyncio.sleep(60)

    await _hold_with_call_in_flight(holding, lambda holder: holder.cancel())


@pytest.mark.asyncio
async def test_an_anyio_scope_cancelling_the_bridge_completes_the_teardown() -> None:
    scope = anyio.CancelScope()

    async def holding(ready: asyncio.Event, bridges: list[ClaudeCodeToolsBridge]) -> None:
        with scope:
            async with ClaudeCodeToolsBridge.serve(Toolbox.of(blocking), grace=1.0) as bridge:
                bridges.append(bridge)
                ready.set()
                await anyio.sleep(60)

    await _hold_with_call_in_flight(holding, lambda _: scope.cancel())


class _Writer:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_a_connection_delivered_during_the_teardown_is_closed() -> None:
    async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
        pass

    # the teardown has started, a connection accepted before it is delivered too late
    writer = _Writer()
    internals: Any = bridge  # the teardown is observed through its internals
    internals._connected(None, None, writer, None)

    assert writer.closed
    assert not internals._connections


@pytest.mark.asyncio
async def test_an_idle_connection_does_not_hold_the_teardown() -> None:
    import socket
    import time

    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
            internals: Any = bridge  # the teardown is observed through its internals
            await asyncio.to_thread(client.connect, internals._socket)
            await asyncio.sleep(0.1)  # accepted, never sends nor reads anything
            directory = os.path.dirname(internals._socket)
            started = time.monotonic()

        assert time.monotonic() - started < 3.0
        assert not os.path.exists(directory)
        assert not internals._connections
        assert not internals._writers

    finally:
        client.close()


_lingering: dict[str, asyncio.Event] = {}


@tool(description="Takes long to clean up once cancelled.")
async def lingering() -> str:
    try:
        _lingering["started"].set()
        await asyncio.sleep(60)

    finally:
        # a cleanup which does not give way to the cancellation
        with anyio.CancelScope(shield=True):
            await _lingering["release"].wait()

    return "unreachable"


@pytest.mark.asyncio
async def test_a_slow_cleanup_of_a_tool_does_not_hold_the_teardown_beyond_the_grace() -> None:
    import time

    _lingering.clear()
    _lingering["started"] = asyncio.Event()
    _lingering["release"] = asyncio.Event()
    async with ctx.scope("test", _Marker(value="x")):
        stack = AsyncExitStack()
        bridge = await stack.enter_async_context(
            ClaudeCodeToolsBridge.serve(Toolbox.of(lingering), grace=0.5)
        )
        command = bridge.mcp_server["command"]
        args = bridge.mcp_server["args"]
        assert isinstance(command, str)
        assert isinstance(args, list)
        client = MCPClient.stdio(
            command=command, args=[str(arg) for arg in args], request_timeout=60
        )
        async with client:
            tools = await client.tools_fetch()
            call = asyncio.create_task(Toolbox.of(tools).call("lingering", arguments={}))
            await asyncio.wait_for(_lingering["started"].wait(), 10)
            connections = list(bridge._connections)  # pyright: ignore[reportPrivateUsage]
            started = time.monotonic()
            try:
                await asyncio.wait_for(stack.aclose(), 10)

            finally:
                _lingering["release"].set()  # lets the task left to the background finish

            assert time.monotonic() - started < 3.0
            await asyncio.wait_for(asyncio.gather(*connections, return_exceptions=True), 10)
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_supervised_connection_reports_the_type_of_a_failure_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def failing() -> None:
        raise RuntimeError("sk-secret-token")

    task = asyncio.create_task(failing())

    with caplog.at_level("ERROR"):
        supervised(task, failure="Claude Code tools connection failed during cleanup")
        await asyncio.wait((task,))
        await asyncio.sleep(0)  # the done callback reports it

    assert "RuntimeError" in caplog.text
    assert "sk-secret-token" not in caplog.text


@pytest.mark.asyncio
async def test_the_directory_of_the_bridge_is_removed_with_unreadable_content() -> None:
    async with ClaudeCodeToolsBridge.serve(Toolbox.of(read_marker), grace=1.0) as bridge:
        directory = Path(bridge._socket).parent  # pyright: ignore[reportPrivateUsage]
        (directory / "left").mkdir()
        (directory / "left" / "file").write_text("x")
        (directory / "left").chmod(0o000)

    assert not directory.exists()
