import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, ClassVar, Literal

import pytest
from haiway import BasicValue

from draive.mcp.client import MCPClient
from draive.mcp.extensions import (
    MCPClientExtension,
    MCPClientSession,
    MCPRequest,
    MCPResultCompletion,
    MCPSentRequest,
    MCPServerExtension,
)
from draive.mcp.server import MCPServer
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_SERVER_INFO,
    MCP_PROTOCOL_VERSION,
    MCPConnectionError,
    MCPException,
    MCPIncompatiblePeer,
    MCPInvalidMessage,
)
from tests._mcp_http import FakeMCPServer, Respond, Step, serve

# --- helpers ---

_IDENTIFIER = "x.example/e"


def _wrapper(
    identifier: str = _IDENTIFIER,
    *,
    unsupported: Literal["core", "reject"] = "core",
    settings: Mapping[str, BasicValue] | None = None,
    result_types: Mapping[str, MCPResultCompletion] | None = None,
) -> type:
    extension = MCPClientExtension(
        identifier=identifier,
        settings=settings or {},
        unsupported=unsupported,
        result_types=result_types or {},
    )

    class Wrapper:
        __MCP_CLIENT_EXTENSION__: ClassVar[MCPClientExtension] = extension

    return Wrapper


def _discovered(extensions: Mapping[str, Any] | None) -> Respond:
    capabilities: dict[str, Any] = {"tools": {}}
    if extensions is not None:
        capabilities["extensions"] = extensions

    return Respond(
        body={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "resultType": "complete",
                "supportedVersions": [MCP_PROTOCOL_VERSION],
                "capabilities": capabilities,
            },
        }
    )


def _answer(request_id: int, result: Mapping[str, Any]) -> Respond:
    return Respond(body={"jsonrpc": "2.0", "id": request_id, "result": result})


@asynccontextmanager
async def _faked(
    extensions: Mapping[str, Any] | None,
    scripts: Mapping[str, Sequence[Step]] | None = None,
) -> AsyncIterator[tuple[str, FakeMCPServer]]:
    server = FakeMCPServer(
        scripts={"server/discover": (_discovered(extensions),), **(scripts or {})}
    )
    async with serve(server) as url:
        yield f"{url}/mcp", server


def _declared(server: FakeMCPServer) -> list[Mapping[str, Any]]:
    declared: list[Mapping[str, Any]] = []
    for recorded in server.requests:
        assert isinstance(recorded.json, Mapping)
        declared.append(recorded.json["params"]["_meta"][MCP_META_CLIENT_CAPABILITIES])

    return declared


_TASK: Mapping[str, Any] = {"resultType": "task", "task": {"taskId": "t1"}}


class Completing:
    """A completion of the "task" result type recording its calls."""

    def __init__(self, result: Mapping[str, BasicValue]) -> None:
        self.result = result
        self.calls: list[tuple[str, MCPSentRequest, Mapping[str, BasicValue]]] = []

    async def __call__(
        self,
        session: MCPClientSession,
        sent: MCPSentRequest,
        result: Mapping[str, BasicValue],
    ) -> Mapping[str, BasicValue]:
        self.calls.append((session.identifier, sent, result))
        return self.result


# --- FR-68, FR-173: declaration by wrapper class ---


@pytest.mark.asyncio
async def test_carried_extension_is_declared_in_every_request() -> None:
    wrapper = _wrapper(settings={"a": True})
    scripts = {"tools/list": (_answer(2, {"tools": []}),)}
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(wrapper,))
        async with client:
            await client.request("tools/list", {})

    assert _declared(server) == [{"extensions": {_IDENTIFIER: {"a": True}}}] * 2


@pytest.mark.asyncio
async def test_two_extensions_are_declared_and_carried() -> None:
    first = _wrapper("x.example/first")
    second = _wrapper("x.example/second", settings={"b": 1})
    scripts = {"tools/list": (_answer(2, {"tools": []}),)}
    async with _faked({"x.example/first": {}, "x.example/second": {}}, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(first, second))
        assert client.__mcp_carries__(first)
        assert client.__mcp_carries__(second)
        async with client:
            await client.request("tools/list", {})

    assert _declared(server)[-1] == {
        "extensions": {"x.example/first": {}, "x.example/second": {"b": 1}}
    }


def test_one_extension_declared_twice_is_rejected() -> None:
    wrapper = _wrapper()
    with pytest.raises(ValueError, match=_IDENTIFIER):
        MCPClient.streamable_http(url="http://127.0.0.1/mcp", extensions=(wrapper, wrapper))

    with pytest.raises(ValueError, match=_IDENTIFIER):
        MCPClient.streamable_http(url="http://127.0.0.1/mcp", extensions=(wrapper, _wrapper()))


def test_client_without_extensions_carries_none() -> None:
    client = MCPClient.streamable_http(url="http://127.0.0.1/mcp")

    assert not client.__mcp_carries__(_wrapper())
    assert not client.__mcp_carries__(_wrapper("x.example/other"))


def test_client_carries_only_the_extension_of_its_own_wrapper() -> None:
    # another wrapper of the same identifier is another extension
    client = MCPClient.streamable_http(url="http://127.0.0.1/mcp", extensions=(_wrapper(),))

    assert not client.__mcp_carries__(_wrapper())


# --- FR-150: extension fallback ---


@pytest.mark.parametrize("advertised", [None, {}, {"x.example/other": {}}])
@pytest.mark.asyncio
async def test_rejecting_extension_the_server_lacks_fails_entering(
    advertised: Mapping[str, Any] | None,
) -> None:
    async with _faked(advertised) as (url, server):
        client = MCPClient.streamable_http(
            url=url,
            extensions=(_wrapper(unsupported="reject"),),
        )
        with pytest.raises(MCPIncompatiblePeer, match=_IDENTIFIER) as raised:
            await client.__aenter__()

        with pytest.raises(MCPException, match="entered before"):
            await client.__aenter__()

    assert raised.value.supported == (MCP_PROTOCOL_VERSION,)
    assert _declared(server) == [{"extensions": {_IDENTIFIER: {}}}]


@pytest.mark.asyncio
async def test_core_extension_the_server_lacks_is_inactive() -> None:
    completing = Completing({"content": []})
    wrapper = _wrapper(result_types={"task": completing})
    scripts = {
        "tools/list": (_answer(2, {"tools": []}),),
        "tools/call": (_answer(3, _TASK),),
    }
    async with _faked(None, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(wrapper,))
        async with client:
            await client.request("tools/list", {})
            with pytest.raises(MCPInvalidMessage):
                await client.request("tools/call", {"name": "t"})

    # declared to the server/discover only, its support not known before
    assert _declared(server) == [{"extensions": {_IDENTIFIER: {}}}, {}, {}]
    assert completing.calls == []


# --- FR-86, FR-165: completions ---


@pytest.mark.asyncio
async def test_completion_completes_its_result_type() -> None:
    completing = Completing({"resultType": "complete", "content": [], "isError": False})
    wrapper = _wrapper(result_types={"task": completing})
    scripts = {"tools/call": (_answer(2, _TASK),)}
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, _):
        client = MCPClient.streamable_http("srv", url=url, extensions=(wrapper,))
        async with client:
            result = await client.request("tools/call", {"name": "t", "arguments": {"a": 1}})

    assert result == {"resultType": "complete", "content": [], "isError": False}
    assert completing.calls == [
        (
            "srv",
            MCPSentRequest(method="tools/call", params={"name": "t", "arguments": {"a": 1}}),
            {"resultType": "task", "task": {"taskId": "t1"}},
        )
    ]


@pytest.mark.asyncio
async def test_completion_requests_through_its_session() -> None:
    async def polling(
        session: MCPClientSession,
        sent: MCPSentRequest,
        result: Mapping[str, BasicValue],
    ) -> Mapping[str, BasicValue]:
        return await session.request("tasks/get", {"taskId": "t1"})

    wrapper = _wrapper(result_types={"task": polling})
    scripts = {
        "tools/call": (_answer(2, _TASK),),
        "tasks/get": (_answer(3, {"content": [], "done": True}),),
    }
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(wrapper,))
        async with client:
            result = await client.request("tools/call", {"name": "t"})

    assert result == {"content": (), "done": True}
    assert _declared(server)[-1] == {"extensions": {_IDENTIFIER: {}}}


@pytest.mark.asyncio
async def test_completion_requesting_after_exit_fails_as_a_request_in_flight() -> None:
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def polling(
        session: MCPClientSession,
        sent: MCPSentRequest,
        result: Mapping[str, BasicValue],
    ) -> Mapping[str, BasicValue]:
        started.set()
        await proceed.wait()
        return await session.request("tasks/get", {"taskId": "t1"})

    wrapper = _wrapper(result_types={"task": polling})
    async with _faked({_IDENTIFIER: {}}, {"tools/call": (_answer(2, _TASK),)}) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(wrapper,))
        await client.__aenter__()
        calling = asyncio.create_task(client.request("tools/call", {"name": "t"}))
        await started.wait()
        await client.__aexit__(None, None, None)
        proceed.set()
        with pytest.raises(MCPConnectionError):
            await calling

    assert len(server.requests) == 2


@pytest.mark.parametrize(
    "completed",
    [
        {"resultType": "other"},
        {"resultType": "input_required", "requestState": "s1"},
    ],
)
@pytest.mark.asyncio
async def test_completion_returning_an_unrecognized_type_is_invalid(
    completed: Mapping[str, BasicValue],
) -> None:
    wrapper = _wrapper(result_types={"task": Completing(completed)})
    async with _faked({_IDENTIFIER: {}}, {"tools/call": (_answer(2, _TASK),)}) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(wrapper,))
        async with client:
            with pytest.raises(MCPInvalidMessage):
                await client.request("tools/call", {"name": "t"})

    assert len(server.requests) == 2


@pytest.mark.asyncio
async def test_completion_of_an_input_required_round_gets_the_request_as_last_sent() -> None:
    completing = Completing({"content": []})
    wrapper = _wrapper(result_types={"task": completing})
    scripts = {
        "tools/call": (
            _answer(2, {"resultType": "input_required", "requestState": "s1"}),
            _answer(3, _TASK),
        ),
    }
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, _):
        client = MCPClient.streamable_http(url=url, extensions=(wrapper,))
        async with client:
            await client.request("tools/call", {"name": "t"})

    ((_, sent, _),) = completing.calls
    assert sent == MCPSentRequest(method="tools/call", params={"name": "t", "requestState": "s1"})


# --- FR-171: raw-result request ---


@pytest.mark.asyncio
async def test_raw_request_returns_the_result_without_completing_it() -> None:
    completing = Completing({"content": []})
    wrapper = _wrapper(result_types={"task": completing})
    async with _faked({_IDENTIFIER: {}}, {"tools/call": (_answer(2, _TASK),)}) as (url, _):
        client = MCPClient.streamable_http("srv", url=url, extensions=(wrapper,))
        async with client:
            session = client.__mcp_session__()
            assert session.identifier == "srv"
            result = await session.raw_request("tools/call", {"name": "t"})

    assert result == {"resultType": "task", "task": {"taskId": "t1"}}
    assert completing.calls == []


def test_session_holds_the_request_timeout_of_its_client() -> None:
    # the deadline of the skills listings (TDS-001 D-126)
    client = MCPClient.streamable_http(url="http://127.0.0.1:9/mcp", request_timeout=7.5)

    assert client.__mcp_session__().request_timeout == 7.5


@pytest.mark.asyncio
async def test_session_taken_before_entering_serves_the_entered_client() -> None:
    async with _faked({_IDENTIFIER: {}}, {"tools/call": (_answer(2, _TASK),)}) as (url, _):
        client = MCPClient.streamable_http(url=url, extensions=(_wrapper(),))
        session = client.__mcp_session__()
        with pytest.raises(MCPException, match="not entered"):
            await session.request("tools/call", {"name": "t"})

        async with client:
            result = await session.raw_request("tools/call", {"name": "t"})

        with pytest.raises(MCPException, match="not entered"):
            await session.raw_request("tools/call", {"name": "t"})

    assert result == {"resultType": "task", "task": {"taskId": "t1"}}


@pytest.mark.asyncio
async def test_raw_request_retries_input_required_results() -> None:
    scripts = {
        "tools/call": (
            _answer(2, {"resultType": "input_required", "requestState": "s1"}),
            _answer(3, {"resultType": "complete", "content": []}),
        ),
    }
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(_wrapper(),))
        async with client:
            result = await client.__mcp_session__().raw_request("tools/call", {"name": "t"})

    assert result == {"resultType": "complete", "content": ()}
    last = server.requests[-1].json
    assert isinstance(last, Mapping)
    assert last["params"]["requestState"] == "s1"


@pytest.mark.asyncio
async def test_raw_request_sends_its_headers_on_every_post_of_an_input_required_exchange() -> None:
    scripts = {
        "tools/call": (
            _answer(2, {"resultType": "input_required", "requestState": "s1"}),
            _answer(3, {"resultType": "complete", "content": []}),
        ),
    }
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(_wrapper(),))
        async with client:
            await client.__mcp_session__().raw_request(
                "tools/call",
                {"name": "t"},
                headers={"Mcp-Param-Region": "us-west1"},
            )

    calls = [
        request
        for request in server.requests
        if isinstance(request.json, Mapping) and request.json.get("method") == "tools/call"
    ]
    assert [request.headers.get("mcp-param-region") for request in calls] == [
        "us-west1",
        "us-west1",
    ]


@pytest.mark.asyncio
async def test_raw_request_without_headers_sends_no_param_header() -> None:
    scripts = {
        "tools/call": (
            _answer(2, {"resultType": "input_required", "requestState": "s1"}),
            _answer(3, {"resultType": "complete", "content": []}),
        ),
    }
    async with _faked({_IDENTIFIER: {}}, scripts) as (url, server):
        client = MCPClient.streamable_http(url=url, extensions=(_wrapper(),))
        async with client:
            await client.__mcp_session__().raw_request("tools/call", {"name": "t"})

    calls = [
        request
        for request in server.requests
        if isinstance(request.json, Mapping) and request.json.get("method") == "tools/call"
    ]
    assert len(calls) == 2
    for request in calls:
        assert not [
            name for name, _ in request.headers.items if name.lower().startswith("mcp-param-")
        ]


# --- FR-146: extension methods against the real server ---


async def _echo(request: MCPRequest) -> Mapping[str, BasicValue]:
    return request.params


@pytest.mark.asyncio
async def test_request_sends_an_extension_method() -> None:
    server = MCPServer(name="s", version="1")
    server._extensions = (  # pyright: ignore[reportPrivateUsage]
        MCPServerExtension(
            identifier=_IDENTIFIER,
            settings={"k": 1},
            unsupported="core",
            methods={"x/echo": _echo},
            wrapping={},
            subscription_members=(),
        ),
    )
    async with serve(server.asgi(), lifespan="on") as url:
        client = MCPClient.streamable_http(url=f"{url}/mcp", extensions=(_wrapper(),))
        async with client:
            assert client.description.capabilities.extensions == {_IDENTIFIER: {"k": 1}}
            result = await client.request("x/echo", {"v": 1})

    assert result == {
        "v": 1,
        "resultType": "complete",
        "_meta": {MCP_META_SERVER_INFO: {"name": "s", "version": "1"}},
    }
