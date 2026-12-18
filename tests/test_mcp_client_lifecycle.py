import asyncio
import json
import socket
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Any
from uuid import UUID

import pytest
from haiway import (
    BasicValue,
    HTTPBody,
    HTTPHeaders,
    HTTPQueryParams,
    HTTPResponse,
    Meta,
    ValidationError,
)
from haiway.httpx import HTTPXClient

from draive.mcp import client as mcp_client
from draive.mcp.client import MCPClient
from draive.mcp.server import MCPServer
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_CLIENT_INFO,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SUBSCRIPTION_ID,
    MCP_PROTOCOL_VERSION,
    MCPConnectionError,
    MCPException,
    MCPImplementation,
    MCPIncompatiblePeer,
    MCPInvalidMessage,
    MCPProtocolError,
    MCPResourceUpdatedNotification,
    MCPServerNotification,
    MCPSubscriptionFilter,
    MCPTimeout,
)
from draive.resources import ResourceContent, ResourcesRepository
from draive.resources.template import resource
from draive.tools import ToolsProvider, tool
from tests._mcp_http import FakeMCPServer, Hang, Respond, Sse, SseFrame, Step, serve

# --- helpers ---


@tool(description="Add two numbers.")
async def add(a: int, b: int) -> str:
    return str(a + b)


@resource(uri_template="https://api.example.com/static")
async def static_resource() -> ResourceContent:
    return ResourceContent.of(b"static", mime_type="text/plain")


def _discovered(
    *,
    capabilities: Mapping[str, Any] | None = None,
) -> Respond:
    return Respond(
        body={
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "resultType": "complete",
                "supportedVersions": [MCP_PROTOCOL_VERSION],
                "capabilities": {"tools": {}} if capabilities is None else capabilities,
            },
        }
    )


def _answer(request_id: int, result: Mapping[str, Any]) -> Respond:
    return Respond(body={"jsonrpc": "2.0", "id": request_id, "result": result})


def _failure(request_id: int, code: int, data: BasicValue | None = None) -> Respond:
    error: dict[str, Any] = {"code": code, "message": f"error {code}"}
    if data is not None:
        error["data"] = data

    return Respond(body={"jsonrpc": "2.0", "id": request_id, "error": error})


def _tagged(method: str, subscription: BasicValue, **params: Any) -> SseFrame:
    return SseFrame(
        data=json.dumps(
            {
                "jsonrpc": "2.0",
                "method": method,
                "params": {**params, "_meta": {MCP_META_SUBSCRIPTION_ID: subscription}},
            }
        )
    )


def _acknowledging(subscription: int) -> Sse:
    return Sse(
        frames=(_tagged("notifications/subscriptions/acknowledged", subscription),),
        stay_open=True,
    )


@asynccontextmanager
async def _faked(
    scripts: Mapping[str, Sequence[Step]] | None = None,
) -> AsyncIterator[tuple[str, FakeMCPServer]]:
    server = FakeMCPServer(scripts={"server/discover": (_discovered(),), **(scripts or {})})
    async with serve(server) as url:
        yield f"{url}/mcp", server


@asynccontextmanager
async def _served(server: MCPServer) -> AsyncIterator[str]:
    async with serve(server.asgi(), lifespan="on") as url:
        yield f"{url}/mcp"


def _methods(server: FakeMCPServer) -> list[str]:
    methods: list[str] = []
    for recorded in server.requests:
        assert isinstance(recorded.json, Mapping)
        methods.append(recorded.json["method"])

    return methods


def _sent_meta(server: FakeMCPServer, index: int) -> Mapping[str, Any]:
    recorded = server.requests[index].json
    assert isinstance(recorded, Mapping)
    return recorded["params"]["_meta"]


def _unused_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]

    return f"http://127.0.0.1:{port}/mcp"


@pytest.fixture
def created() -> list[HTTPXClient]:
    return []


@pytest.fixture
def tracked(monkeypatch: pytest.MonkeyPatch, created: list[HTTPXClient]) -> list[HTTPXClient]:
    """Records every HTTPXClient the client module creates."""

    class Tracked(HTTPXClient):
        def __init__(self) -> None:
            super().__init__()
            created.append(self)

    monkeypatch.setattr(mcp_client, "HTTPXClient", Tracked)
    return created


def _closed(client: HTTPXClient) -> bool:
    return client._client.is_closed  # pyright: ignore[reportPrivateUsage]


class Recording:
    """An injected HTTPRequesting recording the method and arguments of each call."""

    def __init__(self, client: HTTPXClient) -> None:
        self._client = client
        self.calls: list[tuple[str, float | None, bool | None]] = []

    async def __call__(
        self,
        method: str,
        /,
        *,
        url: str,
        query: HTTPQueryParams | None = None,
        headers: HTTPHeaders | None = None,
        body: HTTPBody | None = None,
        timeout: float | None = None,
        follow_redirects: bool | None = None,
        stream: bool = False,
    ) -> HTTPResponse:
        assert isinstance(body, bytes)
        self.calls.append((json.loads(body)["method"], timeout, follow_redirects))
        return await self._client.request(
            method,
            url=url,
            query=query,
            headers=headers,
            body=body,
            timeout=timeout,
            follow_redirects=follow_redirects,
            stream=stream,
        )


# --- FR-130, Settings: construction ---


@pytest.mark.parametrize(
    "url",
    ["mcp.example.com/mcp", "ftp://a.example/mcp", "/mcp", "http:///mcp", "http://:80/mcp", ""],
)
def test_url_without_http_scheme_or_host_is_rejected(url: str) -> None:
    with pytest.raises(ValueError, match="absolute http or https URL"):
        MCPClient.streamable_http(url=url)


@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1:8000/mcp", "https://a.example/mcp", "HTTPS://a.example/mcp"],
)
def test_absolute_http_url_is_accepted(url: str) -> None:
    MCPClient.streamable_http(url=url)


@pytest.mark.parametrize(
    "settings",
    [
        {"request_timeout": 0.0},
        {"request_timeout": -1.0},
        {"request_timeout": float("nan")},
        {"keep_alive_interval": 0.0},
        {"keep_alive_interval": float("nan")},
        {"message_limit": 1023},
        {"authentication_retry_limit": -1},
    ],
)
def test_setting_out_of_range_is_rejected(settings: Mapping[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be"):
        MCPClient.streamable_http(url="http://127.0.0.1/mcp", **settings)


@pytest.mark.parametrize(
    "name",
    [
        "Content-Type",
        "accept",
        "MCP-Protocol-Version",
        "mcp-method",
        "Mcp-Name",
        "Mcp-Param-Region",
        "mcp-param-x",
    ],
)
def test_configured_header_set_by_the_transport_is_rejected(name: str) -> None:
    with pytest.raises(ValidationError, match=f"sets the header {name} itself") as raised:
        MCPClient.streamable_http(url="http://127.0.0.1/mcp", headers={name: "secret-value"})

    assert "secret-value" not in str(raised.value)


def test_configured_headers_of_other_names_are_accepted() -> None:
    MCPClient.streamable_http(
        url="http://127.0.0.1/mcp",
        headers={"Authorization": "Bearer x", "X-Mcp-Name": "y", "Mcp-Session": "z"},
    )


def test_settings_at_their_bounds_are_accepted() -> None:
    MCPClient.streamable_http(
        url="http://127.0.0.1/mcp",
        message_limit=1024,
        authentication_retry_limit=0,
        request_timeout=0.001,
        keep_alive_interval=0.001,
    )


# --- FR-62: identifier ---


def test_identifier_is_the_given_name() -> None:
    assert MCPClient.streamable_http("docs", url="http://127.0.0.1/mcp").identifier == "docs"


def test_identifier_defaults_to_a_uuid() -> None:
    first = MCPClient.streamable_http(url="http://127.0.0.1/mcp").identifier
    second = MCPClient.streamable_http(url="http://127.0.0.1/mcp").identifier

    assert str(UUID(first)) == first
    assert first != second


# --- FR-13, FR-58: entering against the real server ---


@pytest.mark.asyncio
async def test_entering_returns_the_features_the_server_declares() -> None:
    server = MCPServer(name="s", version="1", tools=[add], resources=[static_resource])
    async with _served(server) as url:
        client = MCPClient.streamable_http("srv", url=url, tags=("a", "b"))
        async with client as features:
            assert [type(feature) for feature in features] == [
                ResourcesRepository,
                ToolsProvider,
            ]
            assert all(
                feature.meta == Meta.of({"mcp_server": "srv", "tags": ("a", "b")})
                for feature in features
            )
            description = client.description
            assert description.supported_versions == (MCP_PROTOCOL_VERSION,)
            assert description.server_info == MCPImplementation(name="s", version="1")


@pytest.mark.asyncio
async def test_entering_returns_only_tools_of_a_tools_server() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as url:
        async with MCPClient.streamable_http(url=url) as features:
            assert [type(feature) for feature in features] == [ToolsProvider]


@pytest.mark.asyncio
async def test_entering_returns_only_requested_features() -> None:
    server = MCPServer(name="s", version="1", tools=[add], resources=[static_resource])
    async with _served(server) as url:
        async with MCPClient.streamable_http(url=url, features=(ResourcesRepository,)) as features:
            assert [type(feature) for feature in features] == [ResourcesRepository]


@pytest.mark.asyncio
async def test_features_are_bound_to_the_client() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as url:
        client = MCPClient.streamable_http(url=url)
        async with client as features:
            (provider,) = features
            assert isinstance(provider, ToolsProvider)
            assert provider._loading == client.tools_fetch  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_description_requires_an_entered_client() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as url:
        client = MCPClient.streamable_http(url=url)
        with pytest.raises(MCPException, match="not entered"):
            _ = client.description

        async with client:
            pass

        with pytest.raises(MCPException, match="not entered"):
            _ = client.description


@pytest.mark.asyncio
async def test_entering_times_out_and_closes_its_connections(tracked: list[HTTPXClient]) -> None:
    async with _faked({"server/discover": (Hang(),)}) as (url, server):
        client = MCPClient.streamable_http(url=url, request_timeout=0.2)
        loop = asyncio.get_running_loop()
        started: float = loop.time()
        with pytest.raises(MCPTimeout):
            await client.__aenter__()

        assert 0.15 <= loop.time() - started < 0.5
        await asyncio.wait_for(server.disconnected.wait(), 1.0)

    (http_client,) = tracked
    assert _closed(http_client)


@pytest.mark.asyncio
async def test_discover_result_without_supported_versions_is_invalid(
    tracked: list[HTTPXClient],
) -> None:
    invalid = _answer(1, {"resultType": "complete", "capabilities": {}})
    async with _faked({"server/discover": (invalid,)}) as (url, _):
        with pytest.raises(MCPInvalidMessage):
            await MCPClient.streamable_http(url=url).__aenter__()

    (http_client,) = tracked
    assert _closed(http_client)


@pytest.mark.parametrize("result_type", ["input_required", "task", 7])
@pytest.mark.asyncio
async def test_discover_result_of_another_type_is_invalid(result_type: BasicValue) -> None:
    answer = _answer(
        1,
        {
            "resultType": result_type,
            "requestState": "s",
            "supportedVersions": [MCP_PROTOCOL_VERSION],
            "capabilities": {},
        },
    )
    async with _faked({"server/discover": (answer,)}) as (url, server):
        with pytest.raises(MCPInvalidMessage):
            await MCPClient.streamable_http(url=url).__aenter__()

    assert _methods(server) == ["server/discover"]


@pytest.mark.parametrize(
    ("data", "supported"),
    [
        ({"supported": ["2027-01-01"], "requested": MCP_PROTOCOL_VERSION}, ("2027-01-01",)),
        ({"supported": ["2027-01-01", 3]}, ()),
        ({"supported": "2027-01-01"}, ()),
        (None, ()),
    ],
)
@pytest.mark.asyncio
async def test_unsupported_version_raises_incompatible_peer_without_retry(
    data: BasicValue,
    supported: tuple[str, ...],
) -> None:
    async with _faked({"server/discover": (_failure(1, -32022, data),)}) as (url, server):
        with pytest.raises(MCPIncompatiblePeer) as raised:
            await MCPClient.streamable_http(url=url).__aenter__()

    assert raised.value.supported == supported
    assert _methods(server) == ["server/discover"]


@pytest.mark.asyncio
async def test_unsupported_version_of_a_later_request_raises_incompatible_peer() -> None:
    answer = _failure(2, -32022, {"supported": ["2027-01-01"]})
    async with _faked({"tools/list": (answer,)}) as (url, _):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPIncompatiblePeer) as raised:
                await client.request("tools/list", {})

    assert raised.value.supported == ("2027-01-01",)


@pytest.mark.asyncio
async def test_unreachable_server_raises_connection_error(tracked: list[HTTPXClient]) -> None:
    with pytest.raises(MCPConnectionError):
        await MCPClient.streamable_http(url=_unused_url()).__aenter__()

    (http_client,) = tracked
    assert _closed(http_client)


@pytest.mark.asyncio
async def test_failed_entering_leaves_an_injected_http_client_open() -> None:
    invalid = _answer(1, {"resultType": "complete"})
    async with (
        _faked({"server/discover": (invalid, _discovered())}) as (url, server),
        HTTPXClient() as http,
    ):
        with pytest.raises(MCPInvalidMessage):
            await MCPClient.streamable_http(url=url, http_client=http.requesting).__aenter__()

        # the injected client still serves requests
        async with MCPClient.streamable_http(url=url, http_client=http.requesting):
            pass

    assert _methods(server) == ["server/discover", "server/discover"]


# --- FR-71: unsupported operations ---


@pytest.mark.asyncio
async def test_resource_upload_and_delete_send_nothing() -> None:
    async with _faked() as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(NotImplementedError):
                await client.resource_upload("mcp://srv/a", ResourceContent.of(b"a"))

            with pytest.raises(NotImplementedError):
                await client.resource_delete("mcp://srv/a")

        assert _methods(server) == ["server/discover"]


# --- FR-172: single-use client ---


@pytest.mark.asyncio
async def test_exited_client_cannot_be_entered_again() -> None:
    async with _faked() as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            pass

        with pytest.raises(MCPException, match="entered before"):
            await client.__aenter__()

        assert _methods(server) == ["server/discover"]


@pytest.mark.asyncio
async def test_client_whose_entering_failed_cannot_be_entered_again() -> None:
    async with _faked({"server/discover": (_failure(1, -32603), _discovered())}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        with pytest.raises(MCPProtocolError):
            await client.__aenter__()

        with pytest.raises(MCPException, match="entered before"):
            await client.__aenter__()

        assert _methods(server) == ["server/discover"]


@pytest.mark.asyncio
async def test_entered_client_cannot_be_entered_again() -> None:
    async with _faked() as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPException, match="entered before"):
                await client.__aenter__()

            assert client.description.supported_versions == (MCP_PROTOCOL_VERSION,)

        assert _methods(server) == ["server/discover"]


@pytest.mark.asyncio
async def test_client_being_entered_cannot_be_entered_concurrently() -> None:
    async with _faked({"server/discover": (Hang(),)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        entering = asyncio.create_task(client.__aenter__())
        await server.wait_for_requests(1)
        with pytest.raises(MCPException, match="entered before"):
            await client.__aenter__()

        with pytest.raises(MCPException, match="not entered"):
            await client.request("tools/list", {})

        entering.cancel()
        with pytest.raises(asyncio.CancelledError):
            await entering

        assert _methods(server) == ["server/discover"]


@pytest.mark.parametrize("entered", [False, True])
@pytest.mark.asyncio
async def test_request_and_listen_require_an_open_client(entered: bool) -> None:
    async with _faked() as (url, server):
        client = MCPClient.streamable_http(url=url)
        if entered:
            async with client:
                pass

        with pytest.raises(MCPException, match="not entered"):
            await client.request("tools/list", {})

        with pytest.raises(MCPException, match="not entered"):
            await client.__mcp_session__().raw_request("tools/list", {})

        with pytest.raises(MCPException, match="not entered"):
            async with client.listen(MCPSubscriptionFilter()):
                pytest.fail("entered a subscription of a client not entered")

    assert _methods(server) == (["server/discover"] if entered else [])


@pytest.mark.asyncio
async def test_exit_of_a_client_not_entered_raises() -> None:
    with pytest.raises(MCPException, match="not entered"):
        await MCPClient.streamable_http(url=_unused_url()).__aexit__(None, None, None)


# --- cancellation and exit ---


@pytest.mark.asyncio
async def test_cancelled_entering_closes_its_http_client(tracked: list[HTTPXClient]) -> None:
    async with _faked({"server/discover": (Hang(),)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        entering = asyncio.create_task(client.__aenter__())
        await server.wait_for_requests(1)
        entering.cancel()
        with pytest.raises(asyncio.CancelledError):
            await entering

        await asyncio.wait_for(server.disconnected.wait(), 1.0)
        (http_client,) = tracked
        assert _closed(http_client)
        with pytest.raises(MCPException, match="entered before"):
            await client.__aenter__()

        assert _methods(server) == ["server/discover"]


@pytest.mark.asyncio
async def test_exit_fails_requests_in_flight(tracked: list[HTTPXClient]) -> None:
    async with _faked({"tools/call": (Hang(),)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        await client.__aenter__()
        calling = asyncio.create_task(client.request("tools/call", {"name": "t"}))
        await server.wait_for_requests(2)
        await client.__aexit__(None, None, None)
        with pytest.raises(MCPConnectionError):
            await calling

        await asyncio.wait_for(server.disconnected.wait(), 1.0)
        (http_client,) = tracked
        assert _closed(http_client)
        # exiting again does nothing
        await client.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_exit_closes_an_open_subscription() -> None:
    acknowledged = Sse(
        frames=(_tagged("notifications/subscriptions/acknowledged", 2),), stay_open=True
    )
    async with _faked({"subscriptions/listen": (acknowledged,)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        await client.__aenter__()
        async with client.listen(MCPSubscriptionFilter(tools_list_changed=True)) as stream:
            await client.__aexit__(None, None, None)
            with pytest.raises(MCPConnectionError):
                await anext(stream)

        await asyncio.wait_for(server.disconnected.wait(), 1.0)


# --- FR-139: HTTP client of the client ---


@pytest.mark.asyncio
async def test_injected_http_client_carries_every_request_and_stays_open() -> None:
    listen = _acknowledging(3)
    scripts = {
        "tools/list": (_answer(2, {"tools": []}),),
        "subscriptions/listen": (listen,),
    }
    async with _faked(scripts) as (url, server), HTTPXClient() as http:
        recording = Recording(http)
        client = MCPClient.streamable_http(
            url=url,
            http_client=recording,
            request_timeout=7.0,
            keep_alive_interval=0.1,
        )
        async with client:
            await client.request("tools/list", {})
            async with client.listen(MCPSubscriptionFilter(tools_list_changed=True)):
                pass

        assert recording.calls == [
            ("server/discover", 7.0, False),
            ("tools/list", 7.0, False),
            ("subscriptions/listen", pytest.approx(0.3), False),
        ]
        # still open: it serves another client
        async with MCPClient.streamable_http(url=url, http_client=recording):
            pass

    assert _methods(server) == [
        "server/discover",
        "tools/list",
        "subscriptions/listen",
        "server/discover",
    ]


@pytest.mark.asyncio
async def test_created_http_client_is_closed_on_exit(tracked: list[HTTPXClient]) -> None:
    async with _faked() as (url, _):
        async with MCPClient.streamable_http(url=url):
            (http_client,) = tracked
            assert not _closed(http_client)

        assert _closed(http_client)


# --- FR-6, FR-78: request metadata ---


@pytest.mark.asyncio
async def test_every_request_carries_request_metadata() -> None:
    async with _faked({"tools/list": (_answer(2, {"tools": []}),)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            await client.request("tools/list", {"_meta": {"x.example/k": 1}})

    expected: dict[str, Any] = {
        MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
        MCP_META_CLIENT_CAPABILITIES: {},
        MCP_META_CLIENT_INFO: {"name": "draive", "version": version("draive")},
    }
    assert _sent_meta(server, 0) == expected
    assert _sent_meta(server, 1) == {**expected, "x.example/k": 1}


# --- FR-11: result types ---


@pytest.mark.asyncio
async def test_result_without_result_type_is_complete() -> None:
    async with _faked({"tools/list": (_answer(2, {"tools": []}),)}) as (url, _):
        client = MCPClient.streamable_http(url=url)
        async with client:
            assert await client.request("tools/list", {}) == {"tools": ()}


@pytest.mark.parametrize("result_type", ["task", 1, None])
@pytest.mark.asyncio
async def test_unrecognized_result_type_is_invalid(result_type: BasicValue) -> None:
    answer = _answer(2, {"resultType": result_type, "content": []})
    async with _faked({"tools/call": (answer,)}) as (url, _):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPInvalidMessage):
                await client.request("tools/call", {"name": "t", "arguments": {}})


@pytest.mark.asyncio
async def test_unrecognized_result_type_is_returned_by_the_raw_request() -> None:
    answer = _answer(2, {"resultType": "task", "task": {"taskId": "t1"}})
    async with _faked({"tools/call": (answer,)}) as (url, _):
        client = MCPClient.streamable_http(url=url)
        async with client:
            result = await client.__mcp_session__().raw_request("tools/call", {"name": "t"})

    assert result == {"resultType": "task", "task": {"taskId": "t1"}}


# --- FR-28, FR-29: input-required results ---


@pytest.mark.parametrize("method", ["tools/call", "resources/read"])
@pytest.mark.asyncio
async def test_state_only_input_required_result_is_retried(method: str) -> None:
    params: dict[str, BasicValue] = (
        {"name": "t", "arguments": {"a": 1}} if method == "tools/call" else {"uri": "u"}
    )
    script = (
        _answer(2, {"resultType": "input_required", "requestState": "s1"}),
        _answer(3, {"resultType": "complete", "value": "done"}),
    )
    async with _faked({method: script}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            result = await client.request(method, params)

    assert result == {"resultType": "complete", "value": "done"}
    first, second = (recorded.json for recorded in server.requests[1:])
    assert isinstance(first, Mapping)
    assert isinstance(second, Mapping)
    assert first["id"] != second["id"]
    assert {key: value for key, value in first["params"].items() if key != "_meta"} == params
    assert {key: value for key, value in second["params"].items() if key != "_meta"} == {
        **params,
        "requestState": "s1",
    }


@pytest.mark.asyncio
async def test_request_state_of_each_round_is_echoed() -> None:
    script = (
        _answer(2, {"resultType": "input_required", "requestState": "s1"}),
        _answer(3, {"resultType": "input_required", "requestState": "s2"}),
        _answer(4, {"content": []}),
    )
    async with _faked({"tools/call": script}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            await client.request("tools/call", {"name": "t"})

    states = []
    for recorded in server.requests[1:]:
        assert isinstance(recorded.json, Mapping)
        states.append(recorded.json["params"].get("requestState"))

    assert states == [None, "s1", "s2"]


@pytest.mark.asyncio
async def test_input_required_without_end_fails_after_the_retry_limit() -> None:
    # the fake answers with fixed IDs: each answer names the ID its round gets
    script = tuple(
        _answer(request_id, {"resultType": "input_required", "requestState": "s"})
        for request_id in range(2, 11)
    )
    async with _faked({"tools/call": script}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPInvalidMessage, match="after 8 retries"):
                await client.request("tools/call", {"name": "t"})

    assert _methods(server) == ["server/discover", *["tools/call"] * 9]


@pytest.mark.parametrize(
    "answer",
    [
        {
            "resultType": "input_required",
            "inputRequests": {"e": {"method": "elicitation/create", "params": {}}},
        },
        {
            "resultType": "input_required",
            "inputRequests": {"e": {"method": "elicitation/create", "params": {}}},
            "requestState": "s1",
        },
        {"resultType": "input_required"},
        {"resultType": "input_required", "requestState": 7},
    ],
)
@pytest.mark.asyncio
async def test_input_required_with_input_requests_or_without_state_is_invalid(
    answer: Mapping[str, Any],
) -> None:
    async with _faked({"tools/call": (_answer(2, answer),)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPInvalidMessage):
                await client.request("tools/call", {"name": "t"})

    assert _methods(server) == ["server/discover", "tools/call"]


@pytest.mark.asyncio
async def test_input_required_of_a_method_without_request_state_is_invalid() -> None:
    answer = _answer(2, {"resultType": "input_required", "requestState": "s1"})
    async with _faked({"tools/list": (answer,)}) as (url, server):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPInvalidMessage):
                await client.request("tools/list", {})

    assert _methods(server) == ["server/discover", "tools/list"]


# --- FR-27, FR-141, FR-142: subscriptions ---


@pytest.mark.asyncio
async def test_listen_yields_the_notifications_of_its_subscription() -> None:
    frames = (
        _tagged("notifications/resources/updated", 2, uri="early"),  # before the acknowledgement
        _tagged("notifications/subscriptions/acknowledged", 2, notifications={}),
        _tagged("notifications/resources/updated", 2, uri="a"),
        _tagged("notifications/resources/updated", 9, uri="other"),
        _tagged("notifications/resources/updated", "2", uri="string"),
        _tagged("notifications/resources/updated", True, uri="bool"),
        SseFrame(data=json.dumps({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})),
        _tagged("notifications/resources/updated", 2),  # malformed: no uri
        _tagged("notifications/resources/updated", 2, uri="b"),
    )
    async with _faked({"subscriptions/listen": (Sse(frames=frames, stay_open=True),)}) as (
        url,
        server,
    ):
        client = MCPClient.streamable_http(url=url)
        async with client:
            received: list[MCPServerNotification] = []
            async with client.listen(
                MCPSubscriptionFilter(resource_subscriptions=("a", "b"))
            ) as stream:
                async for notification in stream:
                    received.append(notification)
                    if len(received) == 2:
                        break

            assert received == [
                MCPResourceUpdatedNotification(method="notifications/resources/updated", uri="a"),
                MCPResourceUpdatedNotification(method="notifications/resources/updated", uri="b"),
            ]
            await asyncio.wait_for(server.disconnected.wait(), 1.0)

    listen = server.requests[1].json
    assert isinstance(listen, Mapping)
    assert listen["params"]["notifications"] == {"resourceSubscriptions": ["a", "b"]}
    assert MCP_META_CLIENT_CAPABILITIES in listen["params"]["_meta"]


@pytest.mark.asyncio
async def test_listen_ends_without_raising_when_the_server_ends_the_subscription() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as url:
        client = MCPClient.streamable_http(url=url)
        async with client:
            async with client.listen(MCPSubscriptionFilter(tools_list_changed=True)) as stream:
                received = [notification async for notification in stream]

    assert received == []


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (_failure(2, -32602), MCPProtocolError),
        (_failure(2, -32022, {"supported": ["2027-01-01"]}), MCPIncompatiblePeer),
    ],
)
@pytest.mark.asyncio
async def test_listen_raises_the_error_answering_it(
    answer: Respond,
    error: type[MCPException],
) -> None:
    async with _faked({"subscriptions/listen": (answer,)}) as (url, _):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(error):
                async with client.listen(MCPSubscriptionFilter()):
                    pytest.fail("entered a failed subscription")


@pytest.mark.asyncio
async def test_listen_ended_before_its_acknowledgement_is_invalid() -> None:
    ended = Sse(frames=(SseFrame(data=json.dumps({"jsonrpc": "2.0", "id": 2, "result": {}})),))
    async with _faked({"subscriptions/listen": (ended,)}) as (url, _):
        client = MCPClient.streamable_http(url=url)
        async with client:
            with pytest.raises(MCPInvalidMessage, match="before acknowledging"):
                async with client.listen(MCPSubscriptionFilter()):
                    pytest.fail("entered an unacknowledged subscription")


@pytest.mark.asyncio
async def test_silent_subscription_ends_with_connection_error() -> None:
    acknowledged = Sse(
        frames=(_tagged("notifications/subscriptions/acknowledged", 2),), stay_open=True
    )
    async with _faked({"subscriptions/listen": (acknowledged,)}) as (url, _):
        client = MCPClient.streamable_http(url=url, keep_alive_interval=0.1)
        async with client:
            async with client.listen(MCPSubscriptionFilter()) as stream:
                with pytest.raises(MCPConnectionError):
                    await anext(stream)
