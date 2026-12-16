from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from draive import ctx
from draive.mcp.client import MCPClient, MCPClients
from draive.mcp.server import MCPServer
from draive.resources import Resource, ResourceContent
from draive.tools import tool
from tests._mcp_http import serve


@tool
async def noop() -> str:
    return "noop"


def _resource(uri: str) -> Resource:
    return Resource.of(ResourceContent.of(uri.encode(), mime_type="text/plain"), uri=uri)


@asynccontextmanager
async def _routing(server: MCPServer, identifier: str = "source") -> AsyncIterator[MCPClients]:
    async with serve(server.asgi(), lifespan="on") as url:
        clients = MCPClients(MCPClient.streamable_http(identifier, url=f"{url}/mcp"))
        async with clients:
            yield clients


@pytest.mark.asyncio
async def test_fetching_from_a_known_client_without_resources_returns_none() -> None:
    # a client may expose tools only - asking it for a resource is not an error
    async with _routing(MCPServer(name="s", version="1", tools=[noop])) as clients:
        assert await clients.resource_fetch("mcp://source/details") is None
        assert await clients.resource_fetch("mcp://source.item/details") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri",
    [
        "mcp://unknown/details",
        "mcp://unknown.item/details",
        "mcp://other.source/details",
        "relative/details",
        "",
    ],
)
async def test_fetching_from_an_unknown_source_returns_none(uri: str) -> None:
    server = MCPServer(name="s", version="1", resources=[_resource("notes:///details")])
    async with _routing(server) as clients:
        assert await clients.resource_fetch(uri) is None


@pytest.mark.asyncio
async def test_unknown_source_is_logged_escaped_and_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []

    def log_warning(message: str, *args: Any, **_: Any) -> None:
        warnings.append(message % args)

    monkeypatch.setattr(ctx, "log_warning", log_warning)
    server = MCPServer(name="s", version="1", resources=[_resource("notes:///details")])
    async with _routing(server) as clients:
        uri = "mcp://unknown/x\nERROR forged line" + "x" * 500
        assert await clients.resource_fetch(uri) is None

    (warning,) = warnings
    assert "\n" not in warning
    assert "x\\nERROR forged line" in warning
    assert len(warning) < 500


@pytest.mark.asyncio
async def test_fetching_routes_the_client_identifier() -> None:
    server = MCPServer(name="s", version="1", resources=[_resource("notes:///details")])
    async with _routing(server) as clients:
        content = await clients.resource_fetch("notes://source/details")

    assert isinstance(content, ResourceContent)
    assert content.to_bytes() == b"notes:///details"


@pytest.mark.asyncio
async def test_fetching_routes_a_dotted_prefix_to_its_client() -> None:
    # servers scope their resource identifiers under a dotted prefix
    server = MCPServer(name="s", version="1", resources=[_resource("mcp://item/details")])
    async with _routing(server) as clients:
        content = await clients.resource_fetch("mcp://source.item/details")

    assert isinstance(content, ResourceContent)
    assert content.to_bytes() == b"mcp://item/details"


@pytest.mark.asyncio
async def test_listed_resources_of_several_clients_route_back() -> None:
    first = MCPServer(name="a", version="1", resources=[_resource("notes:///a")])
    second = MCPServer(name="b", version="1", resources=[_resource("notes:///b")])
    async with serve(first.asgi(), lifespan="on") as a, serve(second.asgi(), lifespan="on") as b:
        clients = MCPClients(
            MCPClient.streamable_http("a", url=f"{a}/mcp"),
            MCPClient.streamable_http("b", url=f"{b}/mcp"),
        )
        async with clients:
            page = await clients.resources_list(pagination=None)
            fetched = [await clients.resource_fetch(reference.uri) for reference in page.items]

    assert [reference.uri for reference in page.items] == ["notes://a/a", "notes://b/b"]
    assert [content.to_bytes() for content in fetched if isinstance(content, ResourceContent)] == [
        b"notes:///a",
        b"notes:///b",
    ]


@pytest.mark.parametrize(
    ("netloc", "expected"),
    [
        ("source", "source"),
        ("source.item", "source"),
        ("source.item.nested", "source"),
        ("unknown", None),
        ("unknown.item", None),
        ("other.source", None),
        ("", None),
    ],
)
def test_client_identifier_is_resolved_only_for_known_clients(
    netloc: str,
    expected: str | None,
) -> None:
    clients = MCPClients(MCPClient.streamable_http("source", url="http://127.0.0.1:1/mcp"))
    uri = f"mcp://{netloc}/details" if netloc else "relative/details"

    assert clients._client_identifier_for_uri(uri) == expected  # pyright: ignore[reportPrivateUsage]
