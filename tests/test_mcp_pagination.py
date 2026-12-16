import asyncio
import json
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest

from draive import Pagination
from draive.mcp.client import MCPClient, MCPClients
from draive.mcp.types import MCP_PROTOCOL_VERSION, MCP_RESOURCE_PAGE_CACHE_LIMIT, MCPTimeout
from tests._mcp_http import Message, Receive, Scope, Send, serve

type _Pages = Mapping[str | None, tuple[tuple[str, ...], str | None]]


@dataclass(eq=False, slots=True)
class _PagedServer:
    """An MCP server answering list requests by their cursor, recording the cursors."""

    tools: _Pages = field(default_factory=dict[str | None, tuple[tuple[str, ...], str | None]])
    resources: _Pages = field(default_factory=dict[str | None, tuple[tuple[str, ...], str | None]])
    ttl_ms: int | None = None
    cursors: dict[str, list[str | None]] = field(default_factory=dict[str, list[str | None]])

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        body: bytes = b""
        while True:
            message: Message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break

        request: Any = json.loads(body)
        method: str = request["method"]
        cursor: str | None = request["params"].get("cursor")
        self.cursors.setdefault(method, []).append(cursor)
        result: dict[str, Any]
        match method:
            case "server/discover":
                result = {
                    "supportedVersions": [MCP_PROTOCOL_VERSION],
                    "capabilities": {"tools": {}, "resources": {}},
                }

            case "tools/list":
                names, next_cursor = self.tools[cursor]
                result = self._page(
                    "tools",
                    [
                        {"name": name, "description": f"desc-{name}", "inputSchema": {}}
                        for name in names
                    ],
                    next_cursor,
                )

            case _:
                names, next_cursor = self.resources[cursor]
                result = self._page(
                    "resources",
                    [
                        {
                            "uri": f"mcp://source/{name}",
                            "name": name,
                            "description": f"desc-{name}",
                            "mimeType": "text/plain",
                        }
                        for name in names
                    ],
                    next_cursor,
                )

        response: bytes = json.dumps(
            {"jsonrpc": "2.0", "id": request["id"], "result": {"resultType": "complete", **result}}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(response)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": response})

    def _page(
        self,
        member: str,
        listed: list[Mapping[str, Any]],
        next_cursor: str | None,
    ) -> dict[str, Any]:
        page: dict[str, Any] = {member: listed}
        if next_cursor is not None:
            page["nextCursor"] = next_cursor

        if self.ttl_ms is not None:
            page["ttlMs"] = self.ttl_ms

        return page


class _Endless(Mapping[str | None, tuple[tuple[str, ...], str | None]]):
    """Pages of one item each, every page pointing to a fresh cursor."""

    def __getitem__(self, cursor: str | None) -> tuple[tuple[str, ...], str | None]:
        index: int = 0 if cursor is None else int(cursor.removeprefix("cursor-"))
        return ((f"item-{index}",), f"cursor-{index + 1}")

    def __iter__(self) -> Iterator[str | None]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


@asynccontextmanager
async def _entered(server: _PagedServer, identifier: str = "source") -> AsyncIterator[MCPClient]:
    async with serve(server) as url:
        client = MCPClient.streamable_http(identifier, url=f"{url}/mcp")
        async with client:
            yield client


@asynccontextmanager
async def _aggregated(**servers: _PagedServer) -> AsyncIterator[MCPClients]:
    async with serve(servers["a"]) as a_url, serve(servers["b"]) as b_url:
        clients = MCPClients(
            MCPClient.streamable_http("a", url=f"{a_url}/mcp"),
            MCPClient.streamable_http("b", url=f"{b_url}/mcp"),
        )
        async with clients:
            yield clients


# --- FR-19: kept from tests/test_mcp_tools.py ---


@pytest.mark.asyncio
async def test_mcp_tools_fetch_follows_pagination_cursor() -> None:
    server = _PagedServer(
        tools={
            None: (("a", "b"), "cursor-2"),
            "cursor-2": (("c",), "cursor-3"),
            "cursor-3": (("d",), None),
        }
    )
    async with _entered(server) as client:
        tools = await client.tools_fetch()

    assert [tool.name for tool in tools] == ["a", "b", "c", "d"]
    assert server.cursors["tools/list"] == [None, "cursor-2", "cursor-3"]


@pytest.mark.asyncio
async def test_mcp_tools_fetch_stops_on_repeated_cursor() -> None:
    server = _PagedServer(
        tools={
            None: (("a",), "cursor-2"),
            # a source repeating its cursor would loop forever otherwise
            "cursor-2": (("b",), "cursor-2"),
        }
    )
    async with _entered(server) as client:
        tools = await client.tools_fetch()

    assert [tool.name for tool in tools] == ["a", "b"]
    assert server.cursors["tools/list"] == [None, "cursor-2"]


@pytest.mark.asyncio
async def test_mcp_tools_fetch_stops_on_cyclic_cursors() -> None:
    server = _PagedServer(
        tools={
            None: (("a",), "cursor-2"),
            "cursor-2": (("b",), "cursor-3"),
            # cycling back to an already visited cursor can't advance any further
            "cursor-3": (("c",), "cursor-2"),
        }
    )
    async with _entered(server) as client:
        tools = await client.tools_fetch()

    assert [tool.name for tool in tools] == ["a", "b", "c"]
    assert server.cursors["tools/list"] == [None, "cursor-2", "cursor-3"]


# --- FR-62: kept from tests/test_mcp_pagination.py ---


@pytest.mark.asyncio
async def test_mcp_resources_list_defaults_to_standard_page_size() -> None:
    async with _entered(_PagedServer(resources={None: (("a", "b"), None)})) as client:
        page = await client.resources_list(None)

    assert [reference.uri for reference in page.items] == [
        "mcp://source.source/a",
        "mcp://source.source/b",
    ]
    assert page.pagination.limit == 32
    assert page.pagination.token is None


@pytest.mark.asyncio
async def test_mcp_resources_list_does_not_skip_items_with_small_limit() -> None:
    server = _PagedServer(
        resources={
            None: (("a", "b", "c"), "cursor-2"),
            "cursor-2": (("d", "e"), None),
        }
    )
    async with _entered(server) as client:
        page_1 = await client.resources_list(Pagination.of(limit=2))
        assert [reference.uri for reference in page_1.items] == [
            "mcp://source.source/a",
            "mcp://source.source/b",
        ]
        assert page_1.pagination.token is not None

        page_2 = await client.resources_list(page_1.pagination)
        assert [reference.uri for reference in page_2.items] == [
            "mcp://source.source/c",
            "mcp://source.source/d",
        ]
        assert page_2.pagination.token is not None

        page_3 = await client.resources_list(page_2.pagination)
        assert [reference.uri for reference in page_3.items] == [
            "mcp://source.source/e",
        ]
        assert page_3.pagination.token is None

    assert server.cursors["resources/list"] == [None, None, "cursor-2", "cursor-2"]


@pytest.mark.asyncio
async def test_mcp_clients_aggregate_listing_supports_continuation() -> None:
    async with _aggregated(
        a=_PagedServer(resources={None: (("a-1",), "a-next"), "a-next": (("a-2",), None)}),
        b=_PagedServer(resources={None: (("b-1",), "b-next"), "b-next": (("b-2",), None)}),
    ) as clients:
        # a client fills a page across the pages of its server, the other client waits
        page_1 = await clients.resources_list(mcp_server=None, pagination=Pagination.of(limit=2))
        assert [reference.uri for reference in page_1.items] == [
            "mcp://a.source/a-1",
            "mcp://a.source/a-2",
        ]
        assert page_1.pagination.token is not None

        page_2 = await clients.resources_list(mcp_server=None, pagination=page_1.pagination)
        assert [reference.uri for reference in page_2.items] == [
            "mcp://b.source/b-1",
            "mcp://b.source/b-2",
        ]
        assert page_2.pagination.token is None


@pytest.mark.asyncio
async def test_mcp_clients_aggregate_listing_does_not_drop_overflowing_items() -> None:
    names: tuple[str, ...] = tuple(str(index) for index in range(40))
    async with _aggregated(
        a=_PagedServer(resources={None: (names, None)}),
        b=_PagedServer(resources={None: (names, None)}),
    ) as clients:
        collected: list[str] = []
        pagination: Pagination = Pagination.of(limit=32)
        for _ in range(16):  # bounded to fail instead of looping forever
            page = await clients.resources_list(mcp_server=None, pagination=pagination)
            assert len(page.items) <= 32
            collected.extend(reference.uri for reference in page.items)
            if page.pagination.token is None:
                break

            pagination = page.pagination

        else:
            raise AssertionError("aggregate listing did not complete")

    expected: list[str] = [f"mcp://{source}.source/{name}" for source in "ab" for name in names]
    # every resource stays reachable exactly once across the whole listing
    assert len(collected) == len(set(collected))
    assert sorted(collected) == sorted(expected)


@pytest.mark.asyncio
async def test_listed_references_carry_the_metadata_of_the_server() -> None:
    async with _entered(_PagedServer(resources={None: (("a",), None)})) as client:
        (reference,) = (await client.resources_list(None)).items

    assert reference.mime_type == "text/plain"
    assert reference.meta.get("name") == "a"
    assert reference.meta.get("description") == "desc-a"
    assert reference.meta.get("mcp_server") == "source"


@pytest.mark.asyncio
async def test_aggregate_listing_of_one_client_lists_that_client() -> None:
    async with _aggregated(
        a=_PagedServer(resources={None: (("a-1",), None)}),
        b=_PagedServer(resources={None: (("b-1",), None)}),
    ) as clients:
        page = await clients.resources_list(mcp_server="b", pagination=None)
        unknown = await clients.resources_list(mcp_server="c", pagination=None)

    assert [reference.uri for reference in page.items] == ["mcp://b.source/b-1"]
    assert unknown.items == ()


@pytest.mark.asyncio
async def test_a_page_of_no_items_requests_nothing() -> None:
    server = _PagedServer(resources={None: (("a",), None)})
    async with _entered(server) as client:
        page = await client.resources_list(Pagination.of(limit=0))

    assert page.items == ()
    assert page.pagination.token is None
    assert "resources/list" not in server.cursors


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["mcp:not-base64!", "mcp:e30=", "server-cursor"])
async def test_tokens_the_client_did_not_issue_are_server_cursors(token: str) -> None:
    server = _PagedServer(resources={token: (("a",), None)})
    async with _entered(server) as client:
        page = await client.resources_list(Pagination.of(token=token, limit=5))

    assert [reference.uri for reference in page.items] == ["mcp://source.source/a"]
    assert server.cursors["resources/list"] == [token]


@pytest.mark.asyncio
async def test_aggregate_tokens_the_clients_did_not_issue_list_from_the_start() -> None:
    async with _aggregated(
        a=_PagedServer(resources={None: (("a-1",), None)}),
        b=_PagedServer(resources={None: (("b-1",), None)}),
    ) as clients:
        page = await clients.resources_list(
            mcp_server=None,
            pagination=Pagination.of(token="mcp:e30=", limit=5),
        )

    assert [reference.uri for reference in page.items] == [
        "mcp://a.source/a-1",
        "mcp://b.source/b-1",
    ]


# --- FR-17: resources/list results by cursor ---


@pytest.mark.asyncio
async def test_a_fresh_page_is_reused_for_its_cursor() -> None:
    server = _PagedServer(
        resources={None: (("a", "b"), "cursor-2"), "cursor-2": (("c",), None)},
        ttl_ms=60_000,
    )
    async with _entered(server) as client:
        first = await client.resources_list(Pagination.of(limit=1))
        await client.resources_list(Pagination.of(limit=1))
        await client.resources_list(first.pagination)
        await client.resources_list(Pagination.of(token="cursor-2", limit=1))
        await client.resources_list(Pagination.of(token="cursor-2", limit=1))

    assert server.cursors["resources/list"] == [None, "cursor-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl_ms", [0, None], ids=["zero", "absent"])
async def test_a_page_without_ttl_is_never_reused(ttl_ms: int | None) -> None:
    server = _PagedServer(resources={None: (("a",), None)}, ttl_ms=ttl_ms)
    async with _entered(server) as client:
        await client.resources_list(None)
        await client.resources_list(None)

    assert server.cursors["resources/list"] == [None, None]


@pytest.mark.asyncio
async def test_listings_are_not_reused_across_clients() -> None:
    server = _PagedServer(tools={None: (("a",), None)}, ttl_ms=60_000)
    async with serve(server) as url:
        for _ in range(2):
            async with MCPClient.streamable_http("source", url=f"{url}/mcp"):
                pass

        first = MCPClient.streamable_http("first", url=f"{url}/mcp")
        second = MCPClient.streamable_http("second", url=f"{url}/mcp")
        async with first, second:
            await first.tools_fetch()
            await second.tools_fetch()

    assert server.cursors["tools/list"] == [None, None]


# --- FR-19: a listing ends within request_timeout ---


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "resources/list"])
async def test_a_listing_of_fresh_cursors_forever_times_out_in_request_timeout(
    method: str,
) -> None:
    server = _PagedServer(tools=_Endless(), resources=_Endless(), ttl_ms=60_000)
    async with serve(server) as url:
        client = MCPClient.streamable_http("source", url=f"{url}/mcp", request_timeout=0.3)
        async with client:
            started: float = time.monotonic()
            # bounded to fail instead of listing forever
            async with asyncio.timeout(5):
                with pytest.raises(MCPTimeout) as raised:
                    if method == "tools/list":
                        await client.tools_fetch()

                    else:
                        await client.resources_list(Pagination.of(limit=1_000_000_000))

            elapsed: float = time.monotonic() - started

    assert (raised.value.method, raised.value.timeout, raised.value.server) == (
        method,
        0.3,
        "source",
    )
    assert 0.3 <= elapsed < 1.5
    # every page answered in time: only the deadline over all of them ended the listing
    assert len(server.cursors[method]) > 2


@pytest.mark.asyncio
async def test_only_the_latest_pages_are_reused() -> None:
    count: int = MCP_RESOURCE_PAGE_CACHE_LIMIT + 2
    server = _PagedServer(
        resources={
            None if index == 0 else f"cursor-{index}": (
                (f"item-{index}",),
                None if index == count - 1 else f"cursor-{index + 1}",
            )
            for index in range(count)
        },
        ttl_ms=60_000,
    )
    async with _entered(server) as client:
        await client.resources_list(Pagination.of(limit=count))
        await client.resources_list(Pagination.of(limit=1))
        await client.resources_list(Pagination.of(token=f"cursor-{count - 1}", limit=1))

    # the first page fell out, the last one is still reused
    assert server.cursors["resources/list"] == [
        None,
        *(f"cursor-{index}" for index in range(1, count)),
        None,
    ]
