from collections.abc import AsyncGenerator, Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import pytest
from haiway import BasicValue

from draive.mcp.extensions import MCPServerExtension
from draive.mcp.server import MCPServer
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SERVER_INFO,
    MCP_PROTOCOL_VERSION,
)
from draive.resources import Resource, ResourceContent
from draive.resources.template import resource
from draive.tools import tool
from tests._mcp_http import request, serve


@resource(uri_template="https://api.example.com/users/{user_id}")
async def user_resource(user_id: str) -> ResourceContent:
    return ResourceContent.of(f"user:{user_id}".encode(), mime_type="text/plain")


@tool
async def add(a: int, b: int) -> str:
    """Add two numbers."""

    return str(a + b)


@asynccontextmanager
async def _served(server: MCPServer) -> AsyncGenerator[str]:
    async with serve(server.asgi(), lifespan="on") as url:
        yield f"{url}/mcp"


async def _discover(server: MCPServer) -> Mapping[str, Any]:
    async with _served(server) as url:
        response = await request(
            "POST",
            url,
            headers=[
                ("Content-Type", "application/json"),
                ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
                ("Mcp-Method", "server/discover"),
            ],
            body={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
                        MCP_META_CLIENT_CAPABILITIES: {},
                    }
                },
            },
        )

    assert response.status == 200
    assert isinstance(response.json, Mapping)
    message: Mapping[str, Any] = response.json
    result: Mapping[str, Any] = message["result"]
    return result


def _extension(identifier: str, settings: Mapping[str, BasicValue]) -> MCPServerExtension:
    return MCPServerExtension(
        identifier=identifier,
        settings=settings,
        unsupported="core",
        methods={},
        wrapping={},
        subscription_members=(),
    )


# --- FR-12, FR-16: server/discover ---


@pytest.mark.asyncio
async def test_discover_answers_versions_capabilities_instructions_and_cache_fields() -> None:
    result = await _discover(
        MCPServer(name="s", version="1", title="S", tools=[add], instructions="use t")
    )

    assert result == {
        "supportedVersions": [MCP_PROTOCOL_VERSION],
        "capabilities": {"tools": {}},
        "instructions": "use t",
        "ttlMs": 0,
        "cacheScope": "private",
        "resultType": "complete",
        "_meta": {MCP_META_SERVER_INFO: {"name": "s", "version": "1", "title": "S"}},
    }


@pytest.mark.asyncio
async def test_discover_without_instructions_or_version() -> None:
    result = await _discover(MCPServer(name="s"))

    assert "instructions" not in result
    assert result["_meta"] == {MCP_META_SERVER_INFO: {"name": "s", "version": ""}}


# --- FR-57, FR-148, FR-26: declared capabilities ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "resources", "expected"),
    [
        ((), (), {}),
        ((add,), (), {"tools": {}}),
        ((), (user_resource,), {"resources": {}}),
        (
            (),
            (Resource.of(b"x", uri="https://api.example.com/x", mime_type="text/plain"),),
            {"resources": {}},
        ),
        ((add,), (user_resource,), {"tools": {}, "resources": {}}),
        # a generator is truthy even when it yields nothing
        ((), (element for element in ()), {}),
    ],
    ids=["nothing", "tools", "templates", "resource", "both", "exhausted_resources"],
)
async def test_capabilities_follow_the_configured_features(
    tools: Iterable[Any],
    resources: Iterable[Any],
    expected: Mapping[str, Any],
) -> None:
    result = await _discover(MCPServer(name="s", tools=tools, resources=resources))

    # neither listChanged nor subscribe, and no logging, prompts, completions or experimental
    assert result["capabilities"] == expected


# --- FR-66: advertised extensions ---


@pytest.mark.asyncio
async def test_registered_extensions_are_advertised() -> None:
    server = MCPServer(name="s", tools=[add])
    server._extensions = (  # pyright: ignore[reportPrivateUsage]
        _extension("x.example/e", {"a": True}),
        _extension("x.example/f", {}),
    )

    result = await _discover(server)

    assert result["capabilities"] == {
        "tools": {},
        "extensions": {"x.example/e": {"a": True}, "x.example/f": {}},
    }


# --- construction ---


def test_resource_without_resource_content_is_rejected() -> None:
    with pytest.raises(ValueError):
        MCPServer(
            name="s",
            resources=[Resource.of((), uri="https://api.example.com/x")],
        )


def test_message_limit_below_minimum_is_rejected() -> None:
    with pytest.raises(ValueError):
        MCPServer(name="s", message_limit=1023)
