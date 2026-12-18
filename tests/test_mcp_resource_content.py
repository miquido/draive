from base64 import b64encode
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest

from draive.mcp.client import MCPClient, MCPClients, _content_part
from draive.mcp.server import MCPServer
from draive.mcp.types import (
    MCP_PROTOCOL_VERSION,
    MCPBlobResourceContents,
    MCPInvalidMessage,
    MCPProtocolError,
    MCPResourceLink,
    MCPTextResourceContents,
)
from draive.resources import Resource, ResourceContent, ResourceReference
from tests._mcp_http import FakeMCPServer, Respond, Step, serve

# bytes whose standard base64 uses `+` and `/`, spelled `-` and `_` by the urlsafe alphabet -
# the MCP wire format is standard base64, mixing the two silently corrupts the payload
_ALPHABET_SENSITIVE = bytes([0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF])


def _client() -> MCPClient:
    return MCPClient.streamable_http("source", url="http://127.0.0.1:1/mcp")


@asynccontextmanager
async def _served(*resources: Resource) -> AsyncIterator[MCPClient]:
    server = MCPServer(name="s", version="1", resources=resources)
    async with serve(server.asgi(), lifespan="on") as url:
        client = MCPClient.streamable_http("source", url=f"{url}/mcp")
        async with client:
            yield client


@asynccontextmanager
async def _faked(
    read: Sequence[Step],
    *,
    listed: Sequence[Step] = (),
) -> AsyncIterator[tuple[MCPClient, FakeMCPServer]]:
    server = FakeMCPServer(
        scripts={
            "server/discover": (
                Respond(
                    body={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "resultType": "complete",
                            "supportedVersions": [MCP_PROTOCOL_VERSION],
                            "capabilities": {"resources": {}},
                        },
                    }
                ),
            ),
            "resources/read": read,
            "resources/list": listed,
        }
    )
    async with serve(server) as url:
        client = MCPClient.streamable_http("source", url=f"{url}/mcp")
        async with client:
            yield client, server


def _read(**result: Any) -> Respond:
    return Respond(body={"jsonrpc": "2.0", "id": 2, "result": {"resultType": "complete", **result}})


def _failed(code: int) -> Respond:
    return Respond(
        body={"jsonrpc": "2.0", "id": 2, "error": {"code": code, "message": "Resource not found"}}
    )


def test_text_resource_contents_are_encoded_not_decoded() -> None:
    # `text` holds the already decoded content while `ResourceContent.data` holds base64
    content = _client()._resource_content(
        MCPTextResourceContents(
            uri="file:///notes.txt",
            text="plain text, not base64",
            mime_type="text/plain",
        )
    )

    assert content.to_bytes() == b"plain text, not base64"
    assert content.mime_type == "text/plain"


def test_blob_resource_contents_keep_the_wire_payload() -> None:
    content = _client()._resource_content(
        MCPBlobResourceContents(
            uri="file:///payload.bin",
            blob=b64encode(_ALPHABET_SENSITIVE).decode(),
            mime_type="application/octet-stream",
        )
    )

    assert content.to_bytes() == _ALPHABET_SENSITIVE


@pytest.mark.asyncio
async def test_text_resource_round_trips_through_the_server() -> None:
    content = ResourceContent.of(b"plain text, not base64", mime_type="text/plain")
    async with _served(Resource.of(content, uri="file:///notes.txt")) as client:
        (reference,) = (await client.resources_list(None)).items
        restored = await client.resource_fetch(reference.uri)

    assert reference.uri == "file://source/notes.txt"
    assert isinstance(restored, ResourceContent)
    assert restored.data == content.data
    assert restored.mime_type == "text/plain"
    assert restored.meta.get("mcp_server") == "source"


@pytest.mark.asyncio
async def test_blob_resource_round_trips_through_the_server() -> None:
    content = ResourceContent.of(_ALPHABET_SENSITIVE, mime_type="application/octet-stream")
    async with _served(Resource.of(content, uri="file:///payload.bin")) as client:
        restored = await client.resource_fetch("file://source/payload.bin")

    assert isinstance(restored, ResourceContent)
    assert restored.to_bytes() == _ALPHABET_SENSITIVE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "",
        "abc",
        # a length which is not a multiple of 4 breaks any base64 decoding attempt
        "Hello, world!",
        # a valid base64 string would be silently corrupted by decoding it
        "abcd",
        "zażółć gęślą jaźń",
    ],
)
async def test_text_resource_round_trip_preserves_arbitrary_text(text: str) -> None:
    content = ResourceContent.of(text.encode(), mime_type="text/plain")
    async with _served(Resource.of(content, uri="file:///notes.txt")) as client:
        restored = await client.resource_fetch("file://source/notes.txt")

    assert isinstance(restored, ResourceContent)
    assert restored.to_bytes() == text.encode()


@pytest.mark.asyncio
async def test_multi_content_read_references_are_resolvable_back() -> None:
    async with _faked(
        (
            _read(
                contents=[
                    {"uri": "file:///a.txt", "text": "a", "mimeType": "text/plain"},
                    {"uri": "file:///b.txt", "text": "b"},
                ]
            ),
        )
    ) as (client, _):
        references = await client.resource_fetch("mcp://source/multi")

    assert isinstance(references, list)
    assert [(reference.uri, reference.mime_type) for reference in references] == [
        ("file://source/a.txt", "text/plain"),
        ("file://source/b.txt", "application/octet-stream"),
    ]
    clients = MCPClients(client)
    # without the identifier those references could not be routed back to their client
    assert [
        clients._client_identifier_for_uri(reference.uri)  # pyright: ignore[reportPrivateUsage]
        for reference in references
    ] == ["source", "source"]


def test_resource_link_keeps_its_metadata_and_is_scoped() -> None:
    reference = _content_part(
        MCPResourceLink(
            type="resource_link",
            uri="https://host/report",
            name="Report",
            description="Quarterly",
            mime_type="application/pdf",
        ),
        scoped=lambda uri: f"scoped:{uri}",
    )

    assert isinstance(reference, ResourceReference)
    assert reference.uri == "scoped:https://host/report"
    assert reference.meta.name == "Report"
    assert reference.meta.description == "Quarterly"
    assert reference.mime_type == "application/pdf"


# --- FR-143: missing resources ---


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [-32002, -32602])
async def test_a_missing_resource_is_none(code: int) -> None:
    async with _faked((_failed(code),)) as (client, _):
        assert await client.resource_fetch("mcp://source/missing") is None


@pytest.mark.asyncio
async def test_a_resource_unknown_to_a_draive_server_is_none() -> None:
    content = ResourceContent.of(b"a", mime_type="text/plain")
    async with _served(Resource.of(content, uri="file:///a.txt")) as client:
        assert await client.resource_fetch("file://source/other.txt") is None


@pytest.mark.asyncio
async def test_other_errors_of_a_read_propagate() -> None:
    async with _faked((_failed(-32603),)) as (client, _):
        with pytest.raises(MCPProtocolError) as failure:
            await client.resource_fetch("mcp://source/broken")

    assert failure.value.code == -32603


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        {"contents": [{"uri": "file:///a", "blob": "not base64!"}]},
        {"contents": [{"uri": "file:///a"}]},
        {"contents": "none"},
        {"contents": [{"uri": "http://[::1", "text": "a"}, {"uri": "file:///b", "text": "b"}]},
    ],
    ids=["invalid_base64", "neither_text_nor_blob", "no_contents", "unparsable_uri_of_several"],
)
async def test_invalid_contents_are_an_invalid_message(result: Mapping[str, Any]) -> None:
    async with _faked((_read(**result),)) as (client, _):
        with pytest.raises(MCPInvalidMessage):
            await client.resource_fetch("mcp://source/a")


@pytest.mark.asyncio
async def test_a_listed_uri_which_does_not_parse_is_an_invalid_message() -> None:
    listed = Respond(
        body={
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "resultType": "complete",
                "resources": [{"uri": "http://[::1", "name": "r"}],
            },
        }
    )
    async with _faked((), listed=(listed,)) as (client, _):
        with pytest.raises(MCPInvalidMessage):
            await client.resources_list(None)


@pytest.mark.asyncio
async def test_the_restored_uri_is_sent_to_the_server() -> None:
    async with _faked((_read(contents=[]),)) as (client, server):
        assert await client.resource_fetch("notes://source/docs/a") == []

    sent: Any = server.requests[1].json
    assert sent["params"]["uri"] == "notes:///docs/a"
