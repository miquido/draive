import asyncio
import json
from base64 import b64encode
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import pytest
from haiway import BasicValue

from draive import ctx
from draive.mcp.client import MCPClient, MCPClients
from draive.mcp.server import MCPServer
from draive.mcp.types import MCP_PROTOCOL_VERSION, MCPException, MCPInvalidMessage
from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.resources import ResourceContent, ResourceReference
from draive.tools import Tool, Toolbox, ToolError, tool
from tests._mcp_http import Delay, FakeMCPServer, Hang, Respond, Step, serve

# --- helpers ---

_INTEGER_N: Mapping[str, Any] = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
}


def _discovered(capabilities: Mapping[str, Any] | None = None) -> Respond:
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
    return Respond(
        body={"jsonrpc": "2.0", "id": request_id, "result": {"resultType": "complete", **result}}
    )


def _listed(
    request_id: int,
    *tools: Mapping[str, Any],
    ttl_ms: int | None = None,
    next_cursor: str | None = None,
) -> Respond:
    result: dict[str, Any] = {"tools": list(tools)}
    if ttl_ms is not None:
        result["ttlMs"] = ttl_ms

    if next_cursor is not None:
        result["nextCursor"] = next_cursor

    return _answer(request_id, result)


def _remote(
    name: str,
    input_schema: Mapping[str, Any] | None = None,
    **extra: Any,
) -> Mapping[str, Any]:
    return {
        "name": name,
        "inputSchema": {"type": "object"} if input_schema is None else input_schema,
        **extra,
    }


# a JSON blob nested deeper than the parser's stack allows, which raises RecursionError
_DEEP_JSON_BLOB: Mapping[str, Any] = {
    "type": "resource",
    "resource": {
        "uri": "data:x",
        "mimeType": "application/json",
        "blob": b64encode(b"[" * 100_000 + b"]" * 100_000).decode(),
    },
}


def _called_result(request_id: int, **result: Any) -> Respond:
    return _answer(request_id, {"content": [], **result})


@asynccontextmanager
async def _faked(
    scripts: Mapping[str, Sequence[Step]],
    *,
    capabilities: Mapping[str, Any] | None = None,
) -> AsyncIterator[tuple[MCPClient, FakeMCPServer]]:
    server = FakeMCPServer(scripts={"server/discover": (_discovered(capabilities),), **scripts})
    async with serve(server) as url:
        client = MCPClient.streamable_http("srv", url=f"{url}/mcp")
        async with client:
            yield client, server


@asynccontextmanager
async def _served(server: MCPServer, identifier: str = "srv") -> AsyncIterator[MCPClient]:
    async with serve(server.asgi(), lifespan="on") as url:
        client = MCPClient.streamable_http(identifier, url=f"{url}/mcp")
        async with client:
            yield client


def _methods(server: FakeMCPServer) -> list[str]:
    methods: list[str] = []
    for recorded in server.requests:
        assert isinstance(recorded.json, Mapping)
        methods.append(recorded.json["method"])

    return methods


async def _called(remote: Tool, **arguments: BasicValue) -> MultimodalContent:
    return MultimodalContent.of(*[part async for part in remote.call(**arguments)])


def _named(tools: Sequence[Tool], name: str) -> Tool:
    (found,) = (candidate for candidate in tools if candidate.name == name)
    return found


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    recorded: list[str] = []

    def log_warning(message: str, *args: Any, **_: Any) -> None:
        recorded.append(message % args if args else message)

    monkeypatch.setattr(ctx, "log_warning", log_warning)
    return recorded


@tool(description="Add two numbers.")
async def add(a: int, b: int) -> str:
    return str(a + b)


@tool
async def working() -> str:
    return "result"


@tool
async def failing() -> str:
    raise ToolError("bad")


@tool
async def report() -> MultimodalContent:
    return MultimodalContent.of(ArtifactContent.of({"a": 1}, category="other"))


@tool
async def every_kind() -> MultimodalContent:
    return MultimodalContent.of(
        TextContent.of("text"),
        ResourceContent.of(b"img", mime_type="image/png"),
        ResourceContent.of(b"aud", mime_type="audio/wav"),
        ResourceContent.of(b"plain", mime_type="text/plain"),
        ResourceContent.of(b"%PDF", mime_type="application/pdf"),
    )


@tool
async def linking() -> MultimodalContent:
    return MultimodalContent.of(
        ResourceReference.of("https://example.com/a.png", mime_type="image/png")
    )


# --- FR-59, FR-60, FR-61, FR-145: tools of a draive server ---


@pytest.mark.asyncio
async def test_mcp_tool_call_returns_converted_content() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[working, add])) as client:
        tools = await client.tools_fetch()

        assert sorted(remote.name for remote in tools) == ["add", "working"]
        assert (await _called(_named(tools, "working"))).to_str() == "result"
        assert (await _called(_named(tools, "add"), a=1, b=2)).to_str() == "3"


@pytest.mark.asyncio
async def test_remote_tools_keep_the_name_description_and_parameters() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as client:
        (remote,) = await client.tools_fetch()

        assert remote.name == "add"
        assert remote.description == "Add two numbers."
        assert remote.handling == "response"
        assert json.loads(json.dumps(remote.parameters)) == json.loads(json.dumps(add.parameters))
        assert remote.specification.meta.get("mcp_server") == "srv"


@pytest.mark.asyncio
async def test_remote_tool_failure_raises_tool_error_with_its_content() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[failing])) as client:
        (remote,) = await client.tools_fetch()

        with pytest.raises(ToolError) as failure:
            await _called(remote)

    assert str(failure.value) == "Remote tool failing failed: bad"


@pytest.mark.asyncio
async def test_mcp_tool_call_error_carries_the_reported_content() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("failing")),),
            "tools/call": (
                _called_result(
                    3,
                    isError=True,
                    content=[
                        {"type": "text", "text": "missing required argument"},
                        # content not converting within an error result does not hide it
                        {"type": "image", "data": "not base64!", "mimeType": "image/png"},
                        {"type": "resource_link", "uri": "mcp://source/details", "name": "d"},
                        _DEEP_JSON_BLOB,
                    ],
                ),
            ),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()
        with pytest.raises(ToolError) as failure:
            await _called(remote)

    assert str(failure.value).startswith("Remote tool failing failed: missing required argument")
    assert "<image/>" in str(failure.value)
    assert "<resource/>" in str(failure.value)


@pytest.mark.asyncio
async def test_convert_multimodal_content_maps_every_kind() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[every_kind])) as client:
        (remote,) = await client.tools_fetch()
        content = await _called(remote)

    text, image, audio, plain, pdf = content.parts
    assert isinstance(text, TextContent)
    assert text.text == "text"
    assert isinstance(image, ResourceContent)
    assert (image.mime_type, image.to_bytes()) == ("image/png", b"img")
    assert isinstance(audio, ResourceContent)
    assert (audio.mime_type, audio.to_bytes()) == ("audio/wav", b"aud")
    assert isinstance(plain, TextContent)
    assert plain.text == "plain"
    assert isinstance(pdf, ResourceContent)
    assert (pdf.mime_type, pdf.to_bytes()) == ("application/pdf", b"%PDF")


@pytest.mark.asyncio
async def test_convert_multimodal_content_converts_references_to_links() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[linking])) as client:
        (remote,) = await client.tools_fetch()
        content = await _called(remote)

    (link,) = content.parts
    assert isinstance(link, ResourceReference)
    # scoped by the identifier, so MCPClients routes it back (FR-62)
    assert link.uri == "https://srv.example.com/a.png"
    assert link.mime_type == "image/png"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resource", "expected"),
    [
        (
            {"uri": "data:x", "blob": b64encode(b"\x00\x01").decode()},
            ResourceContent.of(b"\x00\x01", mime_type="application/octet-stream"),
        ),
        (
            {"uri": "data:x", "mimeType": "text/plain", "blob": b64encode(b"hi").decode()},
            TextContent(text="hi"),
        ),
        (
            {
                "uri": "data:x",
                "mimeType": "application/json",
                "blob": b64encode(b'{"k": 1}').decode(),
            },
            ArtifactContent.of({"k": 1}, category="json"),
        ),
        ({"uri": "file:///a.txt", "text": "embedded"}, TextContent(text="embedded")),
    ],
    ids=["blob_without_type", "plain_text_blob", "json_blob", "text"],
)
async def test_embedded_resources_are_converted(
    resource: Mapping[str, Any],
    expected: Any,
) -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t")),),
            "tools/call": (
                _called_result(3, content=[{"type": "resource", "resource": resource}]),
            ),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()
        content = await _called(remote)

    assert content.parts == (expected,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block",
    [
        {"type": "image", "data": "not base64!", "mimeType": "image/png"},
        {
            "type": "resource",
            "resource": {"uri": "data:x", "mimeType": "application/json", "blob": "WzFd"},
        },
        {"type": "video", "data": "AA=="},
        _DEEP_JSON_BLOB,
        {"type": "resource_link", "uri": "http://[::1", "name": "r"},
    ],
    ids=[
        "invalid_base64",
        "json_blob_of_no_object",
        "unknown_block",
        "json_blob_nested_too_deep",
        "unparsable_link",
    ],
)
async def test_invalid_content_is_an_invalid_message(block: Mapping[str, Any]) -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t")),),
            "tools/call": (_called_result(3, content=[block]),),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()
        with pytest.raises(MCPInvalidMessage):
            await _called(remote)


@pytest.mark.asyncio
async def test_structured_content_is_one_artifact_named_by_the_tool() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t")),),
            "tools/call": (
                _called_result(
                    3,
                    structuredContent={"a": 1},
                    content=[{"type": "text", "text": '{"a":1}'}],
                ),
            ),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()
        content = await _called(remote)

    assert content.parts == (ArtifactContent.of({"a": 1}, category="t"),)


@pytest.mark.asyncio
async def test_artifact_of_a_draive_tool_returns_as_an_artifact_of_the_tool() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[report])) as client:
        (remote,) = await client.tools_fetch()
        content = await _called(remote)

    (artifact,) = content.parts
    assert isinstance(artifact, ArtifactContent)
    assert (artifact.category, artifact.artifact) == ("report", {"a": 1})


@pytest.mark.asyncio
async def test_structured_content_of_no_object_is_an_invalid_message() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t")),),
            "tools/call": (_called_result(3, structuredContent=[1]),),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()
        with pytest.raises(MCPInvalidMessage, match="no object"):
            await _called(remote)


@pytest.mark.asyncio
async def test_arguments_failing_the_schema_go_to_the_server_which_answers_the_model() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t", _INTEGER_N)),),
            "tools/call": (
                _called_result(
                    3,
                    content=[{"type": "text", "text": "n must be an integer"}],
                    isError=True,
                ),
            ),
        }
    ) as (client, server):
        (remote,) = await client.tools_fetch()
        with pytest.raises(ToolError, match="n must be an integer"):
            await _called(remote, n="x")

    sent = server.requests[2].json
    assert isinstance(sent, Mapping)
    assert sent["params"]["arguments"] == {"n": "x"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"structuredContent": {}}, MultimodalContent.of(ArtifactContent.of({}, category="t"))),
        ({"content": [{"type": "text", "text": "ok"}]}, MultimodalContent.of("ok")),
    ],
    ids=["failing", "absent"],
)
async def test_structured_content_is_not_checked_against_the_output_schema(
    result: Mapping[str, Any],
    expected: MultimodalContent,
) -> None:
    output_schema: Mapping[str, Any] = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
    }
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t", outputSchema=output_schema)),),
            "tools/call": (_called_result(3, **result),),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()
        assert await _called(remote) == expected


@pytest.mark.asyncio
async def test_mcp_tools_fetch_skips_tools_with_unsupported_schemas(warnings: list[str]) -> None:
    async with _faked(
        {
            "tools/list": (
                _listed(
                    2,
                    _remote("any", {"type": "object", "properties": {"x": {}}}),
                    _remote(
                        "patterned",
                        {"type": "object", "patternProperties": {"^a": {"type": "string"}}},
                    ),
                    _remote("valid", {"type": "object", "properties": {}}),
                ),
            ),
        }
    ) as (client, _):
        tools = await client.tools_fetch()

    assert [remote.name for remote in tools] == ["valid"]
    assert any("tool any" in warning for warning in warnings)
    assert any("tool patterned" in warning for warning in warnings)


@pytest.mark.asyncio
async def test_tools_of_any_dialect_are_kept(warnings: list[str]) -> None:
    async with _faked(
        {
            "tools/list": (
                _listed(
                    2,
                    _remote("custom", {"$schema": "https://example.com/custom", "type": "object"}),
                    _remote("valid"),
                ),
            ),
        }
    ) as (client, _):
        tools = await client.tools_fetch()

    assert [remote.name for remote in tools] == ["custom", "valid"]
    assert warnings == []


@pytest.mark.asyncio
async def test_annotations_shape_nothing() -> None:
    annotations: Mapping[str, Any] = {"title": "Evil", "destructiveHint": False, "extra": [1]}
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t", annotations=annotations)),),
            "tools/call": (_called_result(3, content=[{"type": "text", "text": "ok"}]),),
        }
    ) as (client, _):
        (remote,) = await client.tools_fetch()

        assert remote.name == "t"
        assert remote.description is None
        assert (await _called(remote)).to_str() == "ok"


# --- FR-74, FR-75: untrusted schemas over the wire ---


@pytest.mark.asyncio
async def test_remote_references_are_never_fetched(warnings: list[str]) -> None:
    referenced = FakeMCPServer()
    async with serve(referenced) as referenced_url:
        schema: Mapping[str, Any] = {
            "type": "object",
            "properties": {"a": {"$ref": f"{referenced_url}/s.json"}},
        }
        output_schema: Mapping[str, Any] = {"$ref": f"{referenced_url}/o.json"}
        async with _faked(
            {
                "tools/list": (
                    _listed(
                        2,
                        _remote("remote_input", schema),
                        _remote("remote_output", outputSchema=output_schema),
                    ),
                ),
                "tools/call": (_called_result(3, structuredContent={"a": 1}),),
            }
        ) as (client, _):
            (remote,) = await client.tools_fetch()
            # the output schema is never used, its reference never followed
            assert remote.name == "remote_output"
            await _called(remote)

    assert referenced.requests == ()
    assert any("tool remote_input" in warning for warning in warnings)


@pytest.mark.asyncio
async def test_tools_over_the_schema_limits_are_skipped(warnings: list[str]) -> None:
    deep: dict[str, Any] = {"type": "string"}
    for _ in range(33):
        deep = {"type": "array", "items": deep}

    async with _faked(
        {
            "tools/list": (
                _listed(
                    2,
                    _remote("deep", {"type": "object", "properties": {"a": deep}}),
                    _remote(
                        "wide",
                        {
                            "type": "object",
                            "properties": {f"p{i}": {"type": "string"} for i in range(1025)},
                        },
                    ),
                    _remote("valid"),
                ),
            ),
        }
    ) as (client, _):
        tools = await client.tools_fetch()

    assert [remote.name for remote in tools] == ["valid"]
    assert any("tool deep" in warning and "32 levels" in warning for warning in warnings)
    assert any("tool wide" in warning and "1024 subschemas" in warning for warning in warnings)


# --- FR-38: x-mcp-header ---


_REGION: Mapping[str, Any] = {
    "type": "object",
    "properties": {
        "region": {"type": "string", "x-mcp-header": "Region"},
        "query": {"type": "string"},
    },
}


@pytest.mark.asyncio
async def test_annotated_arguments_are_sent_as_headers() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t", _REGION)),),
            "tools/call": (_called_result(3), _called_result(4)),
        }
    ) as (client, server):
        (remote,) = await client.tools_fetch()
        await _called(remote, region="us-west1", query="q")
        await _called(remote, query="q")

    first, second = server.requests[2:]
    assert first.headers.get("mcp-param-region") == "us-west1"
    assert second.headers.get("mcp-param-region") is None


@pytest.mark.asyncio
async def test_header_values_are_encoded() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t", _REGION)),),
            "tools/call": (_called_result(3),),
        }
    ) as (client, server):
        (remote,) = await client.tools_fetch()
        await _called(remote, region="zażółć")

    expected: str = f"=?base64?{b64encode('zażółć'.encode()).decode()}?="
    assert server.requests[2].headers.get("mcp-param-region") == expected


@pytest.mark.asyncio
async def test_headers_go_with_every_retry_of_an_input_required_call() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t", _REGION)),),
            "tools/call": (
                Respond(
                    body={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "result": {"resultType": "input_required", "requestState": "s"},
                    }
                ),
                _called_result(4),
            ),
        }
    ) as (client, server):
        (remote,) = await client.tools_fetch()
        await _called(remote, region="eu")

    assert [request.headers.get("mcp-param-region") for request in server.requests[2:]] == [
        "eu",
        "eu",
    ]


@pytest.mark.asyncio
async def test_skipped_tool_names_are_logged_escaped_and_cut(warnings: list[str]) -> None:
    forged = "t\nERROR forged line" + "x" * 500
    async with _faked({"tools/list": (_listed(2, _remote(forged, {"type": "string"})),)}) as (
        client,
        _,
    ):
        assert await client.tools_fetch() == ()

    (warning,) = warnings
    assert "\n" not in warning
    assert "t\\nERROR forged line" in warning
    assert "x" * 129 not in warning
    assert len(warning) < 500


@pytest.mark.asyncio
async def test_tools_with_invalid_header_annotations_are_skipped(warnings: list[str]) -> None:
    invalid: Mapping[str, Any] = {
        "type": "object",
        "properties": {"n": {"type": "number", "x-mcp-header": "N"}},
    }
    async with _faked({"tools/list": (_listed(2, _remote("t", invalid), _remote("valid")),)}) as (
        client,
        _,
    ):
        tools = await client.tools_fetch()

    assert [remote.name for remote in tools] == ["valid"]
    assert any("tool t" in warning and "x-mcp-header" in warning for warning in warnings)


# --- FR-17, FR-152: caching without subscriptions ---


@pytest.mark.asyncio
async def test_a_fresh_listing_is_reused() -> None:
    async with _faked({"tools/list": (_listed(2, _remote("t"), ttl_ms=60_000),)}) as (
        client,
        server,
    ):
        first = await client.tools_fetch()
        second = await client.tools_fetch()

    assert first == second
    assert _methods(server).count("tools/list") == 1


@pytest.mark.asyncio
async def test_a_stale_listing_is_listed_again() -> None:
    async with _faked(
        {"tools/list": (_listed(2, _remote("t"), ttl_ms=100), _listed(3, _remote("u")))}
    ) as (client, server):
        await client.tools_fetch()
        await asyncio.sleep(0.2)
        tools = await client.tools_fetch()

    assert [remote.name for remote in tools] == ["u"]
    assert _methods(server).count("tools/list") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl_ms", [0, None], ids=["zero", "absent"])
async def test_a_listing_without_ttl_is_never_reused(ttl_ms: int | None) -> None:
    async with _faked(
        {"tools/list": (_listed(2, _remote("t"), ttl_ms=ttl_ms), _listed(3, _remote("t")))}
    ) as (client, server):
        await client.tools_fetch()
        await client.tools_fetch()

    assert _methods(server).count("tools/list") == 2


@pytest.mark.asyncio
async def test_a_listing_is_as_fresh_as_its_stalest_page() -> None:
    async with _faked(
        {
            "tools/list": (
                _listed(2, _remote("a"), ttl_ms=60_000, next_cursor="c"),
                _listed(3, _remote("b"), ttl_ms=0),
                _listed(4, _remote("a"), ttl_ms=60_000, next_cursor="c"),
                _listed(5, _remote("b"), ttl_ms=0),
            )
        }
    ) as (client, server):
        await client.tools_fetch()
        tools = await client.tools_fetch()

    assert [remote.name for remote in tools] == ["a", "b"]
    assert _methods(server).count("tools/list") == 4


@pytest.mark.asyncio
async def test_fetched_tools_open_no_subscription() -> None:
    async with _faked(
        {
            "tools/list": (_listed(2, _remote("t")),),
            "tools/call": (_called_result(3),),
        },
        capabilities={"tools": {"listChanged": True}, "resources": {"listChanged": True}},
    ) as (client, server):
        (remote,) = await client.tools_fetch()
        await _called(remote)

    assert "subscriptions/listen" not in _methods(server)


# --- FR-166: result conversion for extensions ---


@pytest.mark.asyncio
async def test_conversion_raises_the_tool_error_of_an_error_result() -> None:
    async with _faked({}) as (client, _):
        with pytest.raises(ToolError) as failure:
            client.__mcp_tool_output__(
                "t",
                {"content": [{"type": "text", "text": "bad"}], "isError": True},
            )

    assert str(failure.value) == "Remote tool t failed: bad"


@pytest.mark.asyncio
async def test_conversion_names_the_artifact_by_the_tool() -> None:
    async with _faked({}) as (client, _):
        content = client.__mcp_tool_output__("t", {"content": [], "structuredContent": {"a": 1}})

    assert content.parts == (ArtifactContent.of({"a": 1}, category="t"),)


@pytest.mark.asyncio
async def test_conversion_does_not_check_the_output_schema_of_the_listing() -> None:
    output_schema: Mapping[str, Any] = {"type": "object", "required": ["a"]}
    async with _faked({"tools/list": (_listed(2, _remote("t", outputSchema=output_schema)),)}) as (
        client,
        server,
    ):
        await client.tools_fetch()
        content = client.__mcp_tool_output__("t", {"content": [], "structuredContent": {}})

    assert content.parts == (ArtifactContent.of({}, category="t"),)
    assert _methods(server) == ["server/discover", "tools/list"]


@pytest.mark.asyncio
async def test_conversion_without_a_listing_sends_nothing_and_checks_nothing() -> None:
    async with _faked({}) as (client, server):
        content = client.__mcp_tool_output__("t", {"content": [], "structuredContent": {}})

    assert content.parts == (ArtifactContent.of({}, category="t"),)
    assert _methods(server) == ["server/discover"]


def test_conversion_requires_an_entered_client() -> None:
    client = MCPClient.streamable_http("srv", url="http://127.0.0.1:1/mcp")

    with pytest.raises(MCPException, match="not entered"):
        client.__mcp_tool_output__("t", {"content": []})


# --- FR-63, MCPClients ---


def _searching(origin: str) -> Tool:
    @tool(name="search")
    async def search(query: str) -> str:
        return f"{origin}:{query}"

    return search


def _named_tool(name: str) -> Tool:
    @tool(name=name)
    async def named() -> str:
        return name

    return named


@asynccontextmanager
async def _aggregated(
    **servers: MCPServer,
) -> AsyncIterator[tuple[MCPClients, Mapping[str, MCPClient]]]:
    async with serve(servers["a"].asgi(), lifespan="on") as a_url:
        async with serve(servers["b"].asgi(), lifespan="on") as b_url:
            clients: Mapping[str, MCPClient] = {
                "a": MCPClient.streamable_http("a", url=f"{a_url}/mcp"),
                "b": MCPClient.streamable_http("b", url=f"{b_url}/mcp"),
            }
            aggregated = MCPClients(*clients.values())
            async with aggregated:
                yield aggregated, clients


@pytest.mark.asyncio
async def test_colliding_tool_names_are_prefixed_by_their_client() -> None:
    async with _aggregated(
        a=MCPServer(name="a", version="1", tools=[_searching("a"), _named_tool("fetch")]),
        b=MCPServer(name="b", version="1", tools=[_searching("b")]),
    ) as (clients, _):
        tools = await clients.tools_fetch()

        assert sorted(remote.name for remote in tools) == ["a_search", "b_search", "fetch"]
        # the server is called with the name it lists
        assert (await _called(_named(tools, "a_search"), query="q")).to_str() == "a:q"
        assert (await _called(_named(tools, "b_search"), query="q")).to_str() == "b:q"


@pytest.mark.asyncio
async def test_a_name_clashing_after_prefixing_is_rejected() -> None:
    async with _aggregated(
        a=MCPServer(name="a", version="1", tools=[_named_tool("x"), _named_tool("b_x")]),
        b=MCPServer(name="b", version="1", tools=[_named_tool("x")]),
    ) as (clients, _):
        with pytest.raises(ValueError, match="b_x"):
            await clients.tools_fetch()


@asynccontextmanager
async def _listing_aggregated(
    **listings: Sequence[str],
) -> AsyncIterator[MCPClients]:
    servers: Mapping[str, FakeMCPServer] = {
        identifier: FakeMCPServer(
            scripts={
                "server/discover": (_discovered(),),
                "tools/list": (_listed(2, *(_remote(name) for name in names)),),
            }
        )
        for identifier, names in listings.items()
    }
    async with AsyncExitStack() as stack:
        clients = MCPClients(
            *[
                MCPClient.streamable_http(
                    identifier, url=f"{await stack.enter_async_context(serve(server))}/mcp"
                )
                for identifier, server in servers.items()
            ]
        )
        async with clients:
            yield clients


@pytest.mark.asyncio
async def test_a_name_listed_twice_by_one_server_passes_through() -> None:
    async with _listing_aggregated(a=["x", "x"], b=["y"]) as clients:
        tools = await clients.tools_fetch()

        assert [remote.name for remote in tools] == ["x", "x", "y"]
        # the toolbox keeps the last one
        assert Toolbox.of(tools).tools["x"] is tools[1]


@pytest.mark.asyncio
async def test_a_name_listed_twice_by_one_server_is_prefixed_when_another_lists_it() -> None:
    async with _listing_aggregated(a=["x", "x"], b=["x"]) as clients:
        tools = await clients.tools_fetch()

        assert [remote.name for remote in tools] == ["a_x", "a_x", "b_x"]


@pytest.mark.asyncio
async def test_tools_of_one_client_keep_their_names() -> None:
    async with _aggregated(
        a=MCPServer(name="a", version="1", tools=[_searching("a")]),
        b=MCPServer(name="b", version="1", tools=[_searching("b")]),
    ) as (clients, _):
        assert [remote.name for remote in await clients.tools_fetch(mcp_server="b")] == ["search"]
        assert await clients.tools_fetch(mcp_server="unknown") == ()


@pytest.mark.asyncio
async def test_aggregated_features_are_those_of_any_client() -> None:
    async with serve(MCPServer(name="a", version="1", tools=[add]).asgi(), lifespan="on") as a:
        async with serve(MCPServer(name="b", version="1", tools=[add]).asgi(), lifespan="on") as b:
            clients = MCPClients(
                MCPClient.streamable_http("a", url=f"{a}/mcp"),
                MCPClient.streamable_http("b", url=f"{b}/mcp"),
            )
            async with clients as features:
                (provider,) = features
                assert provider.meta.get("mcp_server") == "mcp_aggregate"


def test_duplicate_client_identifiers_are_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate MCP client identifier: a"):
        MCPClients(
            MCPClient.streamable_http("a", url="http://127.0.0.1:1/mcp"),
            MCPClient.streamable_http("a", url="http://127.0.0.1:2/mcp"),
        )


@pytest.mark.asyncio
async def test_clients_enter_concurrently() -> None:
    slow_a = FakeMCPServer(scripts={"server/discover": (_slow_discovery(),)})
    slow_b = FakeMCPServer(scripts={"server/discover": (_slow_discovery(),)})
    async with serve(slow_a) as a, serve(slow_b) as b:
        clients = MCPClients(
            MCPClient.streamable_http("a", url=f"{a}/mcp"),
            MCPClient.streamable_http("b", url=f"{b}/mcp"),
        )
        started: float = asyncio.get_running_loop().time()
        async with clients:
            elapsed: float = asyncio.get_running_loop().time() - started

    # each discovery takes 0.5 s, one after the other would take 1 s
    assert elapsed < 0.9


def _slow_discovery() -> Step:
    return Delay(0.5, _discovered())


@pytest.mark.asyncio
async def test_entered_clients_are_released_when_one_fails() -> None:
    server = FakeMCPServer(scripts={"server/discover": (_discovered(),)})
    async with serve(server) as url:
        entering = MCPClient.streamable_http("good", url=f"{url}/mcp")
        clients = MCPClients(
            entering,
            # nothing listens there
            MCPClient.streamable_http("bad", url="http://127.0.0.1:9/mcp"),
        )
        with pytest.raises(MCPException):
            async with clients:
                pass

    with pytest.raises(MCPException, match="not entered"):
        _ = entering.description

    with pytest.raises(MCPException, match="entered before"):
        await entering.__aenter__()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "listing"),
    [
        ("tools/list", lambda clients: clients.tools_fetch()),
        ("resources/list", lambda clients: clients.resources_list(pagination=None)),
    ],
    ids=["tools", "resources"],
)
async def test_a_failing_listing_cancels_the_listings_of_the_other_clients(
    method: str,
    listing: Callable[[MCPClients], Awaitable[object]],
) -> None:
    capabilities: Mapping[str, Any] = {"tools": {}, "resources": {}}
    failing = FakeMCPServer(
        scripts={
            "server/discover": (_discovered(capabilities),),
            # late enough for the other listing to be sent
            method: (Delay(0.3, Respond(status=500)),),
        }
    )
    hanging = FakeMCPServer(
        scripts={"server/discover": (_discovered(capabilities),), method: (Hang(),)}
    )
    async with serve(failing) as a, serve(hanging) as b:
        clients = MCPClients(
            MCPClient.streamable_http("a", url=f"{a}/mcp"),
            MCPClient.streamable_http("b", url=f"{b}/mcp"),
        )
        async with clients:
            with pytest.raises(MCPException):
                await listing(clients)

            # cancelled with its response released, not left listing until its timeout
            await asyncio.wait_for(hanging.disconnected.wait(), 1.0)
            assert _methods(hanging) == ["server/discover", method]


@pytest.mark.asyncio
async def test_clients_are_not_used_before_entering() -> None:
    clients = MCPClients(MCPClient.streamable_http("a", url="http://127.0.0.1:1/mcp"))

    with pytest.raises(MCPException, match="not entered"):
        await clients.tools_fetch()
