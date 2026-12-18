import asyncio
import json
import logging
from base64 import b64decode, b64encode
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest
from haiway import BasicValue, Missing, Observability, ObservabilityLevel, State, ctx

from draive.mcp.extensions import MCPRequest, MCPServerExtension, MCPServing
from draive.mcp.server import MCPServer
from draive.mcp.types import (
    MCP_META_CLIENT_CAPABILITIES,
    MCP_META_PROTOCOL_VERSION,
    MCP_META_SERVER_INFO,
    MCP_META_SUBSCRIPTION_ID,
    MCP_PROTOCOL_VERSION,
    MCPClientCapabilities,
    MCPProtocolError,
    MCPServerAuthorization,
)
from draive.multimodal import ArtifactContent, MultimodalContent, TextContent
from draive.resources import ResourceContent, ResourceReference
from draive.resources.template import resource
from draive.tools import Tool, ToolError, tool
from tests._mcp_http import HTTPResult, request, send_and_disconnect, serve, stream_events

SERVER = "s"
_SECRET = "sk-secret-token-0123"
_MESSAGE = "unknown project 'Nope'"


class Principal(State):
    user: str


@tool(description="Add two numbers.")
async def add(a: int, b: int) -> str:
    return str(a + b)


@tool
async def exploding(value: str) -> str:
    raise RuntimeError(f"{_SECRET} {value}")


@tool
async def reporting(value: str) -> str:
    raise ToolError(_MESSAGE)


@tool
async def stream_reporting(value: str) -> AsyncGenerator[str]:
    yield "partial"
    raise ToolError(_MESSAGE)


@tool
async def single_artifact() -> MultimodalContent:
    return MultimodalContent.of(ArtifactContent.of({"a": 1}, category="c"))


@tool
async def two_artifacts() -> MultimodalContent:
    return MultimodalContent.of(
        ArtifactContent.of({"a": 1}, category="c"),
        ArtifactContent.of({"b": 2}, category="c"),
    )


@tool
async def every_kind() -> MultimodalContent:
    return MultimodalContent.of(
        TextContent.of("text"),
        ResourceContent.of(b"img", mime_type="image/png"),
        ResourceContent.of(b"aud", mime_type="audio/wav"),
        ResourceContent.of(b"plain", mime_type="text/plain"),
        ResourceContent.of(b"\xff\xfe", mime_type="text/plain"),
        ResourceContent.of(b"%PDF", mime_type="application/pdf"),
        ResourceReference.of("https://example.com/a.png", mime_type="image/png"),
    )


@tool
async def reading_request() -> MultimodalContent:
    mcp: MCPRequest = ctx.state(MCPRequest)
    extensions: BasicValue = (
        {} if mcp.client_capabilities.extensions is Missing else mcp.client_capabilities.extensions
    )
    return MultimodalContent.of(
        ArtifactContent.of({"method": mcp.method, "extensions": extensions}, category="r")
    )


@tool
async def reading_principal() -> str:
    return ctx.state(Principal).user


@resource(uri_template="https://api.example.com/users/{user_id}")
async def user_resource(user_id: str) -> ResourceContent:
    return ResourceContent.of(f"user:{user_id}".encode(), mime_type="text/plain")


@resource(uri_template="https://api.example.com/static")
async def static_resource() -> ResourceContent:
    return ResourceContent.of(b'{"a":1}', mime_type="application/json")


@resource(uri_template="https://api.example.com/image")
async def image_resource() -> ResourceContent:
    return ResourceContent.of(b"\x89PNG", mime_type="image/png")


@resource(uri_template="https://api.example.com/broken/{key}")
async def broken_resource(key: str) -> ResourceContent:
    raise RuntimeError(_SECRET)


# --- helpers ---

_NAMED: Mapping[str, str] = {"tools/call": "name", "resources/read": "uri"}


@asynccontextmanager
async def _served(server: MCPServer) -> AsyncIterator[str]:
    async with serve(server.asgi(), lifespan="on") as url:
        yield f"{url}/mcp"


def _headers(method: str, name: BasicValue) -> list[tuple[str, str]]:
    headers: list[tuple[str, str]] = [
        ("Content-Type", "application/json"),
        ("MCP-Protocol-Version", MCP_PROTOCOL_VERSION),
        ("Mcp-Method", method),
    ]
    if isinstance(name, str):
        headers.append(("Mcp-Name", name))

    return headers


def _body(
    method: str,
    params: Mapping[str, BasicValue],
    *,
    request_id: str | int,
    extensions: Mapping[str, BasicValue] | None,
    meta: Mapping[str, BasicValue],
) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": {
            **params,
            "_meta": {
                MCP_META_PROTOCOL_VERSION: MCP_PROTOCOL_VERSION,
                MCP_META_CLIENT_CAPABILITIES: {}
                if extensions is None
                else {"extensions": extensions},
                **meta,
            },
        },
    }


async def _post(
    url: str,
    method: str,
    params: Mapping[str, BasicValue] | None = None,
    *,
    request_id: str | int = 1,
    extensions: Mapping[str, BasicValue] | None = None,
    meta: Mapping[str, BasicValue] | None = None,
) -> HTTPResult:
    arguments: Mapping[str, BasicValue] = params or {}
    return await request(
        "POST",
        url,
        headers=_headers(method, arguments.get(_NAMED.get(method, ""))),
        body=_body(
            method,
            arguments,
            request_id=request_id,
            extensions=extensions,
            meta=meta or {},
        ),
    )


def _result(response: HTTPResult, *, request_id: str | int = 1) -> Mapping[str, Any]:
    assert response.status == 200
    assert isinstance(response.json, Mapping)
    message: Mapping[str, Any] = response.json
    assert message["id"] == request_id
    assert "error" not in message
    result: Mapping[str, Any] = message["result"]
    return result


def _error(response: HTTPResult, *, status: int) -> Mapping[str, Any]:
    assert response.status == status
    assert isinstance(response.json, Mapping)
    message: Mapping[str, Any] = response.json
    error: Mapping[str, Any] = message["error"]
    return error


def _texts(result: Mapping[str, Any]) -> list[str]:
    return [block["text"] for block in result["content"]]


async def _call(url: str, name: str, arguments: Mapping[str, BasicValue]) -> Mapping[str, Any]:
    return _result(await _post(url, "tools/call", {"name": name, "arguments": arguments}))


class Recorder:
    """A test observability recording log lines and metrics."""

    def __init__(self) -> None:
        self.logs: list[str] = []
        self.metrics: list[tuple[str, float | int, str | None, str, Mapping[str, Any]]] = []

    def observability(self) -> Observability:
        def log_recording(
            scope: Any,
            level: ObservabilityLevel,
            message: str,
            *args: Any,
            exception: BaseException | None,
        ) -> None:
            self.logs.append(message % args if args else message)
            if exception is not None:
                self.logs.append(repr(exception))

        def metric_recording(
            scope: Any,
            /,
            level: ObservabilityLevel,
            *,
            metric: str,
            value: float | int,
            unit: str | None,
            kind: str,
            attributes: Mapping[str, Any],
        ) -> None:
            self.metrics.append((metric, value, unit, kind, attributes))

        def ignored(*args: Any, **kwargs: Any) -> None:
            pass

        return Observability(
            trace_identifying=lambda scope: scope.path[0].hex,
            log_recording=log_recording,
            metric_recording=metric_recording,
            event_recording=ignored,
            attributes_recording=ignored,
            scope_entering=lambda scope, /, *, links: scope.path[0].hex,
            scope_exiting=ignored,
        )

    def mcp_metrics(
        self, metric: str
    ) -> list[tuple[float | int, str | None, str, Mapping[str, Any]]]:
        return [
            (value, unit, kind, attributes)
            for name, value, unit, kind, attributes in self.metrics
            if name == metric
        ]


def _extension(
    *,
    identifier: str = "x.example/e",
    settings: Mapping[str, BasicValue] | None = None,
    unsupported: str = "core",
    methods: Mapping[str, Callable[[MCPRequest], Awaitable[Mapping[str, BasicValue]]]]
    | None = None,
    wrapping: Mapping[
        str,
        Callable[
            [MCPRequest, Callable[[], Awaitable[Mapping[str, BasicValue]]]],
            Awaitable[Mapping[str, BasicValue]],
        ],
    ]
    | None = None,
    subscription_members: Sequence[str] = (),
) -> MCPServerExtension:
    assert unsupported in ("core", "reject")
    return MCPServerExtension(
        identifier=identifier,
        settings=settings or {},
        unsupported="core" if unsupported == "core" else "reject",
        methods=methods or {},
        wrapping=wrapping or {},
        subscription_members=subscription_members,
    )


def _extended(server: MCPServer, *extensions: MCPServerExtension) -> MCPServer:
    server._extensions = (*server._extensions, *extensions)  # pyright: ignore[reportPrivateUsage]
    return server


async def _echo(request: MCPRequest) -> Mapping[str, BasicValue]:
    return request.params


# --- FR-10: result envelope ---


@pytest.mark.asyncio
async def test_result_carries_result_type_and_server_info() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as url:
        result = _result(await _post(url, "tools/list"))

    assert result["resultType"] == "complete"
    assert result["_meta"] == {MCP_META_SERVER_INFO: {"name": "s", "version": "1"}}


# --- FR-48: tools/list ---


@pytest.mark.asyncio
async def test_tools_are_listed_sorted_by_name_with_their_schemas() -> None:
    async with _served(MCPServer(name=SERVER, tools=[reporting, add])) as url:
        result = _result(await _post(url, "tools/list"))

    assert [element["name"] for element in result["tools"]] == ["add", "reporting"]
    listed = result["tools"][0]
    assert listed["description"] == "Add two numbers."
    assert listed["inputSchema"] == {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }
    assert "outputSchema" not in listed


# --- FR-18: server pagination ---


@pytest.mark.asyncio
async def test_thousand_tools_are_listed_in_one_page() -> None:
    def numbered(number: int) -> Tool:
        async def function() -> str:
            return "x"

        return tool(function, name=f"t{number:04}")

    async with _served(MCPServer(name=SERVER, tools=[numbered(n) for n in range(1000)])) as url:
        result = _result(await _post(url, "tools/list"))

    assert len(result["tools"]) == 1000
    assert "nextCursor" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "resources/list", "resources/templates/list"])
async def test_any_cursor_is_invalid(method: str) -> None:
    server = MCPServer(name=SERVER, tools=[add], resources=[user_resource])
    async with _served(server) as url:
        error = _error(await _post(url, method, {"cursor": "bogus"}), status=400)

    assert error["code"] == -32602


# --- FR-16: cache fields ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("server/discover", {}),
        ("tools/list", {}),
        ("resources/list", {}),
        ("resources/templates/list", {}),
        ("resources/read", {"uri": "https://api.example.com/static"}),
    ],
)
async def test_cacheable_results_carry_constant_cache_fields(
    method: str,
    params: Mapping[str, BasicValue],
) -> None:
    server = MCPServer(name=SERVER, tools=[add], resources=[user_resource, static_resource])
    async with _served(server) as url:
        result = _result(await _post(url, method, params))

    assert result["ttlMs"] == 0
    assert result["cacheScope"] == "private"


# --- FR-49, FR-50, FR-51, FR-72: tools/call ---


@pytest.mark.asyncio
async def test_call_returns_the_tool_output() -> None:
    async with _served(MCPServer(name=SERVER, tools=[add])) as url:
        result = await _call(url, "add", {"a": 1, "b": 2})

    assert result["content"] == [{"type": "text", "text": "3"}]
    assert result["isError"] is False
    assert "structuredContent" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", [reporting, stream_reporting], ids=["coroutine", "generator"])
async def test_tool_error_text_reaches_the_model(failing: Tool) -> None:
    async with _served(MCPServer(name=SERVER, tools=[failing])) as url:
        result = await _call(url, failing.name, {"value": "x"})

    assert result["isError"] is True
    assert _texts(result) == [_MESSAGE]


@pytest.mark.asyncio
async def test_arbitrary_tool_failure_is_reported_by_its_type_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    async with _served(MCPServer(name=SERVER, tools=[exploding])) as url:
        result = await _call(url, "exploding", {"value": "x"})

    assert result["isError"] is True
    assert _texts(result) == ["Tool exploding call failed with RuntimeError"]
    assert any(
        "exploding" in record.getMessage() and "ToolException" in record.getMessage()
        for record in caplog.records
        if record.levelno == logging.ERROR
    )
    assert _SECRET not in caplog.text
    assert _SECRET not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("exploding", {"value": "secret-value"}),
        ("add", {"a": "secret-value", "b": 1}),
    ],
    ids=["tool_failure", "argument_error"],
)
async def test_failed_calls_log_no_argument(
    name: str,
    arguments: Mapping[str, BasicValue],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    async with _served(MCPServer(name=SERVER, tools=[add, exploding])) as url:
        result = await _call(url, name, arguments)

    assert result["isError"] is True
    assert "secret-value" not in caplog.text


@pytest.mark.asyncio
async def test_unknown_tool_is_a_protocol_error() -> None:
    async with _served(MCPServer(name=SERVER, tools=[add])) as url:
        error = _error(await _post(url, "tools/call", {"name": "x", "arguments": {}}), status=400)

    assert error["code"] == -32602
    assert error["message"] == "Unknown tool: x"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [{"arguments": {}}, {"name": None}, {"name": "add", "arguments": [1]}],
    ids=["no_name", "name_null", "arguments_not_object"],
)
async def test_malformed_call_params_are_invalid(params: Mapping[str, BasicValue]) -> None:
    async with _served(MCPServer(name=SERVER, tools=[add])) as url:
        error = _error(await _post(url, "tools/call", params), status=400)

    assert error["code"] == -32602


@pytest.mark.asyncio
async def test_invalid_arguments_are_described_to_the_model() -> None:
    async with _served(MCPServer(name=SERVER, tools=[add])) as url:
        result = await _call(url, "add", {"a": "x", "b": 1})

    assert result["isError"] is True
    assert _texts(result)[0].startswith("Invalid arguments of tool `add`")


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [{"name": "add"}, {"name": "add", "arguments": {"a": 1}}])
async def test_missing_required_arguments_are_an_error_result(
    params: Mapping[str, BasicValue],
) -> None:
    async with _served(MCPServer(name=SERVER, tools=[add])) as url:
        result = _result(await _post(url, "tools/call", params))

    assert result["isError"] is True
    assert _texts(result)[0].startswith("Invalid arguments of tool `add`")


# --- FR-52: structured content and content conversion ---


@pytest.mark.asyncio
async def test_single_artifact_is_structured_content() -> None:
    async with _served(MCPServer(name=SERVER, tools=[single_artifact])) as url:
        result = await _call(url, "single_artifact", {})
        listing = _result(await _post(url, "tools/list"))

    assert result["structuredContent"] == {"a": 1}
    assert result["content"] == [{"type": "text", "text": '{"a":1}'}]
    assert "outputSchema" not in listing["tools"][0]


@pytest.mark.asyncio
async def test_several_artifacts_are_text_without_structured_content() -> None:
    async with _served(MCPServer(name=SERVER, tools=[two_artifacts])) as url:
        result = await _call(url, "two_artifacts", {})

    assert _texts(result) == ['{"a":1}', '{"b":2}']
    assert "structuredContent" not in result


@pytest.mark.asyncio
async def test_every_content_kind_is_converted() -> None:
    async with _served(MCPServer(name=SERVER, tools=[every_kind])) as url:
        result = await _call(url, "every_kind", {})

    text, image, audio, plain, undecodable, pdf, link = result["content"]
    assert text == {"type": "text", "text": "text"}
    assert image == {"type": "image", "data": b64encode(b"img").decode(), "mimeType": "image/png"}
    assert audio == {"type": "audio", "data": b64encode(b"aud").decode(), "mimeType": "audio/wav"}
    assert plain == {"type": "text", "text": "plain"}
    assert undecodable["type"] == "resource"
    assert b64decode(undecodable["resource"]["blob"]) == b"\xff\xfe"
    assert undecodable["resource"]["uri"] == (
        f"data:text/plain;base64,{undecodable['resource']['blob']}"
    )
    assert pdf == {
        "type": "resource",
        "resource": {
            "uri": f"data:application/pdf;base64,{b64encode(b'%PDF').decode()}",
            "mimeType": "application/pdf",
            "blob": b64encode(b"%PDF").decode(),
        },
    }
    assert link == {
        "type": "resource_link",
        "uri": "https://example.com/a.png",
        "name": "https://example.com/a.png",
        "mimeType": "image/png",
    }


# --- FR-144: progress ---


@pytest.mark.asyncio
async def test_progress_token_is_ignored() -> None:
    async with _served(MCPServer(name=SERVER, tools=[add])) as url:
        response = await _post(
            url,
            "tools/call",
            {"name": "add", "arguments": {"a": 1, "b": 2}},
            meta={"progressToken": "p"},
        )

    assert response.headers.get("content-type") == "application/json"
    assert _texts(_result(response)) == ["3"]


# --- FR-67, FR-137: request context ---


@pytest.mark.asyncio
async def test_tool_reads_the_request_of_its_call() -> None:
    async with _served(MCPServer(name=SERVER, tools=[reading_request])) as url:
        result = _result(
            await _post(
                url,
                "tools/call",
                {"name": "reading_request", "arguments": {}},
                extensions={"x.example/e": {"k": 1}},
            )
        )

    assert result["structuredContent"] == {
        "method": "tools/call",
        "extensions": {"x.example/e": {"k": 1}},
    }


# --- FR-53, FR-54, FR-147: resources ---


@pytest.mark.asyncio
async def test_resources_and_templates_are_listed_separately() -> None:
    server = MCPServer(name=SERVER, resources=[user_resource, static_resource])
    async with _served(server) as url:
        resources = _result(await _post(url, "resources/list"))
        templates = _result(await _post(url, "resources/templates/list"))

    assert [element["uri"] for element in resources["resources"]] == [
        "https://api.example.com/static"
    ]
    assert [element["uriTemplate"] for element in templates["resourceTemplates"]] == [
        "https://api.example.com/users/{user_id}"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("uri", "member", "expected"),
    [
        ("https://api.example.com/users/42", "text", "user:42"),
        ("https://api.example.com/static", "text", '{"a":1}'),
        ("https://api.example.com/image", "blob", b64encode(b"\x89PNG").decode()),
    ],
)
async def test_read_resource_converts_content(uri: str, member: str, expected: str) -> None:
    server = MCPServer(name=SERVER, resources=[user_resource, static_resource, image_resource])
    async with _served(server) as url:
        result = _result(await _post(url, "resources/read", {"uri": uri}))

    [contents] = result["contents"]
    assert contents["uri"] == uri
    assert contents[member] == expected
    assert ({"text", "blob"} - {member}).isdisjoint(contents)


@pytest.mark.asyncio
async def test_read_unknown_resource_is_invalid_params() -> None:
    async with _served(MCPServer(name=SERVER, resources=[user_resource])) as url:
        error = _error(
            await _post(url, "resources/read", {"uri": "https://other.example.com/x"}),
            status=400,
        )

    assert error["code"] == -32602


@pytest.mark.asyncio
async def test_failing_template_is_an_internal_error(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    async with _served(MCPServer(name=SERVER, resources=[broken_resource])) as url:
        response = await _post(url, "resources/read", {"uri": "https://api.example.com/broken/k"})

    assert _error(response, status=200) == {"code": -32603, "message": "Internal error"}
    assert _SECRET not in response.body.decode()
    assert _SECRET not in caplog.text
    assert any(
        record.levelno == logging.ERROR and "resources/read" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mime_type", "payload", "is_text"),
    [
        ("text/plain; charset=utf-8", b"hello", True),
        ("text/markdown", b"# hello", True),
        ("text/csv", b"a,b", True),
        ("application/ld+json", b'{"a":1}', True),
        ("application/json", b'{"a":1}', True),
        ("text/plain", b"\xff\xfe\x00bad", False),
        ("text/plain; charset=utf-8", b"\xff\xfe", False),
        ("text/plain; charset=ascii", "zażółć".encode(), False),
        ("text/plain; charset=unknown-charset", b"\xff\xfe", False),
        ("text/plain; charset=unknown-charset", b"hello", True),
        ("application/pdf", b"%PDF", False),
    ],
)
async def test_read_resource_text_or_blob_by_media_type_and_charset(
    mime_type: str,
    payload: bytes,
    is_text: bool,
) -> None:
    @resource(uri_template="https://api.example.com/doc")
    async def doc() -> ResourceContent:
        return ResourceContent.of(payload, mime_type=mime_type)

    async with _served(MCPServer(name=SERVER, resources=[doc])) as url:
        result = _result(await _post(url, "resources/read", {"uri": "https://api.example.com/doc"}))

    [contents] = result["contents"]
    assert contents["mimeType"] == mime_type
    if is_text:
        assert contents["text"] == payload.decode()
        assert "blob" not in contents

    else:
        assert b64decode(contents["blob"]) == payload
        assert "text" not in contents


# --- FR-15: retired error codes ---


@pytest.mark.asyncio
async def test_not_found_answers_carry_no_retired_code() -> None:
    server = MCPServer(name=SERVER, tools=[add], resources=[user_resource])
    async with _served(server) as url:
        resource_error = _error(
            await _post(url, "resources/read", {"uri": "https://other.example.com/x"}),
            status=400,
        )
        tool_error = _error(
            await _post(url, "tools/call", {"name": "x", "arguments": {}}),
            status=400,
        )

    assert {resource_error["code"], tool_error["code"]}.isdisjoint({-32002, -32042})


# --- FR-5, FR-57: methods of features the server lacks ---


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "tools/call", "resources/list", "resources/read"])
async def test_methods_of_absent_features_are_not_found(method: str) -> None:
    async with _served(MCPServer(name=SERVER)) as url:
        error = _error(await _post(url, method), status=404)

    assert error["code"] == -32601


# --- FR-25, FR-26: subscriptions/listen ---


@pytest.mark.asyncio
async def test_subscription_is_acknowledged_completed_and_cancelled_at_once() -> None:
    async with _served(MCPServer(name="s", version="1", tools=[add])) as url:
        body = _body(
            "subscriptions/listen",
            {"notifications": {"toolsListChanged": True, "resourceSubscriptions": ["a://x"]}},
            request_id=7,
            extensions=None,
            meta={},
        )
        loop = asyncio.get_running_loop()
        sent_at = loop.time()
        async with stream_events(
            "POST",
            url,
            headers=_headers("subscriptions/listen", None),
            body=body,
        ) as stream:
            assert stream.status == 200
            assert stream.headers.get("content-type") == "text/event-stream"
            events = [event async for event in stream.events]

    tag = {MCP_META_SUBSCRIPTION_ID: 7}
    acknowledged, completed, cancelled = (json.loads(event.event.data) for event in events)
    assert acknowledged == {
        "jsonrpc": "2.0",
        "method": "notifications/subscriptions/acknowledged",
        "params": {"notifications": {}, "_meta": tag},
    }
    assert completed == {
        "jsonrpc": "2.0",
        "id": 7,
        "result": {
            "resultType": "complete",
            "_meta": {**tag, MCP_META_SERVER_INFO: {"name": "s", "version": "1"}},
        },
    }
    assert cancelled == {
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": {"requestId": 7, "_meta": tag},
    }
    assert events[-1].received_at - sent_at < 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [{}, {"notifications": []}, {"notifications": {"toolsListChanged": "yes"}}],
    ids=["missing", "not_object", "malformed"],
)
async def test_subscription_without_valid_filter_is_invalid(
    params: Mapping[str, BasicValue],
) -> None:
    async with _served(MCPServer(name=SERVER)) as url:
        error = _error(await _post(url, "subscriptions/listen", params), status=400)

    assert error["code"] == -32602


# --- FR-14, FR-69, FR-70, FR-87, FR-167: extensions ---


@pytest.mark.asyncio
async def test_extension_method_is_dispatched_for_a_declaring_client() -> None:
    server = _extended(MCPServer(name="s", version="1"), _extension(methods={"x/echo": _echo}))
    async with _served(server) as url:
        result = _result(await _post(url, "x/echo", {"v": 1}, extensions={"x.example/e": {}}))

    assert result == {
        "v": 1,
        "resultType": "complete",
        "_meta": {MCP_META_SERVER_INFO: {"name": "s", "version": "1"}},
    }


@pytest.mark.asyncio
async def test_rejecting_extension_method_requires_the_capability() -> None:
    server = _extended(
        MCPServer(name=SERVER),
        _extension(unsupported="reject", methods={"e/run": _echo}),
    )
    async with _served(server) as url:
        error = _error(await _post(url, "e/run"), status=400)

    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"extensions": {"x.example/e": {}}}}


@pytest.mark.asyncio
async def test_core_extension_method_is_not_found_for_an_undeclaring_client() -> None:
    server = _extended(MCPServer(name=SERVER), _extension(methods={"e/run": _echo}))
    async with _served(server) as url:
        error = _error(await _post(url, "e/run"), status=404)

    assert error["code"] == -32601


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unsupported", "declared", "wrapped"),
    [
        ("core", True, True),
        ("core", False, False),
        ("reject", True, True),
        ("reject", False, False),
    ],
)
async def test_wrapper_runs_only_for_a_declaring_client(
    unsupported: str,
    declared: bool,
    wrapped: bool,
) -> None:
    calls: list[str] = []

    @tool
    async def counted() -> str:
        calls.append("tool")
        return "ran"

    async def tasking(
        request: MCPRequest,
        core: Callable[[], Awaitable[Mapping[str, BasicValue]]],
    ) -> Mapping[str, BasicValue]:
        return {"resultType": "task", "taskId": "t1"}

    server = _extended(
        MCPServer(name="s", version="1", tools=[counted]),
        _extension(
            unsupported=unsupported,
            wrapping={"tools/call": tasking},
            methods={"e/run": _echo},
        ),
    )
    async with _served(server) as url:
        result = _result(
            await _post(
                url,
                "tools/call",
                {"name": "counted", "arguments": {}},
                extensions={"x.example/e": {}} if declared else None,
            )
        )

    if wrapped:
        assert result == {
            "resultType": "task",
            "taskId": "t1",
            "_meta": {MCP_META_SERVER_INFO: {"name": "s", "version": "1"}},
        }
        assert calls == []

    else:
        assert _texts(result) == ["ran"]
        assert calls == ["tool"]


@pytest.mark.asyncio
async def test_wrapper_wraps_the_core_handler() -> None:
    seen: list[str] = []

    async def outer(
        request: MCPRequest,
        core: Callable[[], Awaitable[Mapping[str, BasicValue]]],
    ) -> Mapping[str, BasicValue]:
        seen.append(f"outer {request.method}")
        return {**(await core()), "outer": True}

    async def inner(
        request: MCPRequest,
        core: Callable[[], Awaitable[Mapping[str, BasicValue]]],
    ) -> Mapping[str, BasicValue]:
        seen.append("inner")
        return {**(await core()), "inner": True}

    server = _extended(
        MCPServer(name=SERVER, tools=[add]),
        _extension(identifier="x.example/a", wrapping={"tools/list": outer}),
        _extension(identifier="x.example/b", wrapping={"tools/list": inner}),
    )
    async with _served(server) as url:
        result = _result(
            await _post(
                url,
                "tools/list",
                extensions={"x.example/a": {}, "x.example/b": {}},
            )
        )

    assert seen == ["outer tools/list", "inner"]
    assert result["outer"] is True
    assert result["inner"] is True
    assert [element["name"] for element in result["tools"]] == ["add"]


async def _unknown_tool(request: MCPRequest) -> Mapping[str, BasicValue]:
    raise MCPProtocolError(-32602, "Unknown tool: x")


async def _unknown_tool_wrapping(
    request: MCPRequest,
    core: Callable[[], Awaitable[Mapping[str, BasicValue]]],
) -> Mapping[str, BasicValue]:
    raise MCPProtocolError(-32602, "Unknown tool: x")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["e/run", "tools/call"], ids=["method", "wrapper"])
async def test_extension_code_raises_protocol_errors_without_a_server(method: str) -> None:
    server = _extended(
        MCPServer(name=SERVER, tools=[add]),
        _extension(
            methods={"e/run": _unknown_tool},
            wrapping={"tools/call": _unknown_tool_wrapping},
        ),
    )
    async with _served(server) as url:
        raised = await _post(
            url, method, {"name": "add", "arguments": {}}, extensions={"x.example/e": {}}
        )
        core = await _post(url, "tools/call", {"name": "x", "arguments": {}})

    assert raised.status == core.status == 400
    assert raised.json == core.json


@pytest.mark.asyncio
async def test_dispatch_names_its_server_in_protocol_errors_without_one() -> None:
    server = _extended(MCPServer(name=SERVER), _extension(methods={"e/run": _unknown_tool}))
    serving = await server.__aenter__()
    assert isinstance(serving, MCPServing)
    request = MCPRequest(
        method="e/run",
        params={},
        meta={},
        protocol_version=MCP_PROTOCOL_VERSION,
        client_capabilities=MCPClientCapabilities(extensions={"x.example/e": {}}),
    )

    with pytest.raises(MCPProtocolError) as raised:
        async with ctx.scope("request"):
            await server._dispatch(request, 1, serving)  # pyright: ignore[reportPrivateUsage]

    assert (raised.value.code, str(raised.value), raised.value.server) == (
        -32602,
        "Unknown tool: x",
        SERVER,
    )


@pytest.mark.asyncio
async def test_rejecting_extension_keeps_core_but_rejects_its_method() -> None:
    async def tasking(
        request: MCPRequest,
        core: Callable[[], Awaitable[Mapping[str, BasicValue]]],
    ) -> Mapping[str, BasicValue]:
        return {"resultType": "task", "taskId": "t1"}

    server = _extended(
        MCPServer(name=SERVER, tools=[add]),
        _extension(
            unsupported="reject",
            wrapping={"tools/call": tasking},
            methods={"e/run": _echo},
        ),
    )
    async with _served(server) as url:
        called = await _call(url, "add", {"a": 1, "b": 2})
        rejected = _error(await _post(url, "e/run"), status=400)

    assert _texts(called) == ["3"]
    assert rejected["code"] == -32021


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unsupported", "declared", "rejected"),
    [("reject", False, True), ("reject", True, False), ("core", False, False)],
)
async def test_extension_subscription_members(
    unsupported: str,
    declared: bool,
    rejected: bool,
) -> None:
    server = _extended(
        MCPServer(name=SERVER),
        _extension(unsupported=unsupported, subscription_members=("taskIds",)),
    )
    async with _served(server) as url:
        body = _body(
            "subscriptions/listen",
            {"notifications": {"taskIds": ["T"]}},
            request_id=3,
            extensions={"x.example/e": {}} if declared else None,
            meta={},
        )
        response = await request(
            "POST",
            url,
            headers=_headers("subscriptions/listen", None),
            body=body,
        )

    if rejected:
        error = _error(response, status=400)
        assert error["code"] == -32021
        assert error["data"] == {"requiredCapabilities": {"extensions": {"x.example/e": {}}}}

    else:
        assert response.status == 200
        assert isinstance(response.events, tuple)
        acknowledged, _, _ = (json.loads(event.data) for event in response.events)
        assert acknowledged["params"]["notifications"] == {}


# --- FR-162, FR-163, FR-164: accessors for extension code ---


async def _principal_reading(request: MCPRequest) -> Mapping[str, BasicValue]:
    principal: State | None = ctx.state(MCPServing).bound_principal()
    return {"principal": None if principal is None else principal.to_mapping()}


async def _authorizing(token: str) -> State | None:
    return Principal(user="a") if token == "t1" else None


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized", [True, False])
async def test_bound_principal_accessor(authorized: bool) -> None:
    server = _extended(
        MCPServer(
            name=SERVER,
            tools=[reading_principal],
            authorization=MCPServerAuthorization(authorizing=_authorizing, principal=Principal)
            if authorized
            else None,
        ),
        _extension(methods={"x/principal": _principal_reading}),
    )
    async with _served(server) as url:
        response = await request(
            "POST",
            url,
            headers=[*_headers("x/principal", None), ("Authorization", "Bearer t1")],
            body=_body("x/principal", {}, request_id=1, extensions={"x.example/e": {}}, meta={}),
        )
        tool_response = await request(
            "POST",
            url,
            headers=[*_headers("tools/call", "reading_principal"), ("Authorization", "Bearer t1")],
            body=_body(
                "tools/call",
                {"name": "reading_principal", "arguments": {}},
                request_id=2,
                extensions=None,
                meta={},
            ),
        )

    result = _result(response)
    if authorized:
        assert result["principal"] == {"user": "a"}
        assert _texts(_result(tool_response, request_id=2)) == ["a"]

    else:
        assert result["principal"] is None


@pytest.mark.asyncio
async def test_tool_lookup() -> None:
    serving = await MCPServer(name=SERVER, tools=[add]).__aenter__()

    assert isinstance(serving, MCPServing)
    assert serving.tool("add") is add
    assert serving.tool("x") is None


def _call_request(name: str, arguments: Mapping[str, BasicValue]) -> MCPRequest:
    # rebuilt as a job rebuilds it, through its JSON form (FR-159)
    return MCPRequest.from_json(
        MCPRequest(
            method="tools/call",
            params={"name": name, "arguments": arguments},
            meta={},
            protocol_version=MCP_PROTOCOL_VERSION,
            client_capabilities=MCPClientCapabilities(),
        ).to_json()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "arguments"),
    [("add", {"a": 1, "b": 2}), ("reporting", {"value": "x"}), ("single_artifact", {})],
)
async def test_core_tools_call_outside_a_request_returns_what_the_request_would(
    name: str,
    arguments: Mapping[str, BasicValue],
) -> None:
    server = MCPServer(name=SERVER, tools=[add, reporting, single_artifact])
    async with _served(server) as url:
        over_http = dict(await _call(url, name, arguments))

    serving = await server.__aenter__()
    assert isinstance(serving, MCPServing)
    async with ctx.scope("job"):
        direct = await serving.tools_call(_call_request(name, arguments))

    del over_http["resultType"], over_http["_meta"]
    assert json.loads(json.dumps(direct)) == over_http


@pytest.mark.asyncio
async def test_core_tools_call_of_an_unknown_tool_raises() -> None:
    serving = await MCPServer(name=SERVER, tools=[add]).__aenter__()
    assert isinstance(serving, MCPServing)

    with pytest.raises(MCPProtocolError) as raised:
        async with ctx.scope("job"):
            await serving.tools_call(_call_request("x", {}))

    assert raised.value.code == -32602
    assert str(raised.value) == "Unknown tool: x"


@pytest.mark.asyncio
async def test_core_tools_call_propagates_cancellation() -> None:
    started = asyncio.Event()

    @tool
    async def sleeping() -> str:
        started.set()
        await asyncio.sleep(10)
        return "done"

    serving = await MCPServer(name=SERVER, tools=[sleeping]).__aenter__()
    assert isinstance(serving, MCPServing)

    async def run() -> Mapping[str, BasicValue]:
        async with ctx.scope("job"):
            return await serving.tools_call(_call_request("sleeping", {}))

    task = asyncio.create_task(run())
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)


# --- FR-131: serving state ---


@pytest.mark.asyncio
async def test_each_entering_returns_a_new_serving_state() -> None:
    server = MCPServer(name=SERVER)
    first = await server.__aenter__()
    second = await server.__aenter__()
    await server.__aexit__(None, None, None)

    assert isinstance(first, MCPServing)
    assert isinstance(second, MCPServing)
    assert first is not second
    assert first.server == SERVER
    assert first.identity == second.identity


# --- FR-73: metrics ---


@pytest.mark.asyncio
async def test_completed_call_is_recorded() -> None:
    recorder = Recorder()
    server = MCPServer(name=SERVER, tools=[add], observability=recorder.observability())
    async with _served(server) as url:
        await _call(url, "add", {"a": 1, "b": 2})

    expected = {"mcp.method": "tools/call", "mcp.server": SERVER, "mcp.outcome": "complete"}
    [(count, count_unit, count_kind, count_attributes)] = recorder.mcp_metrics("mcp.requests")
    [(duration, unit, duration_kind, duration_attributes)] = recorder.mcp_metrics(
        "mcp.request.duration"
    )
    assert (count, count_unit, count_kind, count_attributes) == (1, "count", "counter", expected)
    assert (unit, duration_kind, duration_attributes) == ("ms", "histogram", expected)
    assert duration >= 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "outcome", "label"),
    [
        ("tools/list", {"cursor": "x"}, "error", "tools/list"),
        ("x/unknown", {}, "error", "unknown"),
        (
            "resources/read",
            {"uri": "https://api.example.com/broken/k"},
            "failure",
            "resources/read",
        ),
    ],
)
async def test_request_outcome_is_recorded(
    method: str,
    params: Mapping[str, BasicValue],
    outcome: str,
    label: str,
) -> None:
    recorder = Recorder()
    server = MCPServer(
        name=SERVER,
        tools=[add],
        resources=[broken_resource],
        observability=recorder.observability(),
    )
    async with _served(server) as url:
        await _post(url, method, params)

    [(_, _, _, attributes)] = recorder.mcp_metrics("mcp.requests")
    assert attributes == {"mcp.method": label, "mcp.server": SERVER, "mcp.outcome": outcome}


@pytest.mark.asyncio
async def test_request_cancelled_by_a_disconnect_is_recorded() -> None:
    started = asyncio.Event()

    @tool
    async def sleeping() -> str:
        started.set()
        await asyncio.sleep(10)
        return "done"

    recorder = Recorder()
    server = MCPServer(name=SERVER, tools=[sleeping], observability=recorder.observability())
    async with _served(server) as url:
        client = asyncio.create_task(
            send_and_disconnect(
                url.removesuffix("/mcp"),
                path="/mcp",
                headers=dict(_headers("tools/call", "sleeping")),
                body=json.dumps(
                    _body(
                        "tools/call",
                        {"name": "sleeping", "arguments": {}},
                        request_id=1,
                        extensions=None,
                        meta={},
                    )
                ).encode(),
                read_at_least=1_000_000,  # never reached: the connection is dropped by cancelling
            )
        )
        await asyncio.wait_for(started.wait(), 5)
        client.cancel()  # aborts the connection
        with pytest.raises(asyncio.CancelledError):
            await client

        async with asyncio.timeout(5):
            while not recorder.mcp_metrics("mcp.requests"):
                await asyncio.sleep(0.01)

    [(_, _, _, attributes)] = recorder.mcp_metrics("mcp.requests")
    assert attributes["mcp.outcome"] == "cancelled"


# --- NFR-5: concurrent calls ---


@pytest.mark.asyncio
async def test_slow_call_does_not_block_a_fast_one() -> None:
    started = asyncio.Event()
    released = asyncio.Event()

    @tool
    async def slow() -> str:
        started.set()
        await released.wait()
        return "slow"

    async with _served(MCPServer(name=SERVER, tools=[slow, add])) as url:
        pending = asyncio.create_task(_call(url, "slow", {}))
        await asyncio.wait_for(started.wait(), 5)
        fast = await asyncio.wait_for(_call(url, "add", {"a": 1, "b": 2}), 2)
        assert not pending.done()
        released.set()
        slowly = await asyncio.wait_for(pending, 5)

    assert _texts(fast) == ["3"]
    assert _texts(slowly) == ["slow"]
