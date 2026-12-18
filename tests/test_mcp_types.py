import json
import time
from collections.abc import Mapping

import pytest
from haiway import BasicValue, Missing, State

from draive.mcp.extensions import (
    MCPClientExtension,
    MCPClientSession,
    MCPRequest,
    MCPSentRequest,
    MCPServerExtension,
)
from draive.mcp.types import (
    MCP_META_SERVER_INFO,
    MCP_PROTOCOL_VERSION,
    MCPAudioContent,
    MCPAuthenticationChallenge,
    MCPAuthenticationError,
    MCPAuthenticationRequest,
    MCPBlobResourceContents,
    MCPCallToolResult,
    MCPCancelledNotification,
    MCPClientAuthentication,
    MCPClientCapabilities,
    MCPConnectionError,
    MCPEmbeddedResource,
    MCPError,
    MCPErrorMessage,
    MCPException,
    MCPHTTPError,
    MCPImageContent,
    MCPImplementation,
    MCPIncompatiblePeer,
    MCPInputRequiredResult,
    MCPInvalidMessage,
    MCPListResourcesResult,
    MCPListResourceTemplatesResult,
    MCPListToolsResult,
    MCPMessages,
    MCPNotificationMessage,
    MCPProgressNotification,
    MCPPromptsListChangedNotification,
    MCPProtocolError,
    MCPReadResourceResult,
    MCPRequestMessage,
    MCPResourceLink,
    MCPResourcesListChangedNotification,
    MCPResourceUpdatedNotification,
    MCPResultMessage,
    MCPServerAuthorization,
    MCPServerCapabilities,
    MCPServerDescription,
    MCPSubscriptionFilter,
    MCPSubscriptionsAcknowledgedNotification,
    MCPTextContent,
    MCPTextResourceContents,
    MCPTimeout,
    MCPTool,
    MCPToolAnnotations,
    MCPToolsListChangedNotification,
    MCPUnaddressedErrorMessage,
    MCPUnknownNotification,
)


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        (
            '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"k":"v"}}}',
            MCPRequestMessage(id=1, method="tools/list", params={"_meta": {"k": "v"}}),
        ),
        (
            '{"jsonrpc":"2.0","id":"a","method":"x/y","params":{}}',
            MCPRequestMessage(id="a", method="x/y", params={}),
        ),
        (
            '{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}',
            MCPNotificationMessage(method="notifications/cancelled", params={"requestId": 7}),
        ),
        (
            '{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}',
            MCPNotificationMessage(method="notifications/tools/list_changed"),
        ),
        (
            '{"jsonrpc":"2.0","id":3,"result":{"resultType":"complete"}}',
            MCPResultMessage(id=3, result={"resultType": "complete"}),
        ),
        (
            '{"jsonrpc":"2.0","id":"r","error":{"code":-32602,"message":"m","data":{"a":[1]}}}',
            MCPErrorMessage(id="r", error=MCPError(code=-32602, message="m", data={"a": [1]})),
        ),
        (
            '{"jsonrpc":"2.0","id":4,"error":{"code":-32603,"message":"m","data":null}}',
            MCPErrorMessage(id=4, error=MCPError(code=-32603, message="m", data=None)),
        ),
        (
            '{"jsonrpc":"2.0","error":{"code":-32700,"message":"Parse error"}}',
            MCPUnaddressedErrorMessage(error=MCPError(code=-32700, message="Parse error")),
        ),
    ],
)
def test_message_forms_decode_by_keys_and_round_trip(wire: str, expected: State) -> None:
    decoded = MCPMessages.decoded(json.loads(wire))

    assert decoded == expected
    assert type(decoded) is type(expected)
    assert json.loads(decoded.to_json()) == json.loads(wire)


def test_message_decoding_ignores_unknown_members() -> None:
    decoded = MCPMessages.decoded(
        {"jsonrpc": "2.0", "id": 1, "method": "m", "params": {"a": 1}, "extra": True}
    )

    assert decoded == MCPRequestMessage(id=1, method="m", params={"a": 1})


def test_deeply_nested_request_decodes_in_linear_time() -> None:
    depth: int = 8_000
    wire: str = (
        '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"t","arguments":{"a":'
        + "[" * depth
        + "]" * depth
        + "}}}"
    )
    value: BasicValue = json.loads(wire)

    started: float = time.perf_counter()
    decoded = MCPMessages.decoded(value)
    elapsed: float = time.perf_counter() - started

    assert isinstance(decoded, MCPRequestMessage)
    assert decoded.method == "tools/call"
    # haiway 0.73.0 validated nested values in quadratic time: about 7 s at this depth
    assert elapsed < 1.0


def test_request_without_params_decodes_with_empty_params() -> None:
    decoded = MCPMessages.decoded({"jsonrpc": "2.0", "id": 1, "method": "server/discover"})

    assert decoded == MCPRequestMessage(id=1, method="server/discover", params={})
    assert json.loads(decoded.to_json()) == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "server/discover",
        "params": {},
    }


def test_method_with_id_and_result_is_a_request() -> None:
    decoded = MCPMessages.decoded(
        {"jsonrpc": "2.0", "id": 1, "method": "m", "result": {}, "error": {}}
    )

    assert isinstance(decoded, MCPRequestMessage)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "text",
        1,
        [{"jsonrpc": "2.0", "id": 1, "method": "server/discover"}],
        {},
        {"id": 1, "method": "m"},
        {"jsonrpc": "1.0", "id": 1, "method": "m"},
        {"jsonrpc": 2.0, "id": 1, "method": "m"},
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0"},
        {"jsonrpc": "2.0", "result": {}},
        {"jsonrpc": "2.0", "id": None, "method": "m"},
        {"jsonrpc": "2.0", "id": None, "result": {}},
        {"jsonrpc": "2.0", "id": None, "error": {"code": 1, "message": "m"}},
        {"jsonrpc": "2.0", "id": True, "method": "m"},
        {"jsonrpc": "2.0", "id": 1.0, "method": "m"},
        {"jsonrpc": "2.0", "id": [1], "method": "m"},
        {"jsonrpc": "2.0", "id": 1, "method": 5},
        {"jsonrpc": "2.0", "id": 1, "method": "m", "params": [1, 2]},
        {"jsonrpc": "2.0", "method": "m", "params": "p"},
        {"jsonrpc": "2.0", "id": 1, "result": [1]},
        {"jsonrpc": "2.0", "id": 1, "error": {"message": "m"}},
        {"jsonrpc": "2.0", "id": 1, "error": {"code": "x", "message": "m"}},
        {"jsonrpc": "2.0", "error": "e"},
    ],
)
def test_malformed_messages_are_rejected(value: BasicValue) -> None:
    with pytest.raises(ValueError, match="Malformed JSON-RPC message"):
        MCPMessages.decoded(value)


def test_malformed_message_error_does_not_echo_the_value() -> None:
    with pytest.raises(ValueError) as caught:
        MCPMessages.decoded({"jsonrpc": "2.0", "id": 1, "method": "m", "params": ["secret-x"]})

    assert "secret-x" not in str(caught.value)


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({}, "complete"),
        ({"resultType": "complete"}, "complete"),
        ({"resultType": "input_required"}, "input_required"),
        ({"resultType": "task", "taskId": "t1"}, "task"),
    ],
)
def test_result_type_is_complete_when_absent(
    result: Mapping[str, BasicValue],
    expected: str,
) -> None:
    assert MCPResultMessage.result_type(result) == expected


@pytest.mark.parametrize("result_type", [None, 1, ["complete"]])
def test_result_type_that_is_not_a_string_is_rejected(result_type: BasicValue) -> None:
    with pytest.raises(ValueError):
        MCPResultMessage.result_type({"resultType": result_type})


def test_input_required_result_decodes_its_members_ignoring_others() -> None:
    decoded = MCPInputRequiredResult.from_mapping(
        {"resultType": "input_required", "requestState": "s1", "_meta": {"a": 1}},
        ignore_extra=True,
    )

    assert decoded == MCPInputRequiredResult(request_state="s1")
    assert decoded.input_requests is Missing


def test_input_required_result_round_trips() -> None:
    result = MCPInputRequiredResult(
        input_requests={"q": {"method": "elicitation/create", "params": {}}},
        request_state="s",
    )

    assert json.loads(result.to_json()) == {
        "inputRequests": {"q": {"method": "elicitation/create", "params": {}}},
        "requestState": "s",
    }
    assert MCPInputRequiredResult.from_json(result.to_json()) == result


def test_input_required_result_with_neither_member_is_invalid() -> None:
    with pytest.raises(ValueError):
        MCPInputRequiredResult()

    with pytest.raises(ValueError):
        MCPInputRequiredResult.from_mapping({"resultType": "input_required"}, ignore_extra=True)

    with pytest.raises(ValueError):
        MCPInputRequiredResult.from_json('{"resultType":"input_required"}', ignore_extra=True)


def test_server_description_reads_server_info_from_meta() -> None:
    description = MCPServerDescription.from_result(
        {
            "resultType": "complete",
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {"listChanged": True}, "future": {}},
            "instructions": "use t",
            "ttlMs": 0,
            "cacheScope": "private",
            "extra": 1,
            "_meta": {
                MCP_META_SERVER_INFO: {"name": "s", "version": "1", "icons": []},
                "other": 2,
            },
        }
    )

    assert description == MCPServerDescription(
        supported_versions=("2026-07-28",),
        capabilities=MCPServerCapabilities(tools={"listChanged": True}),
        instructions="use t",
        ttl_ms=0,
        cache_scope="private",
        server_info=MCPImplementation(name="s", version="1"),
    )


def test_server_description_without_meta_has_no_server_info() -> None:
    description = MCPServerDescription.from_result(
        {"supportedVersions": ["2026-07-28"], "capabilities": {}}
    )

    assert description.server_info is Missing
    assert description.ttl_ms is Missing


@pytest.mark.parametrize(
    "result",
    [
        {"capabilities": {}},
        {"supportedVersions": "2026-07-28", "capabilities": {}},
        {"supportedVersions": ["2026-07-28"]},
        {"supportedVersions": ["2026-07-28"], "capabilities": {}, "cacheScope": "shared"},
        {
            "supportedVersions": ["2026-07-28"],
            "capabilities": {},
            "_meta": {MCP_META_SERVER_INFO: {"name": "s"}},
        },
    ],
)
def test_invalid_server_description_is_rejected(result: Mapping[str, BasicValue]) -> None:
    with pytest.raises(ValueError):
        MCPServerDescription.from_result(result)


def test_server_built_description_encodes_the_discover_fields() -> None:
    description = MCPServerDescription(
        supported_versions=(MCP_PROTOCOL_VERSION,),
        capabilities=MCPServerCapabilities(tools={}),
        instructions="use t",
        ttl_ms=0,
        cache_scope="private",
    )

    assert json.loads(description.to_json()) == {
        "supportedVersions": ["2026-07-28"],
        "capabilities": {"tools": {}},
        "instructions": "use t",
        "ttlMs": 0,
        "cacheScope": "private",
    }


def test_call_tool_result_decodes_every_content_block() -> None:
    wire = {
        "resultType": "complete",
        "content": [
            {"type": "text", "text": "t", "annotations": {"priority": 1}},
            {"type": "image", "data": "aW1n", "mimeType": "image/png"},
            {"type": "audio", "data": "YXVk", "mimeType": "audio/wav"},
            {
                "type": "resource_link",
                "uri": "a://x",
                "name": "x",
                "size": 3,
                "icons": [{"src": "i"}],
            },
            {"type": "resource", "resource": {"uri": "a://t", "text": "body"}},
            {
                "type": "resource",
                "resource": {"uri": "a://b", "blob": "YmxvYg==", "mimeType": "image/png"},
            },
        ],
        "structuredContent": {"a": 1},
        "_meta": {MCP_META_SERVER_INFO: {"name": "s", "version": "1"}},
    }

    result = MCPCallToolResult.from_mapping(wire, ignore_extra=True)

    assert result == MCPCallToolResult(
        content=(
            MCPTextContent(type="text", text="t"),
            MCPImageContent(type="image", data="aW1n", mime_type="image/png"),
            MCPAudioContent(type="audio", data="YXVk", mime_type="audio/wav"),
            MCPResourceLink(type="resource_link", uri="a://x", name="x", size=3),
            MCPEmbeddedResource(
                type="resource",
                resource=MCPTextResourceContents(uri="a://t", text="body"),
            ),
            MCPEmbeddedResource(
                type="resource",
                resource=MCPBlobResourceContents(
                    uri="a://b",
                    blob="YmxvYg==",
                    mime_type="image/png",
                ),
            ),
        ),
        structured_content={"a": 1},
        is_error=False,
    )
    assert MCPCallToolResult.from_json(result.to_json()) == result


def test_call_tool_result_encodes_is_error_and_omits_missing_members() -> None:
    result = MCPCallToolResult(content=(MCPTextContent(type="text", text="t"),))

    assert json.loads(result.to_json()) == {
        "content": [{"type": "text", "text": "t"}],
        "isError": False,
    }


def test_null_is_written_only_for_a_member_whose_value_is_any_json() -> None:
    assert json.loads(MCPCallToolResult(content=(), structured_content=None).to_json()) == {
        "content": [],
        "structuredContent": None,
        "isError": False,
    }
    assert json.loads(MCPError(code=1, message="m").to_json()) == {"code": 1, "message": "m"}
    assert json.loads(MCPError(code=1, message="m", data=None).to_json()) == {
        "code": 1,
        "message": "m",
        "data": None,
    }


@pytest.mark.parametrize(
    "block",
    [
        {"type": "video", "data": "x"},
        {"data": "x", "mimeType": "image/png"},
        {"type": "image", "data": "x"},
    ],
)
def test_invalid_content_blocks_are_rejected(block: Mapping[str, BasicValue]) -> None:
    with pytest.raises(ValueError):
        MCPCallToolResult.from_json(json.dumps({"content": [block]}), ignore_extra=True)


def test_tool_decodes_raw_schemas_and_annotations() -> None:
    tool = MCPTool.from_mapping(
        {
            "name": "t",
            "title": "T",
            "description": "d",
            "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}},
            "outputSchema": {"type": "object"},
            "annotations": {"readOnlyHint": True, "title": "A", "future": 1},
            "icons": [{"src": "i"}],
            "_meta": {"x": 1},
        },
        ignore_extra=True,
    )

    assert tool == MCPTool(
        name="t",
        title="T",
        description="d",
        input_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
        output_schema={"type": "object"},
        annotations=MCPToolAnnotations(title="A", read_only_hint=True),
    )
    assert MCPTool.from_json(tool.to_json()) == tool


def test_tool_omits_missing_members() -> None:
    assert json.loads(MCPTool(name="t", input_schema={"type": "object"}).to_json()) == {
        "name": "t",
        "inputSchema": {"type": "object"},
    }


def test_implementation_ignores_icons_and_spells_website_url() -> None:
    implementation = MCPImplementation.from_mapping(
        {"name": "n", "version": "1", "websiteUrl": "https://x.example", "icons": []},
        ignore_extra=True,
    )

    assert implementation == MCPImplementation(
        name="n",
        version="1",
        website_url="https://x.example",
    )
    assert json.loads(implementation.to_json()) == {
        "name": "n",
        "version": "1",
        "websiteUrl": "https://x.example",
    }


def test_client_capabilities_keep_every_member_on_decode() -> None:
    wire = {
        "elicitation": {"form": {}},
        "experimental": {"e": {}},
        "extensions": {"x.example/e": {"a": True}},
        "roots": {},
        "sampling": {"tools": {}},
    }

    capabilities = MCPClientCapabilities.from_mapping({**wire, "other": 1}, ignore_extra=True)

    assert json.loads(capabilities.to_json()) == wire
    assert MCPClientCapabilities().to_json() == "{}"


def test_list_results_decode_without_cache_members() -> None:
    tools = MCPListToolsResult.from_mapping(
        {"tools": [{"name": "t", "inputSchema": {"type": "object"}}], "nextCursor": "c"},
        ignore_extra=True,
    )
    resources = MCPListResourcesResult.from_mapping(
        {
            "resources": [{"uri": "a://x", "name": "x", "icons": [], "annotations": {}}],
            "ttlMs": 5,
            "cacheScope": "public",
        },
        ignore_extra=True,
    )
    templates = MCPListResourceTemplatesResult.from_mapping(
        {"resourceTemplates": [{"uriTemplate": "a://{x}", "name": "x", "mimeType": "text/plain"}]},
        ignore_extra=True,
    )

    assert tools.next_cursor == "c"
    assert tools.ttl_ms is Missing
    assert tools.tools[0].name == "t"
    assert resources.ttl_ms == 5
    assert resources.cache_scope == "public"
    assert resources.resources[0].uri == "a://x"
    assert templates.resource_templates[0].uri_template == "a://{x}"
    assert json.loads(templates.to_json()) == {
        "resourceTemplates": [{"uriTemplate": "a://{x}", "name": "x", "mimeType": "text/plain"}]
    }


def test_read_resource_result_decodes_text_and_blob_contents() -> None:
    result = MCPReadResourceResult.from_mapping(
        {
            "resultType": "complete",
            "contents": [
                {"uri": "a://t", "mimeType": "text/plain", "text": "t", "_meta": {}},
                {"uri": "a://b", "blob": "Yg=="},
            ],
            "ttlMs": 0,
            "cacheScope": "private",
        },
        ignore_extra=True,
    )

    assert result.contents == (
        MCPTextResourceContents(uri="a://t", mime_type="text/plain", text="t"),
        MCPBlobResourceContents(uri="a://b", blob="Yg=="),
    )
    assert MCPReadResourceResult.from_json(result.to_json()) == result


def test_subscription_filter_encodes_empty_and_round_trips() -> None:
    assert MCPSubscriptionFilter().to_json() == "{}"

    wire = {
        "toolsListChanged": True,
        "promptsListChanged": False,
        "resourcesListChanged": True,
        "resourceSubscriptions": ["a://x"],
    }
    decoded = MCPSubscriptionFilter.from_mapping({**wire, "taskIds": ["T"]}, ignore_extra=True)

    assert json.loads(decoded.to_json()) == wire


@pytest.mark.parametrize(
    ("method", "params", "expected"),
    [
        (
            "notifications/tools/list_changed",
            Missing,
            MCPToolsListChangedNotification(method="notifications/tools/list_changed"),
        ),
        (
            "notifications/resources/list_changed",
            {"_meta": {"x": 1}},
            MCPResourcesListChangedNotification(method="notifications/resources/list_changed"),
        ),
        (
            "notifications/prompts/list_changed",
            {},
            MCPPromptsListChangedNotification(method="notifications/prompts/list_changed"),
        ),
        (
            "notifications/resources/updated",
            {"uri": "a://x", "extra": 1},
            MCPResourceUpdatedNotification(method="notifications/resources/updated", uri="a://x"),
        ),
        (
            "notifications/subscriptions/acknowledged",
            {"notifications": {}, "_meta": {"io.modelcontextprotocol/subscriptionId": 7}},
            MCPSubscriptionsAcknowledgedNotification(
                method="notifications/subscriptions/acknowledged",
                notifications=MCPSubscriptionFilter(),
            ),
        ),
        (
            "notifications/progress",
            {"progressToken": "p", "progress": 1, "total": 2.5, "message": "m"},
            MCPProgressNotification(
                method="notifications/progress",
                progress_token="p",
                progress=1.0,
                total=2.5,
                message="m",
            ),
        ),
        (
            "notifications/cancelled",
            {"requestId": 7, "reason": "r"},
            MCPCancelledNotification(method="notifications/cancelled", request_id=7, reason="r"),
        ),
        (
            "notifications/message",
            {"level": "info", "data": "x"},
            MCPUnknownNotification(
                method="notifications/message",
                params={"level": "info", "data": "x"},
            ),
        ),
        (
            "notifications/other",
            Missing,
            MCPUnknownNotification(method="notifications/other", params={}),
        ),
    ],
)
def test_server_notifications_decode_by_method(
    method: str,
    params: Mapping[str, BasicValue] | Missing,
    expected: State,
) -> None:
    notification = MCPNotificationMessage(method=method, params=params).server_notification()

    assert notification == expected
    assert type(notification) is type(expected)


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("notifications/resources/updated", {}),
        ("notifications/subscriptions/acknowledged", {"notifications": []}),
        ("notifications/progress", {"progress": 1}),
        ("notifications/cancelled", {"requestId": None}),
    ],
)
def test_known_notification_with_invalid_params_is_rejected(
    method: str,
    params: Mapping[str, BasicValue],
) -> None:
    with pytest.raises(ValueError):
        MCPNotificationMessage(method=method, params=params).server_notification()


def test_protocol_error_server_is_optional() -> None:
    error = MCPProtocolError(-32602, "Unknown tool: x")

    assert (error.code, error.data, error.server) == (-32602, None, "")
    assert str(error) == "Unknown tool: x"


def test_exceptions_carry_their_attributes() -> None:
    timeout = MCPTimeout(method="tools/call", timeout=1.5, server="srv")
    protocol = MCPProtocolError(-32602, "Unknown tool: x", {"argument": "secret-a"}, server="s")
    incompatible = MCPIncompatiblePeer("legacy", supported=["2027-01-01"], server="srv")
    http = MCPHTTPError("status", status=429, server="srv")
    authentication = MCPAuthenticationError("rejected", status=403, server="srv")

    assert (timeout.method, timeout.timeout, timeout.server) == ("tools/call", 1.5, "srv")
    assert str(timeout) == "MCP request tools/call exceeded its timeout of 1.5s"
    assert (protocol.code, protocol.data, protocol.server) == (
        -32602,
        {"argument": "secret-a"},
        "s",
    )
    assert str(protocol) == "Unknown tool: x"
    assert MCPProtocolError(-32603, "m", server="s").data is None
    assert incompatible.supported == ("2027-01-01",)
    assert http.status == 429
    assert authentication.status == 403
    for exception in (
        timeout,
        protocol,
        incompatible,
        http,
        authentication,
        MCPConnectionError("closed", server="srv"),
        MCPInvalidMessage("invalid", server="srv"),
        MCPException("not entered", server="srv"),
    ):
        assert isinstance(exception, MCPException)
        assert "secret" not in str(exception)
        assert "secret" not in repr(exception)


@pytest.mark.parametrize(
    "identifier",
    [
        "io.modelcontextprotocol/tasks",
        "a/b",
        "x.example/e",
        "a1.b-c.d/n_a.m-e",
        "io.modelcontextprotocol/skills",
        "x/1",
    ],
)
def test_valid_extension_identifiers_are_accepted(identifier: str) -> None:
    assert _server_extension(identifier).identifier == identifier
    assert _client_extension(identifier).identifier == identifier


@pytest.mark.parametrize(
    "identifier",
    [
        "tasks",
        "/tasks",
        "io.-x/tasks",
        "io.x-/tasks",
        "1io/tasks",
        "io./tasks",
        ".io/tasks",
        "io..x/tasks",
        "io/",
        "io/-a",
        "io/a-",
        "io/.a",
        "io/a b",
        "io//tasks",
        "io/tasks\n",
        "io/ta/sks",
        "ïo/tasks",
        "",
    ],
)
def test_invalid_extension_identifiers_raise_value_error(identifier: str) -> None:
    with pytest.raises(ValueError):
        _server_extension(identifier)

    with pytest.raises(ValueError):
        _client_extension(identifier)


def _server_extension(identifier: str) -> MCPServerExtension:
    return MCPServerExtension(
        identifier=identifier,
        settings={"a": True},
        unsupported="core",
        methods={"x/echo": _echo},
        wrapping={"tools/call": _wrapping},
        subscription_members=("taskIds",),
    )


def _client_extension(identifier: str) -> MCPClientExtension:
    return MCPClientExtension(
        identifier=identifier,
        settings={},
        unsupported="reject",
        result_types={"task": _completion},
    )


async def _echo(request: MCPRequest) -> Mapping[str, BasicValue]:
    return request.params


async def _wrapping(request: MCPRequest, core: object) -> Mapping[str, BasicValue]:
    return {"resultType": "task", "taskId": "t1"}


async def _completion(
    session: MCPClientSession,
    request: MCPSentRequest,
    result: Mapping[str, BasicValue],
) -> Mapping[str, BasicValue]:
    return {"resultType": "complete", "content": [], "isError": False}


@pytest.mark.parametrize(
    "client_info",
    [MCPImplementation(name="draive", version="1.0", title="Draive"), Missing],
)
def test_request_round_trips_through_json(client_info: MCPImplementation | Missing) -> None:
    request = MCPRequest(
        method="tools/call",
        params={"name": "t", "arguments": {"n": 1, "f": 1.5, "l": [None, True]}},
        meta={
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {"extensions": {"x.example/e": {}}},
            "progressToken": "p",
        },
        protocol_version="2026-07-28",
        client_capabilities=MCPClientCapabilities(extensions={"x.example/e": {"a": [1]}}),
        client_info=client_info,
    )

    decoded = MCPRequest.from_json(request.to_json())

    assert decoded == request
    assert decoded.client_info == client_info


def test_sent_request_holds_method_and_params() -> None:
    request = MCPSentRequest(method="tools/call", params={"name": "t"})

    assert MCPSentRequest.from_json(request.to_json()) == request


@pytest.mark.asyncio
async def test_authentication_types_hold_the_application_hooks() -> None:
    class Principal(State):
        user: str

    async def authorizing(token: str) -> State | None:
        return Principal(user=token) if token == "t1" else None

    async def headers(request: MCPAuthenticationRequest) -> Mapping[str, str]:
        return {"Authorization": f"Bearer {request.method}"}

    async def rejected(challenge: MCPAuthenticationChallenge) -> bool:
        return challenge.status == 401 and len(challenge.challenges) == 1

    authorization = MCPServerAuthorization(authorizing=authorizing, principal=Principal)
    authentication = MCPClientAuthentication(authorizing=headers, rejected=rejected)

    assert authorization.challenge == {}
    assert await authorization.authorizing("t1") == Principal(user="t1")
    assert await authorization.authorizing("t2") is None
    assert await authentication.authorizing(
        MCPAuthenticationRequest(endpoint="http://127.0.0.1/mcp", method="tools/list")
    ) == {"Authorization": "Bearer tools/list"}
    assert await authentication.rejected(
        MCPAuthenticationChallenge(
            endpoint="http://127.0.0.1/mcp",
            method="tools/list",
            status=401,
            challenges=('Bearer resource_metadata="u"',),
        )
    )
