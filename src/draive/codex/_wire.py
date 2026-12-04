from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, final

from haiway import Alias, BasicValue, Default, State, ValidationError

__all__ = (
    "AgentMessage",
    "CommandApprovalParams",
    "CommandExecution",
    "CompletedTurn",
    "ConfigWarning",
    "DeprecationNotice",
    "DynamicToolCall",
    "Empty",
    "ErrorBody",
    "ErrorNotification",
    "FileChange",
    "FileChangeApprovalParams",
    "FileChangeKind",
    "FileUpdate",
    "HttpDetail",
    "ImageView",
    "ItemNotification",
    "LegacyCommandApprovalParams",
    "LegacyFileChangeApprovalParams",
    "LoginCompleted",
    "McpStatus",
    "McpToolCall",
    "ModelCatalog",
    "ModelRerouted",
    "NetworkContext",
    "NotificationScope",
    "OtherChange",
    "OtherItem",
    "OtherPart",
    "OtherToolItem",
    "Reasoning",
    "RpcError",
    "RpcErrorResponse",
    "RpcMessage",
    "RpcNotification",
    "RpcRequest",
    "RpcResponse",
    "RpcUnexpected",
    "SessionThread",
    "StartedThread",
    "StartedTurn",
    "TextDelta",
    "TextPart",
    "TokenRefreshParams",
    "TokenUsage",
    "TokenUsageBreakdown",
    "TokenUsageNotification",
    "ToolCallParams",
    "ToolFailure",
    "ToolResult",
    "ToolScope",
    "TurnWatch",
    "UserMessage",
    "WarningNotice",
    "WebSearch",
    "decoded_rpc",
    "parsed",
)


def parsed[Value: State](
    kind: type[Value],
    payload: Mapping[str, Any] | BasicValue,
    /,
) -> Value | None:
    """Validate a decoded wire object, ``None`` when it does not match.

    Unknown keys are dropped. The validation error is not kept, it can echo the payload.
    """
    if not isinstance(payload, Mapping):
        return None

    try:
        return kind.from_mapping(payload, ignore_extra=True)

    except ValidationError, TypeError, ValueError:
        return None


# JSON-RPC envelope


@final
class RpcError(State):
    code: int
    message: str


@final
class RpcRequest(State):
    # a JSON-RPC message of the server. The params depend on the method, they are validated by
    # whoever handles it - and kept as the raw JSON object until then, which also lets a request
    # with a malformed body be answered. See decoded_rpc for how the variants are told apart
    id: str | int
    method: str
    params: Mapping[str, Any] = Default(factory=dict[str, Any])


@final
class RpcNotification(State):
    method: str
    params: Mapping[str, Any] = Default(factory=dict[str, Any])


@final
class RpcResponse(State):
    id: str | int
    result: Mapping[str, Any]


@final
class RpcErrorResponse(State):
    id: str | int
    error: RpcError


@final
class RpcUnexpected(State):
    """A JSON object which is none of the messages, i.e. a response without a result or an id."""


type RpcMessage = RpcRequest | RpcNotification | RpcResponse | RpcErrorResponse | RpcUnexpected


def decoded_rpc(
    payload: Mapping[str, Any] | BasicValue,
    /,
) -> RpcMessage | None:
    """Decode a JSON-RPC message, ``None`` when it is not a JSON object."""
    if not isinstance(payload, Mapping):
        return None

    message: RpcRequest | RpcNotification | RpcResponse | RpcErrorResponse | None
    # the kind is told by the keys, which the validation would drop or tolerate: an id is a string
    # or an integer (a boolean is not, it equals 0 and 1), a message with an id is never a
    # notification and a response with an error is an error, even when it has a result as well
    if "id" in payload and not _is_identifier(payload["id"]):
        message = None
    elif "method" in payload:
        message = (
            parsed(RpcRequest, payload) if "id" in payload else parsed(RpcNotification, payload)
        )
    elif "error" in payload:
        message = parsed(RpcErrorResponse, payload)
    else:
        message = parsed(RpcResponse, payload)

    return RpcUnexpected() if message is None else message


def _is_identifier(value: object) -> bool:
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


@final
class Empty(State):
    pass


@final
class Identified(State):
    id: str


@final
class StartedThread(State):
    thread: Identified
    model: str


@final
class StartedTurn(State):
    turn: Identified


@final
class NotificationScope(State):
    thread_id: Annotated[str | None, Alias("threadId")] = None
    turn_id: Annotated[str | None, Alias("turnId")] = None


@final
class ToolScope(State):
    thread_id: Annotated[str, Alias("threadId")]
    turn_id: Annotated[str, Alias("turnId")]


@final
class TurnEnd(State):
    id: str


@final
class TurnWatchParams(State):
    turn: TurnEnd


@final
class TurnWatch(State):
    # the end of a turn is the only thing the transport has to know about the messages
    method: Literal["turn/completed"]
    params: TurnWatchParams


# notifications


@final
class TextDelta(State):
    item_id: Annotated[str, Alias("itemId")]
    delta: str


@final
class ErrorBody(State):
    # the native CodexErrorInfo is a string or an object of one member, see error_kind
    codex_error_info: Annotated[str | Mapping[str, Any] | None, Alias("codexErrorInfo")] = None


@final
class ErrorNotification(State):
    error: ErrorBody
    will_retry: Annotated[bool, Alias("willRetry")]


@final
class HttpDetail(State):
    http_status_code: Annotated[int | None, Alias("httpStatusCode")] = None


@final
class CompletedTurnBody(State):
    id: str
    status: str
    duration_ms: Annotated[int | None, Alias("durationMs")] = None
    error: ErrorBody | None = None


@final
class CompletedTurn(State):
    turn: CompletedTurnBody


@final
class LoginCompleted(State):
    success: bool


@final
class TokenUsageBreakdown(State):
    input_tokens: Annotated[int, Alias("inputTokens")]
    cached_input_tokens: Annotated[int, Alias("cachedInputTokens")]
    cache_write_input_tokens: Annotated[int | None, Alias("cacheWriteInputTokens")] = None
    output_tokens: Annotated[int, Alias("outputTokens")]
    reasoning_output_tokens: Annotated[int, Alias("reasoningOutputTokens")]
    total_tokens: Annotated[int, Alias("totalTokens")]


@final
class TokenUsage(State):
    last: TokenUsageBreakdown
    total: TokenUsageBreakdown
    model_context_window: Annotated[int | None, Alias("modelContextWindow")] = None


@final
class TokenUsageNotification(State):
    token_usage: Annotated[TokenUsage, Alias("tokenUsage")]


@final
class WarningNotice(State):
    message: str


@final
class ConfigWarning(State):
    summary: str
    details: str | None = None
    path: str | None = None


@final
class DeprecationNotice(State):
    summary: str
    details: str | None = None


@final
class McpStatus(State):
    status: str
    name: str
    error: str | None = None
    failure_reason: Annotated[str | None, Alias("failureReason")] = None


@final
class ModelRerouted(State):
    to_model: Annotated[str, Alias("toModel")]
    from_model: Annotated[str, Alias("fromModel")]
    reason: str


# thread items


@final
class TextPart(State):
    type: Literal["text", "inputText"]
    text: str


@final
class OtherPart(State):
    type: str


@final
class ToolFailure(State):
    message: str


@final
class ToolResult(State):
    content: Sequence[TextPart | OtherPart]


@final
class FileChangeKind(State):
    type: str


@final
class FileUpdate(State):
    path: str
    kind: FileChangeKind


@final
class OtherChange(State):
    pass


@final
class AgentMessage(State):
    type: Literal["agentMessage"]
    id: str
    text: str
    phase: str | None = None


@final
class Reasoning(State):
    type: Literal["reasoning"]
    id: str
    summary: Sequence[str] | None = None


@final
class UserMessage(State):
    type: Literal["userMessage"]


@final
class CommandExecution(State):
    type: Literal["commandExecution"]
    id: str
    status: str
    command: str
    cwd: str
    aggregated_output: Annotated[str | None, Alias("aggregatedOutput")] = None
    exit_code: Annotated[int | None, Alias("exitCode")] = None
    duration_ms: Annotated[int | None, Alias("durationMs")] = None


@final
class FileChange(State):
    type: Literal["fileChange"]
    id: str
    status: str
    changes: Sequence[FileUpdate | OtherChange]


@final
class McpToolCall(State):
    type: Literal["mcpToolCall"]
    id: str
    status: str
    server: str
    tool: str
    arguments: BasicValue
    error: ToolFailure | None = None
    result: ToolResult | None = None
    duration_ms: Annotated[int | None, Alias("durationMs")] = None


@final
class WebSearch(State):
    type: Literal["webSearch"]
    id: str
    query: str


@final
class DynamicToolCall(State):
    type: Literal["dynamicToolCall"]
    id: str
    status: str
    tool: str
    arguments: BasicValue
    success: bool | None = None
    content_items: Annotated[Sequence[TextPart | OtherPart] | None, Alias("contentItems")] = None
    duration_ms: Annotated[int | None, Alias("durationMs")] = None


@final
class ImageView(State):
    type: Literal["imageView"]
    id: str
    path: str


@final
class OtherToolItem(State):
    type: Literal["collabAgentToolCall", "imageGeneration"]
    id: str
    status: str


@final
class OtherItem(State):
    # an item which is not known, or a known one which does not match its shape
    type: str
    id: str | None = None
    status: str | None = None


@final
class ItemNotification(State):
    item: (
        AgentMessage
        | Reasoning
        | UserMessage
        | CommandExecution
        | FileChange
        | McpToolCall
        | WebSearch
        | DynamicToolCall
        | ImageView
        | OtherToolItem
        | OtherItem
    )


# requests of the server


@final
class ToolCallParams(State):
    namespace: str | None = None
    tool: str
    arguments: Mapping[str, Any]


@final
class NetworkContext(State):
    host: str
    protocol: Literal["http", "https", "socks5Tcp", "socks5Udp"]


@final
class CommandApprovalParams(State):
    item_id: Annotated[str, Alias("itemId")]
    command: str | None = None
    cwd: str | None = None
    reason: str | None = None
    # an older server sends no kind at all
    kind: Literal["command", "writeStdin", "humanCommand"] | None = None
    network_approval_context: Annotated[NetworkContext | None, Alias("networkApprovalContext")] = (
        None
    )
    additional_permissions: Annotated[
        Mapping[str, Any] | None,
        Alias("additionalPermissions"),
    ] = None
    available_decisions: Annotated[Sequence[BasicValue] | None, Alias("availableDecisions")] = None


@final
class LegacyCommandApprovalParams(State):
    call_id: Annotated[str, Alias("callId")]
    command: Sequence[str]
    cwd: str
    reason: str | None = None


@final
class FileChangeApprovalParams(State):
    item_id: Annotated[str, Alias("itemId")]
    reason: str | None = None
    grant_root: Annotated[str | None, Alias("grantRoot")] = None


@final
class LegacyFileChangeApprovalParams(State):
    call_id: Annotated[str, Alias("callId")]
    reason: str | None = None
    grant_root: Annotated[str | None, Alias("grantRoot")] = None


@final
class TokenRefreshParams(State):
    reason: str
    previous_account_id: Annotated[str | None, Alias("previousAccountId")] = None


# stored and bundled documents


@final
class SessionThread(State):
    # the thread mapping record of a session, besides the fields of its stamp
    thread_id: str
    tools_hash: str
    instructions_hash: str
    pending: bool = False


@final
class ModelCatalog(State):
    # only the shape is checked, the entries are passed on as they are
    models: Sequence[Mapping[str, Any]]
