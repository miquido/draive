import json
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, final

from haiway import Alias, BasicValue, Default, State, ValidationError, ctx

__all__ = (
    "WireAnyResult",
    "WireAssistant",
    "WireCanUseTool",
    "WireCompactBoundary",
    "WireContentBlockDelta",
    "WireControlCancel",
    "WireControlRequest",
    "WireControlResponse",
    "WireEntry",
    "WireErrorResult",
    "WireInit",
    "WireInitializeFailure",
    "WireInitializeSuccess",
    "WireInitialized",
    "WireInvalidCanUseTool",
    "WireMalformedPermission",
    "WireMalformedResult",
    "WireMcpServer",
    "WireMcpServerError",
    "WireMessage",
    "WireMessageDelta",
    "WireMessageStart",
    "WireNamed",
    "WireOther",
    "WirePermissionDenial",
    "WirePluginError",
    "WireRateLimit",
    "WireRetry",
    "WireRule",
    "WireStreamEvent",
    "WireSuccessResult",
    "WireSuggestion",
    "WireText",
    "WireTextDelta",
    "WireTextPart",
    "WireThinking",
    "WireThinkingDelta",
    "WireToolResult",
    "WireToolUse",
    "WireUnrecognized",
    "WireUnsupportedControl",
    "WireUser",
    "decode_message",
)


@final
class WireUnrecognized(State):
    """Entry of any shape - an element which is not of interest, or not the expected one."""


# an element of a list which is not an object at all must not drop its valid neighbors
type WireEntry = WireUnrecognized | str | int | float | bool | Sequence[object] | None


@final
class WireMcpServer(State):
    name: str
    status: str
    source: str | None = None


@final
class WireNamed(State):
    name: str


@final
class WireMcpServerError(State):
    name: str
    type: str
    message: str


@final
class WirePluginError(State):
    plugin: str
    type: str
    message: str


@final
class WireInit(State):
    type: Literal["system"]
    subtype: Literal["init"]
    session_id: str
    model: str | None = None
    claude_code_version: str | None = None
    permission_mode: Annotated[str | None, Alias("permissionMode")] = None
    api_key_source: Annotated[str | None, Alias("apiKeySource")] = None
    tools: Sequence[str] = ()
    mcp_servers: Sequence[WireMcpServer | WireEntry] = ()
    plugins: Sequence[WireNamed | WireEntry] = ()
    mcp_server_errors: Sequence[WireMcpServerError | WireEntry] = ()
    plugin_errors: Sequence[WirePluginError | WireEntry] = ()


@final
class WireCompactMetadata(State):
    trigger: str
    pre_tokens: int
    post_tokens: int | None = None


@final
class WireCompactBoundary(State):
    type: Literal["system"]
    subtype: Literal["compact_boundary"]
    compact_metadata: WireCompactMetadata


@final
class WireRetry(State):
    type: Literal["system"]
    subtype: Literal["api_retry"]
    attempt: int
    max_retries: int = 0
    retry_delay_ms: int = 0
    error_status: int | None = None
    error: str | None = None


@final
class WireRateLimitInfo(State):
    status: str
    rate_limit_type: Annotated[str | None, Alias("rateLimitType")] = None
    resets_at: Annotated[int | float | None, Alias("resetsAt")] = None
    utilization: float | None = None
    overage_status: Annotated[str | None, Alias("overageStatus")] = None


@final
class WireRateLimit(State):
    type: Literal["rate_limit_event"]
    rate_limit_info: WireRateLimitInfo


@final
class WireText(State):
    type: Literal["text"]
    text: str


@final
class WireThinking(State):
    type: Literal["thinking"]
    thinking: str = ""  # a redacted block has no text, and so does one which was not displayed


@final
class WireToolUse(State):
    type: Literal["tool_use"]
    id: str
    name: str
    input: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])


@final
class WireAssistantContent(State):
    content: Sequence[WireText | WireThinking | WireToolUse | WireEntry] = ()


@final
class WireAssistant(State):
    type: Literal["assistant"]
    message: WireAssistantContent
    parent_tool_use_id: str | None = None
    error: str | None = None  # synthetic message describing a failure
    is_api_error_message: bool = False


@final
class WireTextPart(State):
    text: str


@final
class WireToolResult(State):
    type: Literal["tool_result"]
    tool_use_id: str
    content: str | Sequence[WireTextPart | WireEntry] | None = None
    is_error: bool = False


@final
class WireUserContent(State):
    content: str | Sequence[WireToolResult | WireEntry] = ()


@final
class WireUser(State):
    type: Literal["user"]
    message: WireUserContent
    parent_tool_use_id: str | None = None


@final
class WireTextDelta(State):
    type: Literal["text_delta"]
    text: str


@final
class WireThinkingDelta(State):
    type: Literal["thinking_delta"]
    thinking: str


@final
class WireContentBlockDelta(State):
    type: Literal["content_block_delta"]
    delta: WireTextDelta | WireThinkingDelta | WireUnrecognized


@final
class WireRequestUsage(State):
    input_tokens: int
    # the API reports the cache counts as null when the request does not use the cache
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


@final
class WireStartedMessage(State):
    id: str
    model: str
    usage: WireRequestUsage  # its output tokens are not final, the delta reports them


@final
class WireMessageStart(State):
    type: Literal["message_start"]
    message: WireStartedMessage


@final
class WireDeltaUsage(State):
    output_tokens: int


@final
class WireMessageDelta(State):
    type: Literal["message_delta"]
    usage: WireDeltaUsage


@final
class WireStreamEvent(State):
    type: Literal["stream_event"]
    event: WireContentBlockDelta | WireMessageStart | WireMessageDelta | WireUnrecognized
    parent_tool_use_id: str | None = None
    api_message_id: str | None = None  # the request of the event, the delta has no other
    ttft_ms: int | None = None  # time to the first token, with the start of the message


@final
class WireUsage(State):
    input_tokens: Annotated[int, Alias("inputTokens")] = 0
    output_tokens: Annotated[int, Alias("outputTokens")] = 0
    cache_read_input_tokens: Annotated[int, Alias("cacheReadInputTokens")] = 0
    cache_creation_input_tokens: Annotated[int, Alias("cacheCreationInputTokens")] = 0
    thinking_tokens: Annotated[int, Alias("thinkingTokens")] = 0
    web_search_requests: Annotated[int, Alias("webSearchRequests")] = 0
    cost_usd: Annotated[float | None, Alias("costUSD")] = None
    context_window: Annotated[int | None, Alias("contextWindow")] = None
    max_output_tokens: Annotated[int | None, Alias("maxOutputTokens")] = None


@final
class WirePermissionDenial(State):
    tool_name: str
    tool_use_id: str  # the input of the tool is never read, it can carry anything


@final
class WireSuccessResult(State):
    type: Literal["result"]
    subtype: Literal["success"] | None = None  # a result without the subtype is a success
    is_error: bool = False  # Claude Code reports a failed turn as a success with the flag set
    result: str | None = None
    structured_output: Mapping[str, BasicValue] | None = None
    api_error_status: int | None = None
    terminal_reason: str | None = None
    api_error_type: str | None = None
    session_id: str | None = None
    num_turns: int = 0
    duration_ms: int = 0
    duration_api_ms: int | None = None  # of the whole session, also of the earlier processes
    total_cost_usd: float | None = None  # of the whole session, also of the earlier processes
    ttft_ms: int | None = None
    permission_denials: Sequence[WirePermissionDenial | WireEntry] = ()
    stop_reason: str | None = None
    # of this process only, with its subagents - `modelUsage` is of the whole session
    model_usage_since_last_result: Mapping[str, WireUsage] = Default(factory=dict[str, WireUsage])


@final
class WireErrorResult(State):
    type: Literal["result"]
    subtype: str  # i.e. error_max_turns, an open set
    is_error: bool = False
    result: str | None = None
    errors: Sequence[str] = ()
    api_error_status: int | None = None
    terminal_reason: str | None = None
    api_error_type: str | None = None
    startup_failure_reason: str | None = None
    session_id: str | None = None
    num_turns: int = 0
    duration_ms: int = 0
    duration_api_ms: int | None = None  # of the whole session, also of the earlier processes
    total_cost_usd: float | None = None  # of the whole session, also of the earlier processes
    ttft_ms: int | None = None
    permission_denials: Sequence[WirePermissionDenial | WireEntry] = ()
    stop_reason: str | None = None
    # of this process only, with its subagents - `modelUsage` is of the whole session
    model_usage_since_last_result: Mapping[str, WireUsage] = Default(factory=dict[str, WireUsage])


@final
class WireMalformedResult(State):
    type: Literal["result"]


type WireAnyResult = WireSuccessResult | WireErrorResult | WireMalformedResult


@final
class WireRule(State):
    tool_name: Annotated[str, Alias("toolName")]
    rule_content: Annotated[str | None, Alias("ruleContent")] = None


@final
class WireSuggestion(State):
    type: Literal["addRules", "replaceRules"]
    behavior: Literal["allow", "deny", "ask"]
    rules: Sequence[WireRule | WireUnrecognized] = ()


@final
class WireCanUseTool(State):
    subtype: Literal["can_use_tool"]
    tool_name: str
    input: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])
    tool_use_id: str | None = None
    description: str | None = None
    decision_reason: str | None = None
    blocked_path: str | None = None
    title: str | None = None
    display_name: str | None = None
    agent_id: str | None = None
    suppress_always_allow_rule: bool = False
    permission_suggestions: Sequence[WireSuggestion | WireUnrecognized] = ()


@final
class WireInvalidCanUseTool(State):
    subtype: Literal["can_use_tool"]


@final
class WireControlRequest(State):
    type: Literal["control_request"]
    request_id: str
    request: WireCanUseTool


@final
class WireMalformedPermission(State):
    type: Literal["control_request"]
    request_id: str
    request: WireInvalidCanUseTool


@final
class WireUnsupportedControl(State):
    type: Literal["control_request"]
    request_id: str


@final
class WireInitialized(State):
    # whether what was sent with the request is applied - not reported by a process which does
    # not take it
    disallowed_tools_applied: BasicValue = None
    additional_directories_applied: BasicValue = None
    plugins_applied: BasicValue = None
    settings_applied: BasicValue = None
    mcp_servers_applied: BasicValue = None
    # the subagents the process knows, no flag reports the ones which were sent
    agents: Sequence[WireNamed | WireEntry] = ()


@final
class WireInitializeSuccess(State):
    subtype: Literal["success"]
    request_id: str
    response: WireInitialized


@final
class WireInitializeFailure(State):
    subtype: Literal["error"]
    request_id: str


@final
class WireControlResponse(State):
    type: Literal["control_response"]
    response: WireInitializeSuccess | WireInitializeFailure


@final
class WireControlCancel(State):
    type: Literal["control_cancel_request"]
    request_id: str


@final
class WireOther(State):
    type: str


type WireMessage = (
    WireInit
    | WireCompactBoundary
    | WireRetry
    | WireRateLimit
    | WireAssistant
    | WireUser
    | WireStreamEvent
    | WireSuccessResult
    | WireErrorResult
    | WireMalformedResult
    | WireControlRequest
    | WireMalformedPermission
    | WireUnsupportedControl
    | WireControlCancel
    | WireControlResponse
    | WireOther
)


@final
class _Line(State):
    message: WireMessage


def decode_message(
    line: bytes | str,
    /,
) -> WireMessage | None:
    """Decode a line of the Claude Code output stream, ``None`` when it is not a message."""
    try:
        return _Line.from_mapping({"message": json.loads(line)}, ignore_extra=True).message

    # a nesting deeper than the parser or the validation follows raises RecursionError
    except (ValidationError, ValueError, TypeError, RecursionError) as exc:
        # the class only, the text of an error can echo the payload
        ctx.log_debug(f"Skipped a malformed Claude Code stream line ({type(exc).__name__})")
        return None
