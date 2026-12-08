from collections.abc import Mapping, Sequence
from typing import Final, Literal, final

from haiway import BasicValue, Default, Missing, State, ctx

from draive.claude._wire import (
    WireAnyResult,
    WireAssistant,
    WireCompactBoundary,
    WireContentBlockDelta,
    WireControlCancel,
    WireControlRequest,
    WireControlResponse,
    WireEntry,
    WireErrorResult,
    WireInit,
    WireMalformedPermission,
    WireMalformedResult,
    WireMcpServer,
    WireMcpServerError,
    WireMessage,
    WireNamed,
    WireOther,
    WirePluginError,
    WireRateLimit,
    WireRetry,
    WireStreamEvent,
    WireSuccessResult,
    WireText,
    WireTextDelta,
    WireTextPart,
    WireThinking,
    WireThinkingDelta,
    WireToolResult,
    WireToolUse,
    WireUnsupportedControl,
    WireUser,
    decode_message,
)

__all__ = (
    "ClaudeCodeCompacted",
    "ClaudeCodeDelta",
    "ClaudeCodeErrorKind",
    "ClaudeCodeEvent",
    "ClaudeCodeFailure",
    "ClaudeCodeLoadError",
    "ClaudeCodeMCPServer",
    "ClaudeCodeMCPStatus",
    "ClaudeCodeRateLimit",
    "ClaudeCodeReasoning",
    "ClaudeCodeReasoningDelta",
    "ClaudeCodeResult",
    "ClaudeCodeRetrying",
    "ClaudeCodeStarted",
    "ClaudeCodeSuccess",
    "ClaudeCodeText",
    "ClaudeCodeToolResult",
    "ClaudeCodeToolUse",
    "ClaudeCodeUsage",
    "events_of",
    "parse_events",
)


_CONNECTOR_SOURCE: Final[str] = "claudeai"
_UNAVAILABLE_STATUSES: Final[Sequence[str]] = ("failed", "needs-auth")


type ClaudeCodeMCPStatus = Literal[
    "connected", "failed", "needs-auth", "pending", "disabled", "unknown"
]


@final
class ClaudeCodeMCPServer(State):
    """MCP server reported by Claude Code, whether it was connected or not.

    Attributes
    ----------
    name
        Name of the server, connectors of the account are named ``claude.ai <Name>``.
    status
        Status reported by Claude Code, ``unknown`` for one this version does not know.
    source
        Where the server comes from when reported, connectors of the account are ``claudeai``.
    """

    name: str
    status: ClaudeCodeMCPStatus
    source: str | None = None

    @property
    def connected(self) -> bool:
        """Whether the server is connected."""
        return self.status == "connected"


type ClaudeCodeErrorKind = Literal[
    "authentication",
    "rate_limit",
    "overloaded",
    "context_overflow",
    "max_turns",
    "max_budget",
    "structured_output",
    "other",
]


_STATUS_UNAUTHORIZED: Final[int] = 401
_STATUS_RATE_LIMITED: Final[int] = 429
_STATUS_OVERLOADED: Final[int] = 529


@final
class ClaudeCodeLoadError(State):
    """Configuration entry Claude Code did not load, reported by ``system`` ``init``.

    Attributes
    ----------
    name
        Name of the MCP server, or of the plugin.
    category
        Category of the error reported by Claude Code, an open set - treat the ones you do not
        know as a generic failure.
    message
        Description of the error, display text which can echo the configuration - the credential
        and the other secrets of the launch are redacted from it.
    """

    name: str
    category: str
    message: str


@final
class ClaudeCodeStarted(State):
    """The run reported its session, ``system`` ``init`` of the stream."""

    session_id: str
    model: str | None = None
    version: str | None = None
    permission_mode: str | None = None
    api_key_source: str | None = None
    tools: Sequence[str] = ()
    mcp_servers: Sequence[ClaudeCodeMCPServer] = ()
    plugins: Sequence[str] = ()
    mcp_server_errors: Sequence[ClaudeCodeLoadError] = ()  # configured servers which were skipped
    plugin_errors: Sequence[ClaudeCodeLoadError] = ()

    @property
    def failed_mcp_servers(self) -> Sequence[str]:
        """Names of the configured MCP servers which are not connected, connectors excluded."""
        return tuple(
            server.name
            for server in self.mcp_servers
            if not server.connected and server.source != _CONNECTOR_SOURCE
        )

    @property
    def unavailable_connectors(self) -> Sequence[str]:
        """Names of the connectors of the account which failed or need an authorization."""
        return tuple(
            server.name
            for server in self.mcp_servers
            if server.source == _CONNECTOR_SOURCE and server.status in _UNAVAILABLE_STATUSES
        )

    @property
    def failed_connectors(self) -> Sequence[str]:
        """Names of the connectors of the account which failed to connect - the ones which need
        an authorization are not among them, most were never authorized by the account."""
        return tuple(
            server.name
            for server in self.mcp_servers
            if server.source == _CONNECTOR_SOURCE and server.status == "failed"
        )


@final
class ClaudeCodeText(State):
    """Complete text block of an assistant message."""

    text: str
    parent: str | None = None  # tool use of the main agent the subagent text belongs to


@final
class ClaudeCodeDelta(State):
    """Text fragment of the message being generated, a preview of its complete text block."""

    text: str


@final
class ClaudeCodeReasoning(State):
    """Complete thinking block of an assistant message, redacted ones are not reported."""

    text: str
    parent: str | None = None  # tool use of the main agent the subagent thinking belongs to


@final
class ClaudeCodeReasoningDelta(State):
    """Thinking fragment of the message being generated, a preview of its complete block."""

    text: str


@final
class ClaudeCodeCompacted(State):
    """The context of the session was compacted, ``system`` ``compact_boundary`` of the stream.

    Attributes
    ----------
    trigger
        What started the compaction, ``auto`` or ``manual``.
    pre_tokens
        Size of the context before the compaction in tokens.
    post_tokens
        Size of the context after the compaction in tokens, when reported.
    """

    trigger: str
    pre_tokens: int
    post_tokens: int | None = None


@final
class ClaudeCodeRetrying(State):
    """An API request failed and is retried, ``system`` ``api_retry`` of the stream.

    Attributes
    ----------
    attempt
        Number of the attempt which failed, starting at 1.
    max_retries
        Retries permitted for the cause of the failure.
    delay_ms
        Time until the next attempt in milliseconds.
    error_status
        HTTP status of the failed attempt, ``None`` when it got no response.
    error
        Category of the error reported by Claude Code, i.e. ``rate_limit`` or ``overloaded``.
    """

    attempt: int
    max_retries: int = 0
    delay_ms: int = 0
    error_status: int | None = None
    error: str | None = None


@final
class ClaudeCodeRateLimit(State):
    """Rate limit state of the claude.ai subscription, ``rate_limit_event`` of the stream.

    Attributes
    ----------
    status
        ``allowed``, ``allowed_warning`` or ``rejected``, as reported.
    rate_limit_type
        The limit it applies to, i.e. ``five_hour`` or ``seven_day``, when reported.
    resets_at
        When the limit resets as reported by Claude Code, when reported.
    utilization
        Share of the limit already used, when reported.
    overage_status
        Status of the overage usage, when reported.
    """

    status: str
    rate_limit_type: str | None = None
    resets_at: int | float | None = None
    utilization: float | None = None
    overage_status: str | None = None


@final
class ClaudeCodeToolUse(State):
    """Request of the agent to use a tool."""

    identifier: str
    tool: str
    arguments: Mapping[str, BasicValue] = Default(factory=dict[str, BasicValue])
    parent: str | None = None


@final
class ClaudeCodeToolResult(State):
    """Result of the tool use reported back to the agent."""

    identifier: str
    content: str
    failed: bool = False
    parent: str | None = None


@final
class ClaudeCodeUsage(State):
    """Tokens and cost consumed by a model within the run."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float | None = None


@final
class ClaudeCodeSuccess(State):
    """The run ended with an answer.

    Attributes
    ----------
    text
        Final text of the run.
    """

    text: str = ""
    structured_output: Mapping[str, BasicValue] | Missing = Missing


@final
class ClaudeCodeFailure(State):
    """The run ended with an error - an API failure, a reached limit, ...

    Claude Code still reports ``subtype`` ``success`` for some of them.

    Attributes
    ----------
    reason
        Description of the error, the text of the result or its subtype.
    subtype
        Subtype of the result reported by Claude Code, i.e. ``error_max_turns``.
    api_error_status
        HTTP status of the API failure which ended the run, when it was one.
    terminal_reason
        Reason reported by Claude Code for ending the run, i.e. ``api_error``.
    api_error_type
        Type of the API failure which ended the run, i.e. ``authentication_error``.
    startup_failure
        Reason reported by Claude Code for not starting the run at all, i.e.
        ``sandbox_required_unavailable``.
    """

    reason: str
    subtype: str | None = None
    api_error_status: int | None = None
    terminal_reason: str | None = None
    api_error_type: str | None = None
    startup_failure: str | None = None

    @property
    def kind(self) -> ClaudeCodeErrorKind:
        """What kind of failure it is, derived from the fields of the failure."""
        # the first match wins, the order is the precedence
        matches: tuple[tuple[bool, ClaudeCodeErrorKind], ...] = (
            (
                self.api_error_status == _STATUS_UNAUTHORIZED
                or self.api_error_type == "authentication_error",
                "authentication",
            ),
            (self.subtype == "error_max_structured_output_retries", "structured_output"),
            (self.subtype == "error_max_turns", "max_turns"),
            (self.subtype == "error_max_budget_usd", "max_budget"),
            (self.terminal_reason == "prompt_too_long", "context_overflow"),
            (
                self.api_error_status == _STATUS_RATE_LIMITED
                or self.api_error_type == "rate_limit_error",
                "rate_limit",
            ),
            (
                self.api_error_status == _STATUS_OVERLOADED
                or self.api_error_type == "overloaded_error",
                "overloaded",
            ),
        )
        for matched, kind in matches:
            if matched:
                return kind

        return "other"

    @property
    def authentication_failed(self) -> bool:
        """Whether the API rejected the credential of the run."""
        return self.kind == "authentication"


@final
class ClaudeCodeResult(State):
    """Outcome of the run and what it consumed, the last event of a stream.

    Attributes
    ----------
    outcome
        The answer or the error the run ended with.
    """

    outcome: ClaudeCodeSuccess | ClaudeCodeFailure
    session_id: str | None = None
    turns: int = 0
    duration_ms: int = 0
    cost_usd: float | None = None
    permission_denials: int = 0
    usage: Sequence[ClaudeCodeUsage] = ()
    stop_reason: str | None = None
    duration_api_ms: int | None = None

    @property
    def failed(self) -> bool:
        return isinstance(self.outcome, ClaudeCodeFailure)

    @property
    def input_tokens(self) -> int:
        """Input tokens of all models, without the cached ones."""
        return sum(usage.input_tokens for usage in self.usage)

    @property
    def output_tokens(self) -> int:
        """Output tokens of all models."""
        return sum(usage.output_tokens for usage in self.usage)

    @property
    def cache_read_tokens(self) -> int:
        """Input tokens of all models served from the cache."""
        return sum(usage.cache_read_tokens for usage in self.usage)

    @property
    def cache_write_tokens(self) -> int:
        """Input tokens of all models written to the cache."""
        return sum(usage.cache_creation_tokens for usage in self.usage)


type ClaudeCodeEvent = (
    ClaudeCodeStarted
    | ClaudeCodeText
    | ClaudeCodeDelta
    | ClaudeCodeReasoning
    | ClaudeCodeReasoningDelta
    | ClaudeCodeToolUse
    | ClaudeCodeToolResult
    | ClaudeCodeCompacted
    | ClaudeCodeRetrying
    | ClaudeCodeRateLimit
    | ClaudeCodeResult
)


def parse_events(
    line: bytes | str,
    /,
) -> Sequence[ClaudeCodeEvent]:
    """Parse a line of the Claude Code output stream into the events it carries.

    Lines which are not JSON objects or carry anything the run does not need are ignored,
    one assistant message can carry several events.

    Parameters
    ----------
    line
        Single line of the ``stream-json`` output.

    Returns
    -------
    Sequence[ClaudeCodeEvent]
        Events in the order of the line, empty when there is nothing of interest.
    """
    message: WireMessage | None = decode_message(line)
    return () if message is None else events_of(message)


def events_of(
    message: WireMessage,
    /,
) -> Sequence[ClaudeCodeEvent]:
    """Events carried by a decoded message of the Claude Code output stream.

    Parameters
    ----------
    message
        Message decoded from a line of the ``stream-json`` output.

    Returns
    -------
    Sequence[ClaudeCodeEvent]
        Events in the order of the message, empty when there is nothing of interest.
    """
    events: Sequence[ClaudeCodeEvent] = ()  # whatever else stays within Claude Code
    match message:
        case WireInit():
            events = (_started(message),)

        case WireCompactBoundary(compact_metadata=metadata):
            events = (
                ClaudeCodeCompacted(
                    trigger=metadata.trigger,
                    pre_tokens=metadata.pre_tokens,
                    post_tokens=metadata.post_tokens,
                ),
            )

        case WireRetry():
            events = (
                ClaudeCodeRetrying(
                    attempt=message.attempt,
                    max_retries=message.max_retries,
                    delay_ms=message.retry_delay_ms,
                    error_status=message.error_status,
                    error=message.error,
                ),
            )

        case WireRateLimit(rate_limit_info=info):
            events = (
                ClaudeCodeRateLimit(
                    status=info.status,
                    rate_limit_type=info.rate_limit_type,
                    resets_at=info.resets_at,
                    utilization=info.utilization,
                    overage_status=info.overage_status,
                ),
            )

        case WireAssistant():
            events = _assistant(message)

        case WireUser():
            events = _tool_results(message)

        case WireStreamEvent():
            events = _delta(message)

        case WireSuccessResult() | WireErrorResult() | WireMalformedResult():
            events = (_result(message),)

        case (
            WireControlRequest()
            | WireMalformedPermission()
            | WireUnsupportedControl()
            | WireControlCancel()
            | WireControlResponse()
            | WireOther()
        ):
            pass  # control messages are answered by the process, the unknown ones are not needed

    return events


def _started(
    message: WireInit,
    /,
) -> ClaudeCodeStarted:
    return ClaudeCodeStarted(
        session_id=message.session_id,
        model=message.model,
        version=message.claude_code_version,
        permission_mode=message.permission_mode,
        api_key_source=message.api_key_source,
        tools=tuple(message.tools),
        # an entry without the name or the status can not be told apart from a failed server
        mcp_servers=tuple(
            ClaudeCodeMCPServer(
                name=server.name,
                status=_mcp_status(server.status),
                source=server.source,
            )
            for server in message.mcp_servers
            if isinstance(server, WireMcpServer)
        ),
        plugins=tuple(plugin.name for plugin in message.plugins if isinstance(plugin, WireNamed)),
        mcp_server_errors=tuple(
            ClaudeCodeLoadError(name=error.name, category=error.type, message=error.message)
            for error in message.mcp_server_errors
            if isinstance(error, WireMcpServerError)
        ),
        plugin_errors=tuple(
            ClaudeCodeLoadError(name=error.plugin, category=error.type, message=error.message)
            for error in message.plugin_errors
            if isinstance(error, WirePluginError)
        ),
    )


def _assistant(
    message: WireAssistant,
    /,
) -> Sequence[ClaudeCodeEvent]:
    if message.error or message.is_api_error_message:
        return ()  # a synthetic message describing the failure, the result reports it

    parent: str | None = message.parent_tool_use_id
    events: list[ClaudeCodeEvent] = []
    for block in message.message.content:
        match block:
            case WireText(text=text) if text:
                # also a blank block, its deltas were streamed already and have to be matched
                events.append(ClaudeCodeText(text=text, parent=parent))

            case WireThinking(thinking=thinking) if thinking:
                events.append(ClaudeCodeReasoning(text=thinking, parent=parent))

            case WireToolUse():
                events.append(
                    ClaudeCodeToolUse(
                        identifier=block.id,
                        tool=block.name,
                        arguments=block.input,
                        parent=parent,
                    )
                )

            case _:
                pass  # anything else stays within Claude Code

    return tuple(events)


def _tool_results(
    message: WireUser,
    /,
) -> Sequence[ClaudeCodeEvent]:
    # only results of tools are events, whoever wrote the rest of a user message - the input of the
    # caller and what Claude Code adds on its own (`isSynthetic`) - is not reported
    content: str | Sequence[WireToolResult | WireEntry] = message.message.content
    if isinstance(content, str):
        return ()

    return tuple(
        ClaudeCodeToolResult(
            identifier=block.tool_use_id,
            content=_tool_content(block.content),
            failed=block.is_error,
            parent=message.parent_tool_use_id,
        )
        for block in content
        if isinstance(block, WireToolResult)
    )


def _tool_content(
    content: str | Sequence[WireTextPart | WireEntry] | None,
    /,
) -> str:
    match content:
        case str():
            return content

        case None:
            return ""

        case parts:
            return "\n".join(part.text for part in parts if isinstance(part, WireTextPart))


def _delta(
    message: WireStreamEvent,
    /,
) -> Sequence[ClaudeCodeEvent]:
    if message.parent_tool_use_id is not None:
        return ()  # only the main agent is previewed

    match message.event:
        case WireContentBlockDelta(delta=WireTextDelta(text=text)) if text:
            return (ClaudeCodeDelta(text=text),)

        case WireContentBlockDelta(delta=WireThinkingDelta(thinking=thinking)) if thinking:
            return (ClaudeCodeReasoningDelta(text=thinking),)

        case _:
            return ()


def _result(
    message: WireAnyResult,
    /,
) -> ClaudeCodeResult:
    # a success with a malformed field validates only as an error result
    if isinstance(message, WireMalformedResult) or (
        isinstance(message, WireErrorResult) and message.subtype == "success"
    ):
        # ends the run as any failed result does, otherwise the process waits for its input
        ctx.log_debug("Claude Code reported a malformed result")
        return ClaudeCodeResult(
            outcome=ClaudeCodeFailure(reason="the result of the run is malformed"),
        )

    subtype: str | None = message.subtype
    text: str = message.result or ""
    outcome: ClaudeCodeSuccess | ClaudeCodeFailure
    # Claude Code reports `success` even for a turn which failed with an API error
    if isinstance(message, WireErrorResult) or message.is_error:
        # a run which failed before its first turn describes itself only by its errors
        errors: str = "; ".join(message.errors) if isinstance(message, WireErrorResult) else ""
        outcome = ClaudeCodeFailure(
            reason=text or errors or subtype or "the run failed",
            subtype=subtype,
            api_error_status=message.api_error_status or None,
            terminal_reason=message.terminal_reason,
            api_error_type=message.api_error_type,
            startup_failure=(
                message.startup_failure_reason if isinstance(message, WireErrorResult) else None
            ),
        )

    else:
        outcome = ClaudeCodeSuccess(
            text=text,
            structured_output=Missing
            if message.structured_output is None
            else message.structured_output,
        )

    return ClaudeCodeResult(
        outcome=outcome,
        session_id=message.session_id,
        turns=message.num_turns,
        duration_ms=message.duration_ms,
        cost_usd=message.total_cost_usd,
        permission_denials=len(message.permission_denials),
        usage=tuple(
            ClaudeCodeUsage(
                model=model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens,
                cache_creation_tokens=usage.cache_creation_input_tokens,
                cost_usd=usage.cost_usd,
            )
            for model, usage in message.model_usage.items()
        ),
        stop_reason=message.stop_reason,
        duration_api_ms=message.duration_api_ms,
    )


def _mcp_status(
    value: str,
    /,
) -> ClaudeCodeMCPStatus:
    match value:
        case "connected" | "failed" | "needs-auth" | "pending" | "disabled" as status:
            return status

        case _:
            return "unknown"
