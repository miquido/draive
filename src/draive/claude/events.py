import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, Literal, cast, final

from haiway import BasicValue, Default, Missing, State

from draive.claude._json import (
    integer_of,
    is_integer,
    is_number,
    mapping_of,
    number_of,
    sequence_of,
    string_of,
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
    "parse_events",
    "parse_payload",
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
        Description of the error, display text which can echo the configuration.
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
    try:
        payload: Mapping[str, Any] | None = mapping_of(json.loads(line))

    except ValueError:
        return ()

    return () if payload is None else parse_payload(payload)


def parse_payload(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    """Parse a decoded line of the Claude Code output stream into the events it carries.

    Parameters
    ----------
    payload
        JSON object of a line of the ``stream-json`` output.

    Returns
    -------
    Sequence[ClaudeCodeEvent]
        Events in the order of the line, empty when there is nothing of interest.
    """
    parser = _PARSERS.get(payload.get("type"))
    return parser(payload) if parser is not None else ()


def _ignored(
    _: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    return ()


def _system(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    match payload.get("subtype"):
        case "init":
            return _started(payload)

        case "compact_boundary":
            return _compacted(payload)

        case "api_retry":
            return _retrying(payload)

        case _:
            return ()


def _started(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    session_id: str | None = string_of(payload.get("session_id"))
    if session_id is None:
        return ()

    return (
        ClaudeCodeStarted(
            session_id=session_id,
            model=string_of(payload.get("model")),
            version=string_of(payload.get("claude_code_version")),
            permission_mode=string_of(payload.get("permissionMode")),
            api_key_source=string_of(payload.get("apiKeySource")),
            tools=tuple(
                item for item in sequence_of(payload.get("tools")) if isinstance(item, str)
            ),
            mcp_servers=_mcp_servers(payload.get("mcp_servers")),
            plugins=_names(payload.get("plugins")),
            mcp_server_errors=_load_errors(payload.get("mcp_server_errors"), name="name"),
            plugin_errors=_load_errors(payload.get("plugin_errors"), name="plugin"),
        ),
    )


def _compacted(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    metadata: Mapping[str, Any] | None = mapping_of(payload.get("compact_metadata"))
    if metadata is None:
        return ()

    trigger: str | None = string_of(metadata.get("trigger"))
    pre_tokens: Any = metadata.get("pre_tokens")
    if trigger is None or not is_integer(pre_tokens):
        return ()

    post_tokens: Any = metadata.get("post_tokens")
    return (
        ClaudeCodeCompacted(
            trigger=trigger,
            pre_tokens=pre_tokens,
            post_tokens=post_tokens if is_integer(post_tokens) else None,
        ),
    )


def _retrying(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    attempt: Any = payload.get("attempt")
    if not is_integer(attempt):
        return ()

    status: Any = payload.get("error_status")
    return (
        ClaudeCodeRetrying(
            attempt=attempt,
            max_retries=integer_of(payload.get("max_retries")),
            delay_ms=integer_of(payload.get("retry_delay_ms")),
            error_status=status if is_integer(status) else None,
            error=string_of(payload.get("error")),
        ),
    )


def _rate_limit(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    info: Mapping[str, Any] | None = mapping_of(payload.get("rate_limit_info"))
    if info is None:
        return ()

    status: str | None = string_of(info.get("status"))
    if status is None:
        return ()

    resets_at: Any = info.get("resetsAt")
    return (
        ClaudeCodeRateLimit(
            status=status,
            rate_limit_type=string_of(info.get("rateLimitType")),
            resets_at=resets_at if is_number(resets_at) else None,
            utilization=number_of(info.get("utilization")),
            overage_status=string_of(info.get("overageStatus")),
        ),
    )


def _assistant(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    if payload.get("error") or payload.get("is_api_error_message"):
        return ()  # a synthetic message describing the failure, the result reports it

    message: Mapping[str, Any] | None = mapping_of(payload.get("message"))
    if message is None:
        return ()

    parent: str | None = string_of(payload.get("parent_tool_use_id"))
    events: list[ClaudeCodeEvent] = []
    for item in sequence_of(message.get("content")):
        block: Mapping[str, Any] | None = mapping_of(item)
        if block is not None and (event := _block_event(block, parent=parent)) is not None:
            events.append(event)

    return tuple(events)


def _block_event(
    block: Mapping[str, Any],
    /,
    *,
    parent: str | None,
) -> ClaudeCodeEvent | None:
    match block.get("type"):
        case "text":
            text: str | None = string_of(block.get("text"))
            # also a blank block, its deltas were streamed already and have to be matched
            return ClaudeCodeText(text=text, parent=parent) if text else None

        case "thinking":
            # a redacted block has no text, and so does a thinking one which was not displayed
            thinking: str | None = string_of(block.get("thinking"))
            return ClaudeCodeReasoning(text=thinking, parent=parent) if thinking else None

        case "tool_use":
            identifier: str | None = string_of(block.get("id"))
            tool: str | None = string_of(block.get("name"))
            if identifier is None or tool is None:
                return None

            return ClaudeCodeToolUse(
                identifier=identifier,
                tool=tool,
                arguments=mapping_of(block.get("input")) or {},
                parent=parent,
            )

        case _:
            return None  # anything else stays within Claude Code


def _tool_results(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    # only results of tools are events, whoever wrote the rest of a user message - the input of the
    # caller and what Claude Code adds on its own (`isSynthetic`) - is not reported
    message: Mapping[str, Any] | None = mapping_of(payload.get("message"))
    if message is None:
        return ()

    parent: str | None = string_of(payload.get("parent_tool_use_id"))
    events: list[ClaudeCodeEvent] = []
    for item in sequence_of(message.get("content")):
        block: Mapping[str, Any] | None = mapping_of(item)
        if block is None or block.get("type") != "tool_result":
            continue

        identifier: str | None = string_of(block.get("tool_use_id"))
        if identifier is not None:
            events.append(
                ClaudeCodeToolResult(
                    identifier=identifier,
                    content=_tool_content(block.get("content")),
                    failed=block.get("is_error") is True,
                    parent=parent,
                )
            )

    return tuple(events)


def _tool_content(
    content: Any,
    /,
) -> str:
    if isinstance(content, str):
        return content

    texts: list[str] = []
    for item in sequence_of(content):
        block: Mapping[str, Any] | None = mapping_of(item)
        if block is not None and (text := string_of(block.get("text"))) is not None:
            texts.append(text)

    return "\n".join(texts)


def _delta(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    if payload.get("parent_tool_use_id") is not None:
        return ()  # only the main agent is previewed

    event: Mapping[str, Any] | None = mapping_of(payload.get("event"))
    if event is None or event.get("type") != "content_block_delta":
        return ()

    delta: Mapping[str, Any] | None = mapping_of(event.get("delta"))
    if delta is None:
        return ()

    match delta.get("type"):
        case "text_delta":
            text: str | None = string_of(delta.get("text"))
            return (ClaudeCodeDelta(text=text),) if text else ()

        case "thinking_delta":
            thinking: str | None = string_of(delta.get("thinking"))
            return (ClaudeCodeReasoningDelta(text=thinking),) if thinking else ()

        case _:
            return ()


def _result_events(
    payload: Mapping[str, Any],
    /,
) -> Sequence[ClaudeCodeEvent]:
    return (_result(payload),)


def _result(
    payload: Mapping[str, Any],
    /,
) -> ClaudeCodeResult:
    subtype: str | None = string_of(payload.get("subtype"))
    status: Any = payload.get("api_error_status")
    text: str = string_of(payload.get("result")) or ""
    outcome: ClaudeCodeSuccess | ClaudeCodeFailure
    # Claude Code reports `success` even for a turn which failed with an API error
    if payload.get("is_error") is True or (subtype or "success") != "success":
        # a run which failed before its first turn describes itself only by its errors
        errors: str = "; ".join(
            error for error in sequence_of(payload.get("errors")) if isinstance(error, str)
        )
        outcome = ClaudeCodeFailure(
            reason=text or errors or subtype or "the run failed",
            subtype=subtype,
            api_error_status=status if isinstance(status, int) and status else None,
            terminal_reason=string_of(payload.get("terminal_reason")),
            api_error_type=string_of(payload.get("api_error_type")),
            startup_failure=string_of(payload.get("startup_failure_reason")),
        )

    else:
        structured: Mapping[str, Any] | None = mapping_of(payload.get("structured_output"))
        outcome = ClaudeCodeSuccess(
            text=text,
            structured_output=Missing
            if structured is None
            else cast(Mapping[str, BasicValue], structured),
        )

    duration_api: Any = payload.get("duration_api_ms")
    return ClaudeCodeResult(
        outcome=outcome,
        session_id=string_of(payload.get("session_id")),
        turns=integer_of(payload.get("num_turns")),
        duration_ms=integer_of(payload.get("duration_ms")),
        cost_usd=number_of(payload.get("total_cost_usd")),
        permission_denials=len(sequence_of(payload.get("permission_denials"))),
        usage=_usage(payload.get("modelUsage")),
        stop_reason=string_of(payload.get("stop_reason")),
        duration_api_ms=duration_api if is_integer(duration_api) else None,
    )


def _usage(
    usage: Any,
    /,
) -> Sequence[ClaudeCodeUsage]:
    models: Mapping[str, Any] | None = mapping_of(usage)
    if models is None:
        return ()

    entries: list[ClaudeCodeUsage] = []
    for model, item in models.items():
        values: Mapping[str, Any] | None = mapping_of(item)
        if values is None:
            continue

        entries.append(
            ClaudeCodeUsage(
                model=model,
                input_tokens=integer_of(values.get("inputTokens")),
                output_tokens=integer_of(values.get("outputTokens")),
                cache_read_tokens=integer_of(values.get("cacheReadInputTokens")),
                cache_creation_tokens=integer_of(values.get("cacheCreationInputTokens")),
                cost_usd=number_of(values.get("costUSD")),
            )
        )

    return tuple(entries)


def _load_errors(
    items: Any,
    /,
    *,
    name: str,
) -> Sequence[ClaudeCodeLoadError]:
    errors: list[ClaudeCodeLoadError] = []
    for item in sequence_of(items):
        entry: Mapping[str, Any] | None = mapping_of(item)
        if entry is None:
            continue

        source: str | None = string_of(entry.get(name))
        category: str | None = string_of(entry.get("type"))
        message: str | None = string_of(entry.get("message"))
        if source is not None and category is not None and message is not None:
            errors.append(ClaudeCodeLoadError(name=source, category=category, message=message))

    return tuple(errors)


def _names(
    items: Any,
    /,
) -> Sequence[str]:
    names: list[str] = []
    for item in sequence_of(items):
        entry: Mapping[str, Any] | None = mapping_of(item)
        if entry is not None and (name := string_of(entry.get("name"))) is not None:
            names.append(name)

    return tuple(names)


def _mcp_servers(
    items: Any,
    /,
) -> Sequence[ClaudeCodeMCPServer]:
    servers: list[ClaudeCodeMCPServer] = []
    for item in sequence_of(items):
        entry: Mapping[str, Any] | None = mapping_of(item)
        if entry is None:
            continue

        name: str | None = string_of(entry.get("name"))
        status: str | None = string_of(entry.get("status"))
        # an entry without the name or the status can not be told apart from a failed server
        if name is not None and status is not None:
            servers.append(
                ClaudeCodeMCPServer(
                    name=name,
                    status=_mcp_status(status),
                    source=string_of(entry.get("source")),
                )
            )

    return tuple(servers)


def _mcp_status(
    value: str,
    /,
) -> ClaudeCodeMCPStatus:
    match value:
        case "connected" | "failed" | "needs-auth" | "pending" | "disabled" as status:
            return status

        case _:
            return "unknown"


_PARSERS: Final[Mapping[Any, Callable[[Mapping[str, Any]], Sequence[ClaudeCodeEvent]]]] = {
    "system": _system,
    "rate_limit_event": _rate_limit,
    "assistant": _assistant,
    "user": _tool_results,
    "stream_event": _delta,
    "result": _result_events,
    "keep_alive": _ignored,  # the stream is alive, nothing was reported
}
