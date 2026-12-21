import json
from typing import Any

import pytest

from draive.claude import (
    ClaudeCodeCompacted,
    ClaudeCodeDelta,
    ClaudeCodeFailure,
    ClaudeCodeLoadError,
    ClaudeCodeMCPServer,
    ClaudeCodePermissionDenial,
    ClaudeCodeRateLimit,
    ClaudeCodeReasoning,
    ClaudeCodeReasoningDelta,
    ClaudeCodeRequestFinished,
    ClaudeCodeRequestStarted,
    ClaudeCodeResult,
    ClaudeCodeRetrying,
    ClaudeCodeStarted,
    ClaudeCodeSuccess,
    ClaudeCodeText,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
    ClaudeCodeUsage,
)
from draive.claude.events import parse_events


def _line(payload: Any) -> str:
    return json.dumps(payload)


def test_init_is_parsed_into_started() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s1",
                "model": "claude-sonnet-5-5",
                "claude_code_version": "2.1.329",
                "permissionMode": "dontAsk",
                "apiKeySource": "ANTHROPIC_API_KEY",
                "tools": ["Read", "Grep"],
                "mcp_servers": [
                    {"name": "docs", "status": "connected"},
                    {"name": "broken", "status": "failed", "source": "claudeai"},
                    {"name": "unknown"},  # no status, it is not a server which was connected
                    {"name": "claude.ai Slack", "status": "needs-auth", "source": "claudeai"},
                ],
                "plugins": [{"name": "cc-plugin-privacy", "path": "builtin"}],
            }
        )
    )

    assert event == ClaudeCodeStarted(
        session_id="s1",
        model="claude-sonnet-5-5",
        version="2.1.329",
        permission_mode="dontAsk",
        api_key_source="ANTHROPIC_API_KEY",
        tools=("Read", "Grep"),
        mcp_servers=(
            ClaudeCodeMCPServer(name="docs", status="connected"),
            ClaudeCodeMCPServer(name="broken", status="failed", source="claudeai"),
            ClaudeCodeMCPServer(name="claude.ai Slack", status="needs-auth", source="claudeai"),
        ),
        plugins=("cc-plugin-privacy",),
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "system", "subtype": "status", "status": "requesting", "session_id": "s1"},
        {"type": "system", "subtype": "init"},  # no session
        {"type": "rate_limit_event"},
        {"type": "control_request"},
        {"type": "something_new", "payload": {"deep": [1, 2]}},
        {"type": "system", "subtype": "something_new"},
        {"no": "type"},
    ],
)
def test_other_lines_are_ignored(payload: Any) -> None:
    assert parse_events(_line(payload)) == ()


@pytest.mark.parametrize("line", ["", "not json", "[1, 2]", '"text"', "123", "null", b"\xff\xfe"])
def test_lines_which_are_not_objects_are_ignored(line: Any) -> None:
    assert parse_events(line) == ()


def test_assistant_message_carries_text_and_tool_use_in_order() -> None:
    events = parse_events(
        _line(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "reading"},
                        {"type": "text", "text": "   "},
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a"}},
                        {"type": "tool_use", "id": 5, "name": "Bad"},
                    ]
                },
            }
        )
    )

    assert events == (
        ClaudeCodeReasoning(text="hmm"),
        ClaudeCodeText(text="reading"),
        ClaudeCodeText(text="   "),  # its deltas were streamed, the agent has to match them
        ClaudeCodeToolUse(identifier="t1", tool="Read", arguments={"path": "a"}),
    )


def test_subagent_messages_keep_their_parent() -> None:
    events = parse_events(
        _line(
            {
                "type": "assistant",
                "parent_tool_use_id": "agent-1",
                "message": {"content": [{"type": "text", "text": "sub"}]},
            }
        )
    )

    assert events == (ClaudeCodeText(text="sub", parent="agent-1"),)


def test_synthetic_error_messages_are_not_text() -> None:
    assert (
        parse_events(
            _line(
                {
                    "type": "assistant",
                    "error": "authentication_failed",
                    "message": {"content": [{"type": "text", "text": "Invalid API key"}]},
                }
            )
        )
        == ()
    )


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("plain", "plain"),
        ([{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}], "a\nb"),
        (None, ""),
    ],
)
def test_tool_results_flatten_their_content(content: Any, expected: str) -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": content,
                            "is_error": True,
                        },
                        {"type": "text", "text": "ignored"},
                    ]
                },
            }
        )
    )

    assert event == ClaudeCodeToolResult(identifier="t1", content=expected, failed=True)


def test_text_deltas_of_the_main_agent_are_previews() -> None:
    delta = {
        "type": "stream_event",
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hel"}},
    }

    assert parse_events(_line(delta)) == (ClaudeCodeDelta(text="hel"),)
    assert parse_events(_line({**delta, "parent_tool_use_id": "agent-1"})) == ()
    assert (
        parse_events(
            _line(
                {
                    "type": "stream_event",
                    "event": {
                        "type": "content_block_delta",
                        "delta": {"type": "input_json_delta", "partial_json": "{"},
                    },
                }
            )
        )
        == ()
    )
    assert parse_events(_line({"type": "stream_event", "event": {"type": "message_start"}})) == ()


_MESSAGE_START: dict[str, Any] = {
    "type": "stream_event",
    "parent_tool_use_id": None,
    "ttft_ms": 3,
    "api_message_id": "msg_1",
    "event": {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "model": "claude-sonnet-5-5",
            "usage": {
                "input_tokens": 1000,
                "cache_creation_input_tokens": 300,
                "cache_read_input_tokens": 2000,
                "cache_creation": {"ephemeral_5m_input_tokens": 300},
                "output_tokens": 1,
                "service_tier": "standard",
            },
        },
    },
}

_MESSAGE_DELTA: dict[str, Any] = {
    "type": "stream_event",
    "parent_tool_use_id": None,
    "api_message_id": "msg_1",
    "event": {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 100, "input_tokens": 1000, "server_tool_use": {}},
    },
}


def test_requests_of_the_main_agent_report_their_usage() -> None:
    assert parse_events(_line(_MESSAGE_START)) == (
        ClaudeCodeRequestStarted(
            message_id="msg_1",
            model="claude-sonnet-5-5",
            input_tokens=1000,
            cache_read_tokens=2000,
            cache_creation_tokens=300,
            ttft_ms=3,
        ),
    )
    assert parse_events(_line(_MESSAGE_DELTA)) == (
        ClaudeCodeRequestFinished(message_id="msg_1", output_tokens=100),
    )
    # the API reports no cache counts as null, the stream does not always report the time
    without = {key: value for key, value in _MESSAGE_START.items() if key != "ttft_ms"}
    without["event"] = {
        "type": "message_start",
        "message": {
            "id": "msg_2",
            "model": "m",
            "usage": {"input_tokens": 5, "cache_read_input_tokens": None},
        },
    }
    assert parse_events(_line(without)) == (
        ClaudeCodeRequestStarted(message_id="msg_2", model="m", input_tokens=5),
    )


@pytest.mark.parametrize(
    "payload",
    [
        {**_MESSAGE_START, "parent_tool_use_id": "toolu_1"},  # a subagent
        {**_MESSAGE_DELTA, "parent_tool_use_id": "toolu_1"},
        {**_MESSAGE_START, "event": {"type": "message_start", "message": {"id": "msg_1"}}},
        {
            **_MESSAGE_START,
            "event": {
                "type": "message_start",
                "message": {"id": 1, "model": "m", "usage": {"input_tokens": 1}},
            },
        },
        {
            **_MESSAGE_START,
            "event": {
                "type": "message_start",
                "message": {"id": "m", "model": "m", "usage": {"input_tokens": "x"}},
            },
        },
        {
            **_MESSAGE_START,
            "event": {"type": "message_start", "message": {"id": "m", "model": "m", "usage": {}}},
        },
        {**_MESSAGE_DELTA, "event": {"type": "message_delta", "usage": {}}},
        {**_MESSAGE_DELTA, "event": {"type": "message_delta", "usage": {"output_tokens": "x"}}},
        {key: value for key, value in _MESSAGE_DELTA.items() if key != "api_message_id"},
        {**_MESSAGE_START, "ttft_ms": "fast"},
        {**_MESSAGE_DELTA, "api_message_id": 5},
    ],
)
def test_malformed_or_subagent_request_usage_is_ignored(payload: dict[str, Any]) -> None:
    assert parse_events(_line(payload)) == ()


def test_result_carries_cost_and_usage() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "session_id": "s1",
                "result": "done",
                "num_turns": 3,
                "duration_ms": 1200,
                "ttft_ms": 80,
                "terminal_reason": "completed",
                # of the whole session, the earlier processes of a resumed one included
                "total_cost_usd": 0.75,
                "duration_api_ms": 3000,
                "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 30, "costUSD": 0.75}},
                "model_usage_since_last_result": {
                    "claude-sonnet-5-5": {
                        "inputTokens": 10,
                        "outputTokens": 5,
                        "cacheReadInputTokens": 2,
                        "cacheCreationInputTokens": 1,
                        "thinkingTokens": 3,
                        "webSearchRequests": 1,
                        "costUSD": 0.25,
                        "contextWindow": 200000,
                        "maxOutputTokens": 32000,
                    },
                    "claude-haiku-5-5": {"inputTokens": 4, "outputTokens": 1},
                },
            }
        )
    )

    assert isinstance(event, ClaudeCodeResult)
    assert event.outcome == ClaudeCodeSuccess(text="done", terminal_reason="completed")
    assert not event.failed
    assert (event.turns, event.duration_ms, event.ttft_ms) == (3, 1200, 80)
    assert event.terminal_reason == "completed"
    assert event.usage == (
        ClaudeCodeUsage(
            model="claude-sonnet-5-5",
            input_tokens=10,
            output_tokens=5,
            cache_read_tokens=2,
            cache_creation_tokens=1,
            thinking_tokens=3,
            web_search_requests=1,
            cost_usd=0.25,
            context_window=200000,
            max_output_tokens=32000,
        ),
        ClaudeCodeUsage(model="claude-haiku-5-5", input_tokens=4, output_tokens=1),
    )
    assert event.cost_usd == 0.25  # of the run, of the models which reported one
    assert (event.session_cost_usd, event.session_duration_api_ms) == (0.75, 3000)
    assert (event.input_tokens, event.thinking_tokens, event.web_search_requests) == (14, 3, 1)


def test_a_result_without_costs_has_no_cost() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "result",
                "subtype": "success",
                "total_cost_usd": 0.75,  # of the session, not of the run
                "model_usage_since_last_result": {"m": {"inputTokens": 1}},
            }
        )
    )

    assert isinstance(event, ClaudeCodeResult)
    assert event.cost_usd is None
    assert event.session_cost_usd == 0.75


def test_permission_denials_keep_the_tool_and_never_its_input() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "result",
                "subtype": "error_max_turns",
                "permission_denials": [
                    {
                        "tool_name": "Write",
                        "tool_use_id": "toolu_1",
                        "tool_input": {"content": "secret"},
                    },
                    {"tool": "Bash"},  # not a denial this version knows, the others stay
                    "Read",
                    {"tool_name": "Edit", "tool_use_id": 5},
                ],
            }
        )
    )

    assert isinstance(event, ClaudeCodeResult)
    assert event.permission_denials == (
        ClaudeCodePermissionDenial(tool="Write", identifier="toolu_1"),
    )
    assert "secret" not in repr(event)


@pytest.mark.parametrize(
    ("fields", "failed", "status"),
    [
        ({"subtype": "success", "is_error": True, "api_error_status": 401}, True, 401),
        ({"subtype": "error_max_turns", "is_error": False}, True, None),
        ({"subtype": "error_during_execution"}, True, None),
        ({"subtype": "success", "is_error": False, "api_error_status": 0}, False, None),
        ({"is_error": False}, False, None),
    ],
)
def test_result_failure_is_not_only_its_subtype(
    fields: dict[str, Any], failed: bool, status: int | None
) -> None:
    (event,) = parse_events(_line({"type": "result", "session_id": "s", **fields}))

    assert isinstance(event, ClaudeCodeResult)
    assert event.failed is failed
    match event.outcome:
        case ClaudeCodeFailure(api_error_status=api_error_status):
            assert api_error_status == status

        case ClaudeCodeSuccess():
            assert status is None


def test_failed_result_describes_itself_by_its_text_or_subtype() -> None:
    (with_text,) = parse_events(
        _line(
            {
                "type": "result",
                "is_error": True,
                "result": "Invalid API key",
                "api_error_status": 401,
                "terminal_reason": "api_error",
            }
        )
    )
    (with_subtype,) = parse_events(_line({"type": "result", "subtype": "error_max_turns"}))
    (with_nothing,) = parse_events(_line({"type": "result", "is_error": True}))

    assert isinstance(with_text, ClaudeCodeResult)
    assert with_text.outcome == ClaudeCodeFailure(
        reason="Invalid API key",
        api_error_status=401,
        terminal_reason="api_error",
    )
    assert isinstance(with_subtype, ClaudeCodeResult)
    assert with_subtype.outcome == ClaudeCodeFailure(
        reason="error_max_turns", subtype="error_max_turns"
    )
    assert isinstance(with_nothing, ClaudeCodeResult)
    assert with_nothing.outcome == ClaudeCodeFailure(reason="the run failed")


def test_started_derives_its_failed_servers_from_their_status() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s",
                "mcp_servers": [
                    {"name": "a", "status": "connected"},
                    {"name": "b", "status": "needs-auth"},
                    {"name": "c"},
                    # an account connector never authenticated is the choice of the account
                    {"name": "claude.ai Slack", "status": "needs-auth", "source": "claudeai"},
                    {"name": "claude.ai Drive", "status": "failed", "source": "claudeai"},
                    {"name": "claude.ai Docs", "status": "connected", "source": "claudeai"},
                ],
            }
        )
    )

    assert isinstance(event, ClaudeCodeStarted)
    assert event.failed_mcp_servers == ("b",)  # connectors are reported apart
    assert event.unavailable_connectors == ("claude.ai Slack", "claude.ai Drive")
    assert event.failed_connectors == ("claude.ai Drive",)


@pytest.mark.parametrize(
    "fields",
    [
        {"num_turns": "3"},
        {"duration_ms": True},
        {"total_cost_usd": "free"},
        {"duration_api_ms": "slow"},
        {"ttft_ms": "fast"},
        {"terminal_reason": 3},
        {"model_usage_since_last_result": {"m": "oops"}},
        {"model_usage_since_last_result": {"n": {"inputTokens": "x"}}},
        {"model_usage_since_last_result": {"n": {"thinkingTokens": "x"}}},
        {"model_usage_since_last_result": {"n": {"webSearchRequests": None}}},
        {"model_usage_since_last_result": {"n": {"contextWindow": "big"}}},
        {"model_usage_since_last_result": {"n": {"maxOutputTokens": 1.5}}},
        {"permission_denials": "none"},
        {"structured_output": 1},
        {"subtype": "success", "structured_output": 1},
    ],
)
def test_result_with_a_malformed_field_is_a_failure(fields: dict[str, Any]) -> None:
    # a skipped result would leave the run waiting for it
    (event,) = parse_events(_line({"type": "result", **fields}))

    assert isinstance(event, ClaudeCodeResult)
    assert event.outcome == ClaudeCodeFailure(reason="the result of the run is malformed")


def test_started_separates_unavailable_connectors_from_failed_servers() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s",
                "mcp_servers": [
                    {"name": "claude.ai A", "status": "connected", "source": "claudeai"},
                    {"name": "claude.ai B", "status": "failed", "source": "claudeai"},
                    {"name": "claude.ai C", "status": "needs-auth", "source": "claudeai"},
                    {"name": "claude.ai D", "status": "pending", "source": "claudeai"},
                    {"name": "local", "status": "failed", "source": "project"},
                ],
            }
        )
    )

    assert isinstance(event, ClaudeCodeStarted)
    assert event.unavailable_connectors == ("claude.ai B", "claude.ai C")
    assert event.failed_mcp_servers == ("local",)


@pytest.mark.parametrize(
    ("fields", "authentication"),
    [
        ({"api_error_status": 401}, True),
        ({"api_error_type": "authentication_error"}, True),
        ({"api_error_status": 401, "api_error_type": "authentication_error"}, True),
        ({"api_error_status": 429, "api_error_type": "rate_limit_error"}, False),
        ({"api_error_status": 500}, False),
        ({}, False),
    ],
)
def test_failure_knows_whether_the_credential_was_rejected(
    fields: dict[str, Any],
    authentication: bool,
) -> None:
    (event,) = parse_events(
        _line({"type": "result", "subtype": "success", "is_error": True, **fields})
    )

    assert isinstance(event, ClaudeCodeResult)
    assert isinstance(event.outcome, ClaudeCodeFailure)
    assert event.outcome.authentication_failed is authentication
    assert event.outcome.api_error_type == fields.get("api_error_type")


@pytest.mark.parametrize(
    ("status", "expected", "connected"),
    [
        ("connected", "connected", True),
        ("failed", "failed", False),
        ("needs-auth", "needs-auth", False),
        ("pending", "pending", False),
        ("disabled", "disabled", False),
        ("something-new", "unknown", False),
    ],
)
def test_the_status_of_a_server_is_closed_and_decides_whether_it_is_connected(
    status: Any,
    expected: str | None,
    connected: bool,
) -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s",
                "mcp_servers": [{"name": "a", "status": status}],
            }
        )
    )

    assert isinstance(event, ClaudeCodeStarted)
    (server,) = event.mcp_servers
    assert server.status == expected
    assert server.connected is connected


def test_a_run_which_did_not_start_reports_its_errors() -> None:
    events = parse_events(
        _line(
            {
                "type": "result",
                "subtype": "error_during_execution",
                "is_error": True,
                "num_turns": 0,
                "errors": ["Sandbox required but unavailable: bubblewrap (bwrap) not installed"],
                "startup_failure_reason": "sandbox_required_unavailable",
            }
        )
    )

    assert len(events) == 1
    result = events[0]
    assert isinstance(result, ClaudeCodeResult)
    assert isinstance(result.outcome, ClaudeCodeFailure)
    assert result.outcome.reason == (
        "Sandbox required but unavailable: bubblewrap (bwrap) not installed"
    )
    assert result.outcome.startup_failure == "sandbox_required_unavailable"


def test_keep_alive_lines_report_nothing() -> None:
    assert parse_events(_line({"type": "keep_alive"})) == ()


def test_forwarded_subagent_messages_are_reported_with_their_parent() -> None:
    events = parse_events(
        _line(
            {
                "type": "assistant",
                "parent_tool_use_id": "agent-1",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "sub"},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
            }
        )
    )
    results = parse_events(
        _line(
            {
                "type": "user",
                "parent_tool_use_id": "agent-1",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "the prompt of the subagent"},
                        {"type": "tool_result", "tool_use_id": "t2", "content": "body"},
                    ],
                },
            }
        )
    )

    assert events == (
        ClaudeCodeReasoning(text="hmm", parent="agent-1"),
        ClaudeCodeText(text="sub", parent="agent-1"),
        ClaudeCodeToolUse(identifier="t2", tool="Read", parent="agent-1"),
    )
    assert results == (ClaudeCodeToolResult(identifier="t2", content="body", parent="agent-1"),)


def test_synthetic_user_messages_are_not_the_input_of_the_caller() -> None:
    assert (
        parse_events(
            _line(
                {
                    "type": "user",
                    "isSynthetic": True,
                    "message": {"role": "user", "content": "Continue from where you left off."},
                }
            )
        )
        == ()
    )
    assert (
        parse_events(
            _line(
                {
                    "type": "user",
                    "isSynthetic": True,
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": "[Request interrupted by user]"}],
                    },
                }
            )
        )
        == ()
    )


@pytest.mark.parametrize(
    "server", [{"name": "a"}, {"name": "a", "status": 5}, {"status": "failed"}]
)
def test_a_server_without_a_name_or_a_status_is_not_reported(server: Any) -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s",
                "mcp_servers": [server],
            }
        )
    )

    assert isinstance(event, ClaudeCodeStarted)
    assert event.mcp_servers == ()


@pytest.mark.parametrize(
    ("fields", "kind"),
    [
        ({"subtype": "error_max_turns"}, "max_turns"),
        ({"subtype": "error_max_budget_usd"}, "max_budget"),
        ({"subtype": "error_max_structured_output_retries"}, "structured_output"),
        ({"api_error_status": 401}, "authentication"),
        ({"api_error_type": "authentication_error"}, "authentication"),
        ({"api_error_status": 429}, "rate_limit"),
        ({"api_error_type": "rate_limit_error"}, "rate_limit"),
        ({"api_error_status": 529}, "overloaded"),
        ({"api_error_type": "overloaded_error"}, "overloaded"),
        ({"terminal_reason": "prompt_too_long"}, "context_overflow"),
        ({"terminal_reason": "api_error", "api_error_status": 500}, "other"),
        ({"subtype": "error_during_execution"}, "other"),
        ({}, "other"),
        # the subtype is the more specific answer
        ({"subtype": "error_max_turns", "api_error_status": 529}, "max_turns"),
        # authentication first, then the structured output, then the rest in order
        ({"subtype": "error_max_turns", "api_error_status": 401}, "authentication"),
        (
            {"subtype": "error_max_structured_output_retries", "api_error_status": 401},
            "authentication",
        ),
        (
            {"subtype": "error_max_structured_output_retries", "api_error_status": 529},
            "structured_output",
        ),
        ({"subtype": "error_max_budget_usd", "terminal_reason": "prompt_too_long"}, "max_budget"),
        ({"terminal_reason": "prompt_too_long", "api_error_status": 429}, "context_overflow"),
        ({"api_error_status": 529, "api_error_type": "rate_limit_error"}, "rate_limit"),
    ],
)
def test_failure_kind_is_derived_while_parsing(
    fields: dict[str, Any],
    kind: str,
) -> None:
    (event,) = parse_events(_line({"type": "result", "is_error": True, **fields}))

    assert isinstance(event, ClaudeCodeResult)
    assert isinstance(event.outcome, ClaudeCodeFailure)
    assert event.outcome.kind == kind
    assert event.outcome.subtype == fields.get("subtype")
    assert event.outcome.authentication_failed is (kind == "authentication")


def test_failure_kind_follows_the_fields_it_is_derived_from() -> None:
    failure = ClaudeCodeFailure(reason="busy", api_error_status=529)

    assert failure.kind == "overloaded"
    assert failure.updating(api_error_status=401).kind == "authentication"
    assert (
        ClaudeCodeFailure(reason="?", subtype="error_max_structured_output_retries").kind
        == "structured_output"
    )
    assert ClaudeCodeFailure(reason="?").kind == "other"


def test_thinking_blocks_are_reasoning_and_redacted_ones_are_skipped() -> None:
    events = parse_events(
        _line(
            {
                "type": "assistant",
                "parent_tool_use_id": "toolu_1",
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": "hmm", "signature": "x"},
                        {"type": "thinking", "thinking": ""},
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "text", "text": "answer"},
                    ]
                },
            }
        )
    )

    assert events == (
        ClaudeCodeReasoning(text="hmm", parent="toolu_1"),
        ClaudeCodeText(text="answer", parent="toolu_1"),
    )


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        ({"type": "thinking_delta", "thinking": "hm"}, (ClaudeCodeReasoningDelta(text="hm"),)),
        ({"type": "thinking_delta", "thinking": ""}, ()),
        ({"type": "signature_delta", "signature": "x"}, ()),
        ({"type": "text_delta", "text": "t"}, (ClaudeCodeDelta(text="t"),)),
    ],
)
def test_thinking_deltas_are_previews_of_reasoning(
    delta: dict[str, Any],
    expected: tuple[Any, ...],
) -> None:
    events = parse_events(
        _line(
            {
                "type": "stream_event",
                "parent_tool_use_id": None,
                "event": {"type": "content_block_delta", "delta": delta},
            }
        )
    )

    assert events == expected


def test_result_reports_what_it_consumed() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "result",
                "subtype": "success",
                "result": "ok",
                "stop_reason": "end_turn",
                "duration_api_ms": 120,
                "model_usage_since_last_result": {
                    "a": {
                        "inputTokens": 1,
                        "outputTokens": 2,
                        "cacheReadInputTokens": 3,
                        "cacheCreationInputTokens": 4,
                    },
                    "b": {
                        "inputTokens": 10,
                        "outputTokens": 20,
                        "cacheReadInputTokens": 30,
                        "cacheCreationInputTokens": 40,
                    },
                },
            }
        )
    )

    assert isinstance(event, ClaudeCodeResult)
    assert event.stop_reason == "end_turn"
    assert event.session_duration_api_ms == 120
    assert (
        event.input_tokens,
        event.output_tokens,
        event.cache_read_tokens,
        event.cache_write_tokens,
    ) == (11, 22, 33, 44)


def test_result_carries_the_structured_output() -> None:
    (with_object,) = parse_events(
        _line({"type": "result", "subtype": "success", "structured_output": {"a": 1}})
    )
    (without,) = parse_events(_line({"type": "result", "subtype": "success"}))

    assert isinstance(with_object, ClaudeCodeResult)
    assert with_object.outcome == ClaudeCodeSuccess(structured_output={"a": 1})
    assert isinstance(without, ClaudeCodeResult)
    assert without.outcome == ClaudeCodeSuccess()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {
                "type": "system",
                "subtype": "compact_boundary",
                "compact_metadata": {"trigger": "auto", "pre_tokens": 900, "post_tokens": 100},
            },
            (ClaudeCodeCompacted(trigger="auto", pre_tokens=900, post_tokens=100),),
        ),
        (
            {
                "type": "system",
                "subtype": "compact_boundary",
                "compact_metadata": {"trigger": "manual", "pre_tokens": 5},
            },
            (ClaudeCodeCompacted(trigger="manual", pre_tokens=5),),
        ),
        ({"type": "system", "subtype": "compact_boundary", "compact_metadata": {}}, ()),
        (
            {
                "type": "system",
                "subtype": "api_retry",
                "attempt": 2,
                "max_retries": 5,
                "retry_delay_ms": 1500,
                "error_status": 529,
                "error": "overloaded",
            },
            (
                ClaudeCodeRetrying(
                    attempt=2,
                    max_retries=5,
                    delay_ms=1500,
                    error_status=529,
                    error="overloaded",
                ),
            ),
        ),
        (
            {"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": None},
            (ClaudeCodeRetrying(attempt=1),),
        ),
        ({"type": "system", "subtype": "api_retry"}, ()),
        (
            {
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "status": "allowed_warning",
                    "rateLimitType": "five_hour",
                    "resetsAt": 1760000000,
                    "utilization": 0.9,
                    "overageStatus": "rejected",
                },
            },
            (
                ClaudeCodeRateLimit(
                    status="allowed_warning",
                    rate_limit_type="five_hour",
                    resets_at=1760000000,
                    utilization=0.9,
                    overage_status="rejected",
                ),
            ),
        ),
        (
            {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}},
            (ClaudeCodeRateLimit(status="rejected"),),
        ),
        ({"type": "rate_limit_event", "rate_limit_info": {}}, ()),
        ({"type": "system", "subtype": "status", "status": "compacting"}, ()),
    ],
)
def test_system_notices_are_parsed_and_unknown_ones_dropped(
    payload: dict[str, Any],
    expected: tuple[Any, ...],
) -> None:
    assert parse_events(_line(payload)) == expected


def test_init_reports_what_it_did_not_load() -> None:
    (event,) = parse_events(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s1",
                "mcp_server_errors": [
                    {"name": "docs", "type": "invalid_config", "message": "no command"},
                    {"name": "incomplete"},
                ],
                "plugin_errors": [
                    {"plugin": "p@m", "type": "path-not-found", "message": "missing"},
                ],
            }
        )
    )

    assert isinstance(event, ClaudeCodeStarted)
    assert event.mcp_server_errors == (
        ClaudeCodeLoadError(name="docs", category="invalid_config", message="no command"),
    )
    assert event.plugin_errors == (
        ClaudeCodeLoadError(name="p@m", category="path-not-found", message="missing"),
    )


def test_unknown_blocks_do_not_drop_the_known_ones() -> None:
    events = parse_events(
        _line(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "server_tool_use", "id": "x", "name": "search"},
                        {"type": "tool_use", "id": 5, "name": "Bad"},
                        {"no": "type"},
                        {"type": "text", "text": "b"},
                    ]
                },
            }
        )
    )

    assert events == (ClaudeCodeText(text="a"), ClaudeCodeText(text="b"))


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "assistant", "message": "not an object"},
        {"type": "assistant", "message": {"content": "not a list"}},
        {"type": "assistant", "parent_tool_use_id": 5, "message": {"content": []}},
        {"type": "user", "message": None},
        {"type": "stream_event", "event": "not an object"},
        {"type": "system", "subtype": "compact_boundary", "compact_metadata": "x"},
        {"type": "system", "subtype": "api_retry", "attempt": "1"},
        {"type": "rate_limit_event", "rate_limit_info": {"status": 5}},
        {"type": 5},
    ],
)
def test_malformed_messages_are_skipped(payload: Any) -> None:
    assert parse_events(_line(payload)) == ()


@pytest.mark.parametrize("entry", [None, "not an object", 5, True, [1]])
def test_an_entry_which_is_not_an_object_does_not_drop_its_neighbors(entry: Any) -> None:
    assert parse_events(
        _line(
            {
                "type": "assistant",
                "message": {"content": [entry, {"type": "text", "text": "a"}, entry]},
            }
        )
    ) == (ClaudeCodeText(text="a"),)


def test_a_message_nested_deeper_than_the_parser_follows_is_skipped() -> None:
    nested: bytes = b"[" * 2_000_000 + b"]" * 2_000_000
    assert parse_events(b'{"type": "assistant", "message": ' + nested + b"}") == ()
    assert parse_events(nested) == ()


def test_a_malformed_message_does_not_affect_the_next_one() -> None:
    assert parse_events(_line({"type": "assistant", "message": 5})) == ()
    assert parse_events(
        _line({"type": "assistant", "message": {"content": [{"type": "text", "text": "a"}]}})
    ) == (ClaudeCodeText(text="a"),)
