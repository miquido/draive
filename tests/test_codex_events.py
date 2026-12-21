import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from haiway import ctx

from draive.codex._native import error_kind
from draive.codex.agent import codex_agent
from draive.codex.client import Codex
from draive.codex.config import CodexConfig
from draive.codex.credentials import CodexApiKey
from draive.codex.types import (
    CodexAuthenticationFailed,
    CodexErrored,
    CodexErrorKind,
    CodexFailed,
    CodexProtocolError,
)
from draive.multimodal import ArtifactContent, TextContent
from draive.tools import tool
from draive.utils import ProcessingEvent
from tests._codex_agent_cli import write_fake_agent_codex


def _config(path: Path, scenario: str = "text", **environment: str) -> CodexConfig:
    return CodexConfig(
        environment={"SCENARIO": scenario, "EVENT_LOG": str(path / "events"), **environment}
    )


def _logged(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (path / "events").read_text().splitlines()]


def _turn_start(path: Path) -> dict[str, Any]:
    return next(
        cast(dict[str, Any], entry["params"])
        for entry in _logged(path)
        if entry.get("method") == "turn/start"
    )


async def _run(path: Path, config: CodexConfig, **kwargs: Any) -> list[Any]:
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(path), credential=CodexApiKey(value="key")),
        ),
    ):
        return [
            chunk async for chunk in codex_agent("events", config=config, **kwargs).call(input="hi")
        ]


def _events(chunks: Sequence[Any], prefix: str = "codex.") -> list[ProcessingEvent]:
    return [
        chunk
        for chunk in chunks
        if isinstance(chunk, ProcessingEvent) and chunk.event.startswith(prefix)
    ]


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        ("unauthorized", ("unauthorized", "authentication")),
        ("rateLimitExceeded", ("rateLimitExceeded", "rate_limit")),
        ("usageLimitExceeded", ("usageLimitExceeded", "usage_limit")),
        ("sessionBudgetExceeded", ("sessionBudgetExceeded", "usage_limit")),
        ("apiKeySpendLimitExceeded", ("apiKeySpendLimitExceeded", "usage_limit")),
        ("projectSpendLimitExceeded", ("projectSpendLimitExceeded", "usage_limit")),
        ("organizationSpendLimitExceeded", ("organizationSpendLimitExceeded", "usage_limit")),
        ("contextWindowExceeded", ("contextWindowExceeded", "context_overflow")),
        ("modelNotFound", ("modelNotFound", "model_unavailable")),
        ("serverOverloaded", ("serverOverloaded", "overloaded")),
        ("internalServerError", ("internalServerError", "overloaded")),
        ("flexUnavailable", ("flexUnavailable", "overloaded")),
        ("policyCapacityUnavailable", ("policyCapacityUnavailable", "overloaded")),
        ("sandboxError", ("sandboxError", "sandbox")),
        ("cyberPolicy", ("cyberPolicy", "other")),
        ("bioPolicy", ("bioPolicy", "other")),
        ("misalignmentPolicyViolation", ("misalignmentPolicyViolation", "other")),
        ("inferenceHookDenied", ("inferenceHookDenied", "other")),
        ("tooManyDenials", ("tooManyDenials", "other")),
        ("badRequest", ("badRequest", "other")),
        ("threadRollbackFailed", ("threadRollbackFailed", "other")),
        ("other", ("other", "other")),
        ("somethingNew", ("somethingNew", "other")),
        ({"activeTurnNotSteerable": {"turnKind": "review"}}, ("activeTurnNotSteerable", "other")),
        (
            {"httpConnectionFailed": {"httpStatusCode": 401}},
            ("httpConnectionFailed", "authentication"),
        ),
        ({"httpConnectionFailed": {"httpStatusCode": 503}}, ("httpConnectionFailed", "overloaded")),
        ({"httpConnectionFailed": {"httpStatusCode": 404}}, ("httpConnectionFailed", "other")),
        ({"httpConnectionFailed": {"httpStatusCode": None}}, ("httpConnectionFailed", "other")),
        ({"httpConnectionFailed": {}}, ("httpConnectionFailed", "other")),
        (
            {"responseStreamConnectionFailed": {"httpStatusCode": 429}},
            ("responseStreamConnectionFailed", "rate_limit"),
        ),
        (
            {"responseStreamDisconnected": {"httpStatusCode": 502}},
            ("responseStreamDisconnected", "overloaded"),
        ),
        (
            {"responseTooManyFailedAttempts": {"httpStatusCode": 429}},
            ("responseTooManyFailedAttempts", "rate_limit"),
        ),
        ({"first": {}, "second": {}}, (None, "other")),
        (None, (None, "other")),
        (7, (None, "other")),
    ],
)
def test_error_kind_mapping(info: Any, expected: tuple[str | None, CodexErrorKind]) -> None:
    assert error_kind(info) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["terminal_error", "failed"])
@pytest.mark.parametrize(
    ("info", "kind", "native"),
    [
        ('"rateLimitExceeded"', "rate_limit", "rateLimitExceeded"),
        ('{"httpConnectionFailed": {"httpStatusCode": 503}}', "overloaded", "httpConnectionFailed"),
        ("null", "other", None),
    ],
)
async def test_turn_errors_are_typed(
    tmp_path: Path, scenario: str, info: str, kind: str, native: str | None
) -> None:
    with pytest.raises(CodexErrored) as raised:
        await _run(tmp_path, _config(tmp_path, scenario, ERROR_INFO=info))
    assert not isinstance(raised.value, CodexAuthenticationFailed)
    assert (raised.value.kind, raised.value.native) == (kind, native)
    assert raised.value.thread_id is not None
    assert "secret failure" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["terminal_error", "failed"])
@pytest.mark.parametrize(
    "info", ['"unauthorized"', '{"httpConnectionFailed": {"httpStatusCode": 401}}']
)
async def test_authentication_errors_have_their_own_type(
    tmp_path: Path, scenario: str, info: str
) -> None:
    with pytest.raises(CodexAuthenticationFailed) as raised:
        await _run(tmp_path, _config(tmp_path, scenario, ERROR_INFO=info))
    assert raised.value.kind == "authentication"
    assert "secret failure" not in str(raised.value)


@pytest.mark.asyncio
async def test_failure_event_carries_the_kind(tmp_path: Path) -> None:
    chunks: list[Any] = []
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="key")),
        ),
    ):
        with pytest.raises(CodexErrored):
            async for chunk in codex_agent(
                "events", config=_config(tmp_path, "terminal_error", ERROR_INFO='"modelNotFound"')
            ).call(input="hi"):
                chunks.append(chunk)
    (failed,) = _events(chunks, "codex.failed")
    assert failed.meta.get("kind") == "model_unavailable"


@pytest.mark.asyncio
async def test_interrupted_turn_has_its_own_kind(tmp_path: Path) -> None:
    with pytest.raises(CodexErrored) as raised:
        await _run(tmp_path, _config(tmp_path, "interrupted"))
    assert (raised.value.kind, raised.value.native) == ("interrupted", None)


@pytest.mark.asyncio
async def test_rpc_rejection_carries_the_code(tmp_path: Path) -> None:
    with pytest.raises(CodexFailed, match=r"rejected turn/start \(code -32603\)"):
        await _run(tmp_path, _config(tmp_path, "before_turn"))


@pytest.mark.asyncio
async def test_native_tool_events(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "native"))
    tools = _events(chunks, "codex.tool_")
    uses = {e.meta["identifier"]: e.meta for e in tools if e.event == "codex.tool_use"}
    results = {e.meta["identifier"]: e for e in tools if e.event == "codex.tool_result"}
    assert uses["cmd"]["tool"] == "commandExecution"
    assert json.loads(cast(str, uses["cmd"]["arguments"])) == {"command": "ls -la", "cwd": "/work"}
    assert json.loads(cast(str, uses["patch"]["arguments"])) == {
        "changes": [
            {"path": "/work/a.py", "kind": "add"},
            {"path": "/work/b.py", "kind": "update"},
        ]
    }
    assert (uses["mcp"]["tool"], uses["mcp"]["server"]) == ("read", "files")
    assert json.loads(cast(str, uses["mcp"]["arguments"])) == {"path": "x"}
    assert json.loads(cast(str, uses["web"]["arguments"])) == {"query": "draive"}
    assert results["cmd"].content.to_str() == "total 0\n"
    assert dict(results["cmd"].meta) == {
        "tool": "commandExecution",
        "identifier": "cmd",
        "failed": False,
        "exit_code": 0,
        "duration_ms": 12,
    }
    assert results["patch"].meta["failed"] is True  # declined
    assert results["mcp"].content.to_str() == "file body"
    assert results["mcp"].meta["duration_ms"] == 5
    assert results["mcp-bad"].content.to_str() == "denied"
    assert results["mcp-bad"].meta["failed"] is True
    assert results["web"].meta["failed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", [None, "detailed"])
async def test_reasoning_summaries(tmp_path: Path, summary: Any) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "native").updating(reasoning_summary=summary))
    (reasoning,) = _events(chunks, "codex.reasoning")
    assert reasoning.content.to_str() == "First\n\nSecond"
    assert dict(reasoning.meta) == {"identifier": "think"}
    assert _turn_start(tmp_path).get("summary") == summary


@pytest.mark.asyncio
async def test_draive_tool_event_precedes_its_execution(tmp_path: Path) -> None:
    executed: list[str] = []

    @tool(name="ok_tool")
    async def succeeding() -> str:
        executed.append("ok_tool")
        return "ok"

    seen: list[tuple[str, list[str]]] = []
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="key")),
        ),
    ):
        async for chunk in codex_agent(
            "ordering",
            tools=(succeeding,),
            config=_config(tmp_path, "call", CALLS=json.dumps([["ok_tool", {}]])),
        ).call(input="hi"):
            if isinstance(chunk, ProcessingEvent) and chunk.event.startswith("codex.tool_"):
                seen.append((chunk.event, list(executed)))
    assert seen == [("codex.tool_use", []), ("codex.tool_result", ["ok_tool"])]


@pytest.mark.asyncio
async def test_result_event_reports_duration_and_usage(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "usage"))
    (result,) = _events(chunks, "codex.result")
    assert dict(result.meta) == {
        "thread": result.meta["thread"],
        "turn": "turn-1",
        "status": "completed",
        "duration_ms": 7,
        "thread_input_tokens": 30,
        "thread_cached_input_tokens": 8,
        "thread_cache_write_input_tokens": 6,
        "thread_output_tokens": 15,
        "thread_reasoning_output_tokens": 4,
        "thread_total_tokens": 45,
        "model_context_window": 1000,
    }


@pytest.mark.asyncio
async def test_notices_and_model_rerouting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    recorded: list[dict[str, Any]] = []

    def log_warning(message: str, *args: Any, **kwargs: Any) -> None:
        warnings.append(message)

    def record_usage(**kwargs: Any) -> None:
        recorded.append(kwargs)

    debugged: list[str] = []

    def log_debug(message: str, *args: Any, **kwargs: Any) -> None:
        debugged.append(message)

    monkeypatch.setattr(ctx, "log_warning", log_warning)
    monkeypatch.setattr(ctx, "log_debug", log_debug)
    monkeypatch.setattr("draive.codex.runtime.record_usage_metrics", record_usage)
    chunks = await _run(tmp_path, _config(tmp_path, "notices"))
    notices = [(e.event, dict(e.meta)) for e in _events(chunks) if e.event != "codex.started"]
    assert notices[:5] == [
        ("codex.warning", {"source": "warning", "message": "Be careful"}),
        (
            "codex.warning",
            {
                "source": "configWarning",
                "message": "Bad config",
                "details": "see docs",
                "path": "/x/config.toml",
            },
        ),
        ("codex.warning", {"source": "deprecationNotice", "message": "Old option"}),
        (
            "codex.mcp_server",
            {
                "name": "search",
                "status": "failed",
                "error": "refused",
                "failure_reason": "reauthenticationRequired",
            },
        ),
        (
            "codex.model_rerouted",
            {"to_model": "safer", "from_model": "fake", "reason": "highRiskCyberActivity"},
        ),
    ]
    assert not any("Not ours" in str(meta) for _, meta in notices)
    # the notices caused by the settings of Draive itself are not warnings
    assert not any("multi_agent" in str(meta) for _, meta in notices)
    # haiway logs its own process discovery at debug level on linux
    codex_debugged = [message for message in debugged if message.startswith("Codex")]
    assert [message.split(":")[0] for message in codex_debugged] == [
        "Codex configWarning",
        "Codex warning",
    ]
    assert all("multi_agent" in message for message in codex_debugged)
    assert warnings == [
        "Codex warning: Be careful",
        "Codex configWarning: Bad config",
        "Codex deprecationNotice: Old option",
        "Codex MCP server search failed to start",
    ]
    assert [entry["model"] for entry in recorded] == ["safer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", ['{"answer": 42, "items": ["a"]}', '  {"nested": {"ok": true}}\n']
)
async def test_structured_output_precedes_the_result(tmp_path: Path, answer: str) -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}}
    chunks = await _run(
        tmp_path, _config(tmp_path, "structured", ANSWER=answer).updating(output_schema=schema)
    )
    assert _turn_start(tmp_path)["outputSchema"] == schema
    artifacts = [c for c in chunks if isinstance(c, ArtifactContent)]
    assert len(artifacts) == 1
    assert artifacts[0].category == "codex.structured_output"
    assert json.loads(json.dumps(artifacts[0].artifact)) == json.loads(answer)
    assert chunks.index(artifacts[0]) < chunks.index(_events(chunks, "codex.result")[0])
    assert "".join(c.text for c in chunks if isinstance(c, TextContent)) == answer


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["not json", "[1, 2]", '"text"', ""])
async def test_structured_output_must_be_a_json_object(tmp_path: Path, answer: str) -> None:
    config = _config(tmp_path, "structured", ANSWER=answer).updating(
        output_schema={"type": "object"}
    )
    with pytest.raises(CodexProtocolError, match="final message"):
        await _run(tmp_path, config)


@pytest.mark.asyncio
async def test_structured_output_requires_a_final_message(tmp_path: Path) -> None:
    config = _config(tmp_path, "usage").updating(output_schema={"type": "object"})
    with pytest.raises(CodexProtocolError, match="final message"):
        await _run(tmp_path, config)


@pytest.mark.asyncio
async def test_no_structured_output_without_a_schema(tmp_path: Path) -> None:
    chunks = await _run(tmp_path, _config(tmp_path, "structured", ANSWER='{"a": 1}'))
    assert not any(isinstance(c, ArtifactContent) for c in chunks)
    assert "outputSchema" not in _turn_start(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", ['{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a": 1e999}', '{"a": -1e999}']
)
async def test_structured_output_rejects_non_finite_numbers(tmp_path: Path, answer: str) -> None:
    config = _config(tmp_path, "structured", ANSWER=answer).updating(
        output_schema={"type": "object"}
    )
    with pytest.raises(CodexProtocolError, match="not valid JSON"):
        await _run(tmp_path, config)


@pytest.mark.asyncio
async def test_structured_output_nested_too_deep_is_not_valid_json(tmp_path: Path) -> None:
    config = _config(tmp_path, "structured", ANSWER="DEEP").updating(
        output_schema={"type": "object"}
    )
    with pytest.raises(CodexProtocolError, match="not valid JSON"):
        await _run(tmp_path, config)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["failed", "interrupted"])
async def test_unsuccessful_turn_yields_no_result(tmp_path: Path, scenario: str) -> None:
    chunks: list[Any] = []
    async with ctx.scope(
        "test",
        disposables=(
            Codex(binary=write_fake_agent_codex(tmp_path), credential=CodexApiKey(value="key")),
        ),
    ):
        with pytest.raises(CodexErrored):
            async for chunk in codex_agent("events", config=_config(tmp_path, scenario)).call(
                input="hi"
            ):
                chunks.append(chunk)
    assert _events(chunks, "codex.result") == []
    assert len(_events(chunks, "codex.failed")) == 1


def test_authentication_errors_are_only_constructible_through_their_type() -> None:
    with pytest.raises(ValueError, match="CodexAuthenticationFailed"):
        CodexErrored("denied", kind="authentication")
    assert isinstance(
        CodexErrored.of("authentication", "unauthorized", reason="denied"),
        CodexAuthenticationFailed,
    )
    other = CodexErrored.of("rate_limit", "rateLimitExceeded", reason="slow", thread_id="t")
    assert type(other) is CodexErrored
    assert (other.kind, other.native, other.thread_id) == ("rate_limit", "rateLimitExceeded", "t")
