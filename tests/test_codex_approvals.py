import json
from pathlib import Path
from typing import Any

import pytest
from haiway import ValidationError, ctx

from draive.codex.agent import codex_agent
from draive.codex.client import Codex
from draive.codex.config import CodexConfig
from draive.codex.credentials import CodexApiKey, CodexChatGPTToken
from draive.codex.types import (
    CodexApprovalAccept,
    CodexApprovalDecision,
    CodexApprovalDecline,
    CodexApprovalRequest,
    CodexCommandApproval,
    CodexFailed,
    CodexFileChangeApproval,
    CodexNetworkApproval,
)
from draive.utils import ProcessingEvent
from tests._codex_agent_cli import write_fake_agent_codex

COMMAND: tuple[str, dict[str, Any]] = (
    "item/commandExecution/requestApproval",
    {"itemId": "cmd", "command": "rm -rf x", "cwd": "/work", "reason": "needs network"},
)
FILE_CHANGE: tuple[str, dict[str, Any]] = (
    "item/fileChange/requestApproval",
    {"itemId": "patch", "reason": "more access", "grantRoot": "/work"},
)
LEGACY_COMMAND: tuple[str, dict[str, Any]] = (
    "execCommandApproval",
    {"callId": "legacy-cmd", "command": ["git", "commit", "-m", "a b"], "cwd": "/work"},
)
LEGACY_PATCH: tuple[str, dict[str, Any]] = (
    "applyPatchApproval",
    {"callId": "legacy-patch", "fileChanges": {}, "grantRoot": None, "reason": "r"},
)
REQUESTS: list[tuple[tuple[str, dict[str, Any]], CodexApprovalRequest]] = [
    (
        COMMAND,
        CodexCommandApproval(
            item_id="cmd",
            command="rm -rf x",
            cwd="/work",
            reason="needs network",
            kind="command",
        ),
    ),
    (
        (
            "item/commandExecution/requestApproval",
            {"itemId": "stdin", "kind": "writeStdin", "command": None},
        ),
        CodexCommandApproval(item_id="stdin", kind="writeStdin"),
    ),
    (
        (
            "item/commandExecution/requestApproval",
            {
                "itemId": "net",
                "command": "curl x",
                "kind": "command",
                "networkApprovalContext": {"host": "example.com", "protocol": "https"},
                "additionalPermissions": {"network": {"enabled": True}},
                "proposedExecpolicyAmendment": ["curl"],
            },
        ),
        CodexCommandApproval(
            item_id="net",
            command="curl x",
            kind="command",
            network=CodexNetworkApproval(host="example.com", protocol="https"),
            additional_permissions={"network": {"enabled": True}},
        ),
    ),
    (
        (
            "execCommandApproval",
            {"callId": "legacy-empty", "command": [], "cwd": "/work"},
        ),
        CodexCommandApproval(item_id="legacy-empty", command=None, cwd="/work", kind="command"),
    ),
    (
        FILE_CHANGE,
        CodexFileChangeApproval(item_id="patch", reason="more access", grant_root="/work"),
    ),
    (
        LEGACY_COMMAND,
        CodexCommandApproval(
            item_id="legacy-cmd", command="git commit -m 'a b'", cwd="/work", kind="command"
        ),
    ),
    (LEGACY_PATCH, CodexFileChangeApproval(item_id="legacy-patch", reason="r")),
]
DECISIONS: list[tuple[CodexApprovalDecision, str, Any]] = [
    (CodexApprovalAccept(), "accept", "approved"),
    (CodexApprovalAccept(for_session=True), "acceptForSession", "approved_for_session"),
    (CodexApprovalDecline(), "decline", {"denied": {"rejection": "Declined by Draive"}}),
    (CodexApprovalDecline(interrupt=True), "cancel", "abort"),
]


def _config(path: Path, scenario: str, **environment: str) -> CodexConfig:
    return CodexConfig(
        environment={"SCENARIO": scenario, "EVENT_LOG": str(path / "events"), **environment}
    )


def _replies(path: Path) -> list[dict[str, Any]]:
    entries = [json.loads(line) for line in (path / "events").read_text().splitlines()]
    return [entry["reply"] for entry in entries if "reply" in entry]


async def _run(
    path: Path,
    approvals: list[tuple[str, dict[str, Any]]],
    *,
    handling: Any = None,
    credential: Any = None,
) -> None:
    async with ctx.scope(
        "test",
        disposables=(
            Codex(
                binary=write_fake_agent_codex(path),
                credential=credential or CodexApiKey(value="key"),
                handling=handling,
            ),
        ),
    ):
        config = _config(path, "approvals", APPROVALS=json.dumps(approvals))
        _ = [chunk async for chunk in codex_agent("approvals", config=config).call(input="hi")]


def _is_legacy(method: str) -> bool:
    return method in ("execCommandApproval", "applyPatchApproval")


@pytest.mark.asyncio
@pytest.mark.parametrize(("native", "request_state"), REQUESTS)
@pytest.mark.parametrize(("decision", "modern", "legacy"), DECISIONS)
async def test_approval_round_trip(
    tmp_path: Path,
    native: tuple[str, dict[str, Any]],
    request_state: CodexApprovalRequest,
    decision: CodexApprovalDecision,
    modern: str,
    legacy: Any,
) -> None:
    received: list[CodexApprovalRequest] = []

    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        received.append(request)
        return decision

    await _run(tmp_path, [native], handling=handling)
    assert received == [request_state]
    assert [reply["result"] for reply in _replies(tmp_path)] == [
        {"decision": legacy if _is_legacy(native[0]) else modern}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [COMMAND, FILE_CHANGE, LEGACY_COMMAND, LEGACY_PATCH])
async def test_approvals_are_declined_without_a_handler(
    tmp_path: Path, native: tuple[str, dict[str, Any]]
) -> None:
    await _run(tmp_path, [native])
    expected = (
        {"denied": {"rejection": "Declined by Draive"}} if _is_legacy(native[0]) else "decline"
    )
    assert [reply["result"] for reply in _replies(tmp_path)] == [{"decision": expected}]


@pytest.mark.asyncio
@pytest.mark.parametrize("returned", [None, {"decision": "accept"}, "accept"])
async def test_invalid_decision_fails_the_run(tmp_path: Path, returned: Any) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return returned

    with pytest.raises(CodexFailed, match="handler failed"):
        await _run(tmp_path, [COMMAND], handling=handling)
    assert _replies(tmp_path) == []


def _human_command(*available: Any) -> tuple[str, dict[str, Any]]:
    return (
        "item/commandExecution/requestApproval",
        {
            "itemId": "human",
            "kind": "humanCommand",
            "availableDecisions": list(available),
        },
    )


@pytest.mark.asyncio
async def test_approval_which_is_not_offered_fails_the_run(tmp_path: Path) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return CodexApprovalAccept(for_session=True)

    with pytest.raises(CodexFailed, match="handler failed"):
        await _run(tmp_path, [_human_command("accept", "decline")], handling=handling)
    assert _replies(tmp_path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "native"),
    [(CodexApprovalDecline(), "decline"), (CodexApprovalDecline(interrupt=True), "cancel")],
)
async def test_decline_is_sent_even_when_not_listed(
    tmp_path: Path, decision: CodexApprovalDecision, native: str
) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return decision

    await _run(tmp_path, [_human_command("accept")], handling=handling)
    assert [reply["result"] for reply in _replies(tmp_path)] == [{"decision": native}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("available", "expected"),
    [(["accept", "decline"], False), (["accept", "acceptForSession"], True), (None, True)],
)
async def test_request_tells_whether_session_accept_is_offered(
    tmp_path: Path, available: list[str] | None, expected: bool
) -> None:
    received: list[CodexApprovalRequest] = []

    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        received.append(request)
        return CodexApprovalDecline()

    parameters: dict[str, Any] = {"itemId": "x"}
    if available is not None:
        parameters["availableDecisions"] = available
    await _run(tmp_path, [("item/commandExecution/requestApproval", parameters)], handling=handling)
    (request,) = received
    assert isinstance(request, CodexCommandApproval)
    assert request.accept_for_session is expected


@pytest.mark.asyncio
async def test_human_command_is_never_offered_for_the_session(tmp_path: Path) -> None:
    received: list[CodexApprovalRequest] = []

    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        received.append(request)
        return CodexApprovalDecline()

    await _run(
        tmp_path, [_human_command("accept", "acceptForSession", "decline")], handling=handling
    )
    (request,) = received
    assert isinstance(request, CodexCommandApproval)
    assert request.accept_for_session is False


@pytest.mark.asyncio
async def test_decision_which_is_offered_is_sent(tmp_path: Path) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return CodexApprovalAccept()

    await _run(
        tmp_path,
        [_human_command("accept", {"acceptWithExecpolicyAmendment": {"execpolicy_amendment": []}})],
        handling=handling,
    )
    assert [reply["result"] for reply in _replies(tmp_path)] == [{"decision": "accept"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "parameters",
    [
        {"itemId": "x", "kind": "bogus"},
        {"itemId": "x", "networkApprovalContext": {"host": "h", "protocol": "ftp"}},
        {"itemId": "x", "networkApprovalContext": "nope"},
        {"itemId": "x", "additionalPermissions": []},
    ],
)
async def test_malformed_command_approval_is_a_protocol_error(
    tmp_path: Path, parameters: dict[str, Any]
) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return CodexApprovalAccept()

    with pytest.raises(CodexFailed, match="Invalid Codex approval request"):
        await _run(
            tmp_path,
            [("item/commandExecution/requestApproval", parameters)],
            handling=handling,
        )


@pytest.mark.asyncio
async def test_missing_identifier_is_a_protocol_error(tmp_path: Path) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return CodexApprovalAccept()

    with pytest.raises(CodexFailed, match="Invalid Codex approval request"):
        await _run(
            tmp_path,
            [("item/commandExecution/requestApproval", {"itemId": None})],
            handling=handling,
        )


def _refresh_run(path: Path, credential: Any) -> Any:
    async def run() -> None:
        async with ctx.scope(
            "test",
            disposables=(Codex(binary=write_fake_agent_codex(path), credential=credential),),
        ):
            config = _config(path, "refresh")
            _ = [chunk async for chunk in codex_agent("refresh", config=config).call(input="hi")]

    return run()


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [None, "plus"])
async def test_token_refresh_round_trip(tmp_path: Path, plan: str | None) -> None:
    calls: list[tuple[str, str | None]] = []

    async def refreshing(reason: str, previous: str | None, /) -> CodexChatGPTToken:
        calls.append((reason, previous))
        return CodexChatGPTToken(access_token="fresh", account_id="account-2", plan_type=plan)

    await _refresh_run(
        tmp_path,
        CodexChatGPTToken(access_token="stale", account_id="account-1", refreshing=refreshing),
    )
    assert calls == [("unauthorized", "account-1")]
    expected = {"accessToken": "fresh", "chatgptAccountId": "account-2"}
    assert [reply["result"] for reply in _replies(tmp_path)] == [
        {**expected, **({"chatgptPlanType": plan} if plan else {})}
    ]


@pytest.mark.asyncio
async def test_a_refreshed_token_is_redacted_from_failed_server_events(tmp_path: Path) -> None:
    async def refreshing(reason: str, previous: str | None, /) -> CodexChatGPTToken:
        return CodexChatGPTToken(access_token="fresh-secret", account_id="account-2")

    credential = CodexChatGPTToken(
        access_token="stale", account_id="account-1", refreshing=refreshing
    )
    async with ctx.scope(
        "test",
        disposables=(Codex(binary=write_fake_agent_codex(tmp_path), credential=credential),),
    ):
        chunks = [
            chunk
            async for chunk in codex_agent(
                "refresh", config=_config(tmp_path, "refresh_echo")
            ).call(input="hi")
        ]
    failed = [c for c in chunks if isinstance(c, ProcessingEvent) and c.event == "codex.mcp_server"]
    assert [dict(event.meta) for event in failed] == [
        {"name": "r", "status": "failed", "error": "refused ***", "failure_reason": "bad ***"}
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", ["api_key", "token"])
async def test_token_refresh_is_unsupported_without_a_refresher(
    tmp_path: Path, credential: str
) -> None:
    await _refresh_run(
        tmp_path,
        CodexApiKey(value="key")
        if credential == "api_key"
        else CodexChatGPTToken(access_token="stale", account_id="account-1"),
    )
    (reply,) = _replies(tmp_path)
    assert reply["error"]["code"] == -32601


@pytest.mark.asyncio
@pytest.mark.parametrize("returned", ["failure", "invalid"])
async def test_failing_token_refresh_fails_the_run(tmp_path: Path, returned: str) -> None:
    async def refreshing(reason: str, previous: str | None, /) -> Any:
        if returned == "failure":
            raise RuntimeError("secret refresh detail")
        return None  # misbehaving application code

    with pytest.raises(CodexFailed, match="token refresh failed") as raised:
        await _refresh_run(
            tmp_path,
            CodexChatGPTToken(access_token="stale", account_id="account-1", refreshing=refreshing),
        )
    assert "secret" not in str(raised.value)
    assert _replies(tmp_path) == []


def test_token_representation_excludes_secrets() -> None:
    async def refreshing(reason: str, previous: str | None, /) -> CodexChatGPTToken:
        raise NotImplementedError

    token = CodexChatGPTToken(access_token="secret-token", account_id="a", refreshing=refreshing)
    assert "secret-token" not in repr(token)
    with pytest.raises(ValidationError):
        CodexChatGPTToken(access_token=" ", account_id="a", refreshing=refreshing)


@pytest.mark.asyncio
async def test_human_command_is_never_accepted_for_the_session_even_when_listed(
    tmp_path: Path,
) -> None:
    async def handling(request: CodexApprovalRequest, /) -> CodexApprovalDecision:
        return CodexApprovalAccept(for_session=True)

    with pytest.raises(CodexFailed, match="handler failed"):
        await _run(
            tmp_path,
            [_human_command("accept", "acceptForSession", "decline")],
            handling=handling,
        )
    assert _replies(tmp_path) == []
