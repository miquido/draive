import json
import shlex
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal, cast, final

from haiway import BasicValue

from draive.codex.types import (
    CodexApprovalAccept,
    CodexApprovalDecision,
    CodexApprovalDecline,
    CodexApprovalRequest,
    CodexCommandApproval,
    CodexErrored,
    CodexErrorKind,
    CodexFileChangeApproval,
    CodexNetworkApproval,
    CodexProtocolError,
)
from draive.utils import ProcessingEvent

LEGACY_APPROVALS: Final[frozenset[str]] = frozenset(("execCommandApproval", "applyPatchApproval"))
APPROVALS: Final[frozenset[str]] = frozenset(
    ("item/commandExecution/requestApproval", "item/fileChange/requestApproval", *LEGACY_APPROVALS)
)

# notices Codex sends because of the settings Draive stages itself (exact text of 0.173.0): the
# multi_agent feature is deprecated, but still enabled by default, so it has to stay disabled
STAGED_NOTICES: Final[frozenset[str]] = frozenset(
    (
        "`[features].multi_agent` is deprecated. It still controls the V1 fallback. "
        "`[agents].enabled = false` disables subagent tools even when the model selects a "
        "subagent version, unless `[features].multi_agent_v2` is enabled.",
    )
)

_UNAUTHORIZED: Final[int] = 401
_TOO_MANY_REQUESTS: Final[int] = 429
_SERVER_ERROR: Final[int] = 500

# every member of the native CodexErrorInfo, a member which is not listed (new in a later Codex
# release) is reported as other
_ERROR_KINDS: Final[Mapping[str, CodexErrorKind]] = {
    "unauthorized": "authentication",
    "rateLimitExceeded": "rate_limit",
    "usageLimitExceeded": "usage_limit",
    "sessionBudgetExceeded": "usage_limit",
    "apiKeySpendLimitExceeded": "usage_limit",
    "projectSpendLimitExceeded": "usage_limit",
    "organizationSpendLimitExceeded": "usage_limit",
    "contextWindowExceeded": "context_overflow",
    "modelNotFound": "model_unavailable",
    "serverOverloaded": "overloaded",
    "internalServerError": "overloaded",
    "flexUnavailable": "overloaded",
    "policyCapacityUnavailable": "overloaded",
    "sandboxError": "sandbox",
    "cyberPolicy": "other",
    "bioPolicy": "other",
    "misalignmentPolicyViolation": "other",
    "inferenceHookDenied": "other",
    "tooManyDenials": "other",
    "badRequest": "other",
    "threadRollbackFailed": "other",
    "activeTurnNotSteerable": "other",
    "other": "other",
}
# connection failures of the model provider are told apart by the HTTP status they carry, a 401
# of the provider arrives as httpConnectionFailed and not as unauthorized
_STATUS_ERRORS: Final[frozenset[str]] = frozenset(
    (
        "httpConnectionFailed",
        "responseStreamConnectionFailed",
        "responseStreamDisconnected",
        "responseTooManyFailedAttempts",
    )
)


def mapping(value: Any) -> Mapping[str, Any] | None:
    return cast(Mapping[str, Any], value) if isinstance(value, dict) else None


def sequence(value: Any) -> Sequence[Any]:
    return cast(Sequence[Any], value) if isinstance(value, list) else ()


def text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def integer(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def applies(params: Mapping[str, Any], thread: str, turn: str) -> bool:
    # a notification which names no thread or turn, or names none explicitly, is about the run
    identifier = params.get("threadId")
    if isinstance(identifier, str) and identifier != thread:
        return False
    identifier = params.get("turnId")
    return not isinstance(identifier, str) or identifier == turn


def _status_kind(status: int | None) -> CodexErrorKind:
    if status == _UNAUTHORIZED:
        return "authentication"
    if status == _TOO_MANY_REQUESTS:
        return "rate_limit"
    if status is not None and status >= _SERVER_ERROR:
        return "overloaded"
    return "other"


def error_kind(info: Any) -> tuple[str | None, CodexErrorKind]:
    if isinstance(info, str):
        return info, _ERROR_KINDS.get(info, "other")
    if (tagged := mapping(info)) is not None and len(tagged) == 1:
        native, detail = next(iter(tagged.items()))
        if native in _STATUS_ERRORS:
            return native, _status_kind(integer((mapping(detail) or {}).get("httpStatusCode")))
        return native, _ERROR_KINDS.get(native, "other")
    return None, "other"


def errored(error: Any, thread: str | None, *, reason: str) -> CodexErrored:
    # the provider message is not used, it can carry echoed requests
    native, kind = error_kind((mapping(error) or {}).get("codexErrorInfo"))
    return CodexErrored.of(
        kind,
        native,
        reason=f"{reason} ({native})" if native is not None else reason,
        thread_id=thread,
    )


def _command_kind(value: Any) -> Literal["command", "writeStdin", "humanCommand"]:
    # an older server sends no kind at all
    match value:
        case None:
            return "command"

        case "command" | "writeStdin" | "humanCommand":
            return value

        case _:
            raise CodexProtocolError("Invalid Codex approval request")


def _network_approval(value: Any) -> CodexNetworkApproval | None:
    if value is None:
        return None
    if (context := mapping(value)) is None:
        raise CodexProtocolError("Invalid Codex approval request")
    host, protocol = text(context.get("host")), context.get("protocol")
    match protocol:
        case "http" | "https" | "socks5Tcp" | "socks5Udp":
            pass

        case _:
            raise CodexProtocolError("Invalid Codex approval request")
    if host is None:
        raise CodexProtocolError("Invalid Codex approval request")
    return CodexNetworkApproval(host=host, protocol=protocol)


def _additional_permissions(value: Any) -> Mapping[str, BasicValue] | None:
    if value is None:
        return None
    if (permissions := mapping(value)) is None:
        raise CodexProtocolError("Invalid Codex approval request")
    return cast(Mapping[str, BasicValue], permissions)  # raw JSON object of the protocol


@final
class OfferedDecisions:
    """Decisions Codex offers for a prompt, no restriction when it lists none."""

    __slots__ = ("_listed",)

    def __init__(self, listed: Sequence[Any] | None) -> None:
        self._listed: Sequence[Any] | None = listed

    @staticmethod
    def of(parameters: Mapping[str, Any]) -> OfferedDecisions:
        listed = parameters.get("availableDecisions")
        return OfferedDecisions(sequence(listed) if isinstance(listed, list) else None)

    def includes(self, decision: Any) -> bool:
        return self._listed is None or decision in self._listed


def approval_request(
    method: str,
    parameters: Mapping[str, Any],
    offered: OfferedDecisions,
) -> CodexApprovalRequest:
    identifier = text(parameters.get("callId" if method in LEGACY_APPROVALS else "itemId"))
    if identifier is None:
        raise CodexProtocolError("Invalid Codex approval request")
    reason = text(parameters.get("reason"))
    match method:
        case "item/commandExecution/requestApproval":
            kind = _command_kind(parameters.get("kind"))
            return CodexCommandApproval(
                item_id=identifier,
                command=text(parameters.get("command")),
                cwd=text(parameters.get("cwd")),
                reason=reason,
                kind=kind,
                network=_network_approval(parameters.get("networkApprovalContext")),
                additional_permissions=_additional_permissions(
                    parameters.get("additionalPermissions")
                ),
                # a command of the user is never approved for the session
                accept_for_session=kind != "humanCommand" and offered.includes("acceptForSession"),
            )

        case "execCommandApproval":
            parts = sequence(parameters.get("command"))
            return CodexCommandApproval(
                item_id=identifier,
                command=shlex.join(parts)
                if parts and all(isinstance(part, str) for part in parts)
                else None,
                cwd=text(parameters.get("cwd")),
                reason=reason,
                kind="command",
            )

        case _:  # file changes, native and legacy ones
            return CodexFileChangeApproval(
                item_id=identifier,
                reason=reason,
                grant_root=text(parameters.get("grantRoot")),
            )


def approval_reply(
    method: str,
    decision: CodexApprovalDecision,
    offered: OfferedDecisions | None = None,
) -> Mapping[str, Any]:
    # the legacy methods use their own decision names
    legacy = method in LEGACY_APPROVALS
    value: Any
    match decision:
        case CodexApprovalAccept(for_session=True):
            value = "approved_for_session" if legacy else "acceptForSession"

        case CodexApprovalAccept():
            value = "approved" if legacy else "accept"

        case CodexApprovalDecline(interrupt=True):
            value = "abort" if legacy else "cancel"

        case CodexApprovalDecline():
            value = {"denied": {"rejection": "Declined by Draive"}} if legacy else "decline"

        case _:
            raise TypeError("Invalid approval decision")

    # an approval Codex did not offer for the prompt would grant more than the prompt allows. A
    # decline never grants anything and is sent as is, Codex does not list one on every prompt
    # (the prompts of commands offer only accept and cancel, and still honor a plain decline)
    if (
        isinstance(decision, CodexApprovalAccept)
        and offered is not None
        and not offered.includes(value)
    ):
        raise ValueError("Approval decision is not available for this request")
    return {"decision": value}


def _json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _tool_name(item: Mapping[str, Any]) -> str:
    kind = item.get("type")
    if kind in ("mcpToolCall", "dynamicToolCall"):
        return str(item.get("tool"))
    return str(kind)


def _changes(item: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    changes: list[Mapping[str, Any]] = []
    for value in sequence(item.get("changes")):
        if (change := mapping(value)) is None:
            continue
        kind = change.get("kind")
        changes.append(
            {"path": change.get("path"), "kind": (mapping(kind) or {}).get("type", kind)}
        )
    return changes


def tool_use(item: Mapping[str, Any]) -> ProcessingEvent:
    arguments: Any = {}
    meta: dict[str, BasicValue] = {}
    match item.get("type"):
        case "commandExecution":
            arguments = {"command": item.get("command"), "cwd": item.get("cwd")}

        case "fileChange":
            arguments = {"changes": _changes(item)}

        case "mcpToolCall":
            arguments = item.get("arguments")
            meta["server"] = str(item.get("server"))

        case "webSearch":
            arguments = {"query": item.get("query")}

        case "dynamicToolCall":
            arguments = item.get("arguments")

        case "imageView":
            arguments = {"path": item.get("path")}

        case _:
            pass

    return ProcessingEvent.of(
        "codex.tool_use",
        meta={
            "tool": _tool_name(item),
            "identifier": str(item.get("id")),
            "arguments": _json(arguments),
            **meta,
        },
    )


def _texts(parts: Any) -> str:
    texts: list[str] = []
    for value in sequence(parts):
        if (part := mapping(value)) is not None and (content := text(part.get("text"))):
            texts.append(content)
    return "\n".join(texts)


def tool_result(item: Mapping[str, Any]) -> ProcessingEvent:
    failed = item.get("status") in ("failed", "declined")
    content = ""
    match item.get("type"):
        case "commandExecution":
            content = text(item.get("aggregatedOutput")) or ""

        case "mcpToolCall":
            if (error := mapping(item.get("error"))) is not None:
                failed = True
                content = text(error.get("message")) or ""
            else:
                content = _texts((mapping(item.get("result")) or {}).get("content"))

        case "dynamicToolCall":
            failed = failed or item.get("success") is False
            content = _texts(item.get("contentItems"))

        case _:
            pass

    meta: dict[str, BasicValue] = {
        "tool": _tool_name(item),
        "identifier": str(item.get("id")),
        "failed": failed,
    }
    for name, native in (("exit_code", "exitCode"), ("duration_ms", "durationMs")):
        if (value := integer(item.get(native))) is not None:
            meta[name] = value
    return ProcessingEvent.of("codex.tool_result", content, meta=meta)
