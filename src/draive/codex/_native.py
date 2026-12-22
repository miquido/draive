import json
import shlex
from collections.abc import Mapping, Sequence
from typing import Any, Final, NamedTuple, final

from haiway import BasicValue

from draive.codex._wire import (
    CommandApprovalParams,
    CommandExecution,
    DynamicToolCall,
    ErrorBody,
    FileChange,
    FileChangeApprovalParams,
    FileUpdate,
    HttpDetail,
    ImageView,
    LegacyCommandApprovalParams,
    LegacyFileChangeApprovalParams,
    McpToolCall,
    NotificationScope,
    OtherPart,
    OtherToolItem,
    TextPart,
    WebSearch,
    parsed,
)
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
from draive.models.metrics import RATE_LIMIT_STATUS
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


type ToolItem = (
    CommandExecution
    | FileChange
    | McpToolCall
    | WebSearch
    | DynamicToolCall
    | ImageView
    | OtherToolItem
)


def applies(scope: NotificationScope, thread: str, turn: str) -> bool:
    # a notification which names no thread or turn, or names none explicitly, is about the run
    return (scope.thread_id is None or scope.thread_id == thread) and (
        scope.turn_id is None or scope.turn_id == turn
    )


def _status_kind(status: int | None) -> CodexErrorKind:
    if status == _UNAUTHORIZED:
        return "authentication"
    if status == RATE_LIMIT_STATUS:
        return "rate_limit"
    if status is not None and status >= _SERVER_ERROR:
        return "overloaded"
    return "other"


def error_kind(info: BasicValue) -> tuple[str | None, CodexErrorKind]:
    match info:
        case str():
            return info, _ERROR_KINDS.get(info, "other")

        case Mapping() if len(info) == 1:
            native, detail = next(iter(info.items()))
            if native in _STATUS_ERRORS:
                http = parsed(HttpDetail, detail)
                return native, _status_kind(http.http_status_code if http is not None else None)
            return native, _ERROR_KINDS.get(native, "other")

        case _:
            return None, "other"


def errored(error: ErrorBody | None, thread: str | None, *, reason: str) -> CodexErrored:
    # the provider message is not used, it can carry echoed requests
    native, kind = error_kind(error.codex_error_info if error is not None else None)
    return CodexErrored.of(
        kind,
        native,
        reason=f"{reason} ({native})" if native is not None else reason,
        thread_id=thread,
    )


def _invalid_approval() -> CodexProtocolError:
    return CodexProtocolError("Invalid Codex approval request")


@final
class OfferedDecisions:
    """Decisions Codex offers for a prompt, no restriction when it lists none."""

    __slots__ = ("_listed",)

    def __init__(self, listed: Sequence[BasicValue] | None) -> None:
        self._listed: Sequence[BasicValue] | None = listed

    def includes(self, decision: BasicValue) -> bool:
        return self._listed is None or decision in self._listed


@final
class ApprovalPrompt(NamedTuple):
    request: CodexApprovalRequest
    offered: OfferedDecisions


def approval_prompt(method: str, parameters: Mapping[str, Any]) -> ApprovalPrompt:
    match method:
        case "item/commandExecution/requestApproval":
            command = parsed(CommandApprovalParams, parameters)
            if command is None:
                raise _invalid_approval()
            kind = command.kind or "command"
            network = command.network_approval_context
            offered = OfferedDecisions(command.available_decisions)
            return ApprovalPrompt(
                CodexCommandApproval(
                    item_id=command.item_id,
                    command=command.command,
                    cwd=command.cwd,
                    reason=command.reason,
                    kind=kind,
                    network=CodexNetworkApproval(host=network.host, protocol=network.protocol)
                    if network is not None
                    else None,
                    additional_permissions=command.additional_permissions,
                    # a command of the user is never approved for the session
                    accept_for_session=kind != "humanCommand"
                    and offered.includes("acceptForSession"),
                ),
                offered,
            )

        case "execCommandApproval":
            legacy = parsed(LegacyCommandApprovalParams, parameters)
            if legacy is None:
                raise _invalid_approval()
            return ApprovalPrompt(
                CodexCommandApproval(
                    item_id=legacy.call_id,
                    command=shlex.join(legacy.command) if legacy.command else None,
                    cwd=legacy.cwd,
                    reason=legacy.reason,
                    kind="command",
                ),
                OfferedDecisions(None),
            )

        case "applyPatchApproval":
            patch = parsed(LegacyFileChangeApprovalParams, parameters)
            if patch is None:
                raise _invalid_approval()
            return ApprovalPrompt(
                CodexFileChangeApproval(
                    item_id=patch.call_id, reason=patch.reason, grant_root=patch.grant_root
                ),
                OfferedDecisions(None),
            )

        case _:  # file changes
            change = parsed(FileChangeApprovalParams, parameters)
            if change is None:
                raise _invalid_approval()
            return ApprovalPrompt(
                CodexFileChangeApproval(
                    item_id=change.item_id, reason=change.reason, grant_root=change.grant_root
                ),
                OfferedDecisions(None),
            )


def approval_reply(
    method: str,
    decision: CodexApprovalDecision,
    offered: OfferedDecisions | None = None,
) -> Mapping[str, Any]:
    # the legacy methods use their own decision names
    legacy = method in LEGACY_APPROVALS
    value: BasicValue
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


def _json(value: BasicValue) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _tool_name(item: ToolItem) -> str:
    match item:
        case McpToolCall() | DynamicToolCall():
            return str(item.tool)

        case _:
            return item.type


def _changes(item: FileChange) -> Sequence[Mapping[str, BasicValue]]:
    return [
        {"path": change.path, "kind": change.kind.type}
        for change in item.changes
        if isinstance(change, FileUpdate)
    ]


def tool_use(item: ToolItem) -> ProcessingEvent:
    arguments: BasicValue = {}
    meta: dict[str, BasicValue] = {}
    match item:
        case CommandExecution():
            arguments = {"command": item.command, "cwd": item.cwd}

        case FileChange():
            arguments = {"changes": _changes(item)}

        case McpToolCall():
            arguments = item.arguments
            meta["server"] = str(item.server)

        case WebSearch():
            arguments = {"query": item.query}

        case DynamicToolCall():
            arguments = item.arguments

        case ImageView():
            arguments = {"path": item.path}

        case OtherToolItem():
            pass

    return ProcessingEvent.of(
        "codex.tool_use",
        meta={
            "tool": _tool_name(item),
            "identifier": str(item.id),
            "arguments": _json(arguments),
            **meta,
        },
    )


def _texts(parts: Sequence[TextPart | OtherPart] | None) -> str:
    return "\n".join(part.text for part in parts or () if isinstance(part, TextPart) and part.text)


def tool_result(item: ToolItem) -> ProcessingEvent:
    failed = False
    content = ""
    exit_code: int | None = None
    duration: int | None = None
    match item:
        case CommandExecution():
            failed = item.status in ("failed", "declined")
            content = item.aggregated_output or ""
            exit_code = item.exit_code
            duration = item.duration_ms

        case McpToolCall():
            failed = item.status in ("failed", "declined")
            duration = item.duration_ms
            if item.error is not None:
                failed = True
                content = item.error.message
            elif item.result is not None:
                content = _texts(item.result.content)

        case DynamicToolCall():
            failed = item.status in ("failed", "declined") or item.success is False
            duration = item.duration_ms
            content = _texts(item.content_items)

        case FileChange() | OtherToolItem():
            failed = item.status in ("failed", "declined")

        case WebSearch() | ImageView():
            pass

    meta: dict[str, BasicValue] = {
        "tool": _tool_name(item),
        "identifier": str(item.id),
        "failed": failed,
    }
    if exit_code is not None:
        meta["exit_code"] = exit_code
    if duration is not None:
        meta["duration_ms"] = duration
    return ProcessingEvent.of("codex.tool_result", content, meta=meta)
