import asyncio
import json
import tempfile
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final, NamedTuple, final

from haiway import BasicValue, FileException, State, SubprocessMarker, TemporaryDirectory, ctx

from draive.codex._callbacks import CallbackExpired, callback_result, within
from draive.codex._catalog import CATALOG_FILE, minimal_catalog
from draive.codex._deadline import Deadline
from draive.codex._directories import Directories
from draive.codex._json import strict_loads_object
from draive.codex._native import (
    APPROVALS,
    STAGED_NOTICES,
    applies,
    approval_prompt,
    approval_reply,
    errored,
    tool_result,
    tool_use,
)
from draive.codex._wire import (
    AgentMessage,
    CompletedTurn,
    ConfigWarning,
    DeprecationNotice,
    Empty,
    ErrorBody,
    ErrorNotification,
    ItemNotification,
    LoginCompleted,
    McpStatus,
    ModelRerouted,
    NotificationScope,
    OtherItem,
    Reasoning,
    RpcError,
    RpcErrorResponse,
    RpcMessage,
    RpcNotification,
    RpcRequest,
    RpcResponse,
    RpcUnexpected,
    StartedThread,
    StartedTurn,
    TextDelta,
    TokenRefreshParams,
    TokenUsageBreakdown,
    TokenUsageNotification,
    ToolCallParams,
    ToolScope,
    UserMessage,
    WarningNotice,
    decoded_rpc,
    parsed,
)
from draive.codex.config import (
    MCP_TOKEN_PREFIX,
    CodexConfig,
    CodexNativeOptions,
    CodexProjectInstructions,
    CodexSandboxing,
    CodexTrustedProject,
    CodexWorkspaceSandbox,
)
from draive.codex.credentials import CodexApiKey, CodexChatGPTToken
from draive.codex.instructions import project_instructions, project_root
from draive.codex.process import (
    CodexConnection,
    Turn,
    bundled_catalog,
    connect,
)
from draive.codex.sessions import (
    SessionRecord,
    bounded_mkdir,
    read_session,
    save_session,
    session_lock,
    session_place,
)
from draive.codex.tools import input_parts, specifications
from draive.codex.types import (
    CodexApprovalAccept,
    CodexApprovalDecline,
    CodexCommandApproval,
    CodexErrored,
    CodexFailed,
    CodexProtocolError,
    CodexRequest,
    CodexTimedOut,
    CodexUnavailable,
)
from draive.models import record_usage_metrics
from draive.multimodal import (
    ArtifactContent,
    MultimodalContent,
    MultimodalContentPart,
    TextContent,
)
from draive.tools import ToolException
from draive.utils import ProcessingEvent
from draive.utils._sessions import SessionStamp

_INVALID_PARAMS: Final[int] = -32600


@asynccontextmanager
async def _workspace(
    request: CodexRequest, deadline: Deadline
) -> AsyncGenerator[tuple[Path, Path | None]]:
    if request.session is not None:
        base = Path(request.session.state_directory).expanduser().resolve()
        identifier = str(request.session.identifier)
        async with AsyncExitStack() as stack:
            try:
                await bounded_mkdir(base, deadline=deadline, private=False)
                mapping = await stack.enter_async_context(
                    session_lock(base, identifier, deadline=deadline)
                )
                root = session_place(base, identifier).root
                await bounded_mkdir(root.parent, deadline=deadline)
                await bounded_mkdir(root, deadline=deadline)
            except TimeoutError:
                raise CodexTimedOut("Codex timed out preparing its session lock") from None
            except OSError:
                raise CodexUnavailable("Unable to prepare Codex session storage") from None
            yield root, mapping
        return
    async with AsyncExitStack() as stack:
        try:
            directory = await stack.enter_async_context(
                TemporaryDirectory.prepared(prefix="draive-codex-", parent=tempfile.gettempdir())
            )
        # no usable system temporary directory is reported by gettempdir as FileNotFoundError
        except FileException, FileNotFoundError:
            raise CodexUnavailable("Unable to prepare Codex workspace") from None
        yield directory.path, None


class _ThreadMissing(CodexUnavailable):
    pass


_CLIENT_VERSION: Final[str] = version("draive")


_STRUCTURED_OUTPUT_CATEGORY: Final[str] = "codex.structured_output"
_TOKEN_REFRESH: Final[str] = "account/chatgptAuthTokens/refresh"


def _failure(message: str) -> Mapping[str, Any]:
    return {"success": False, "contentItems": [{"type": "inputText", "text": message}]}


def _default_reply(method: str) -> Mapping[str, Any] | None:
    match method:
        case "item/permissions/requestApproval":
            return {"permissions": {}, "scope": "turn"}

        case "item/tool/requestUserInput":
            return {"answers": {}}

        case "mcpServer/elicitation/request":
            return {"action": "cancel"}

        case _:
            return None


def _envelope(message: Mapping[str, Any]) -> RpcMessage:
    if (envelope := decoded_rpc(message)) is None:
        raise CodexProtocolError("Invalid Codex message")
    return envelope


def _rejection(method: str, error: RpcError) -> Exception:
    if (
        method == "thread/resume"
        and error.code == _INVALID_PARAMS
        and error.message.startswith("no rollout found for thread id ")
    ):
        return _ThreadMissing("Codex has no persisted state for this thread")
    # Provider messages can contain echoed requests or credentials.
    rejected = f"Codex rejected {method} (code {error.code})"
    if method in ("initialize", "account/login/start", "thread/start", "thread/resume"):
        return CodexUnavailable(f"{rejected}; check credentials and configuration")
    return CodexFailed(rejected)


class _RPC:
    def __init__(self, connection: CodexConnection, request: CodexRequest) -> None:
        self.connection = connection
        self.request = request
        self.notifications: deque[RpcNotification] = deque()
        self.sequence = 0

    async def call[Result: State](
        self,
        method: str,
        parameters: Mapping[str, Any],
        expecting: type[Result],
    ) -> Result:
        self.sequence += 1
        identifier = self.sequence
        await self.connection.send({"id": identifier, "method": method, "params": parameters})
        while True:
            message = _envelope(await self.connection.receive())
            match message:
                case RpcRequest(id=request_id, method=request_method, params=request_params):
                    # no turn is known until it is started
                    await self.handle(request_method, request_id, request_params, None)

                case RpcNotification():
                    self.notifications.append(message)

                case RpcResponse(id=response_id, result=content) if response_id == identifier:
                    if (result := parsed(expecting, content)) is None:
                        raise CodexProtocolError("Invalid Codex response result")
                    return result

                case RpcErrorResponse(id=response_id, error=error) if response_id == identifier:
                    raise _rejection(method, error)

                case RpcResponse() | RpcErrorResponse():
                    raise CodexProtocolError("Unexpected Codex response identifier")

                case RpcUnexpected():
                    raise CodexProtocolError("Unexpected Codex response")

    async def next(self, turn: Turn) -> RpcNotification:
        while True:
            message = (
                self.notifications.popleft()
                if self.notifications
                else _envelope(await self.connection.receive())
            )
            match message:
                case RpcNotification():
                    return message

                case RpcRequest(id=request_id, method=request_method, params=request_params):
                    await self.handle(request_method, request_id, request_params, turn)

                case RpcResponse() | RpcErrorResponse() | RpcUnexpected():
                    raise CodexProtocolError("Unexpected Codex response")

    async def handle(
        self,
        method: str,
        identifier: str | int,
        parameters: Mapping[str, Any],
        turn: Turn | None,
    ) -> None:
        result = await self._result(method, parameters, turn)
        if result is None:
            await self.connection.send(
                {
                    "id": identifier,
                    "error": {"code": -32601, "message": "Unsupported client request"},
                }
            )
            return
        await self.connection.send({"id": identifier, "result": result})

    async def _result(
        self, method: str, parameters: Mapping[str, Any], turn: Turn | None
    ) -> Mapping[str, Any] | None:
        if method == "item/tool/call":
            return await _tool_result(self.request, self.connection, turn, parameters)
        if method in APPROVALS:
            return await self.approval(method, parameters)
        if method == _TOKEN_REFRESH:
            return await self.refresh(parameters)
        return _default_reply(method)

    async def _calling[Result](
        self, invoking: Callable[[], Awaitable[Result]], failure: str
    ) -> Result:
        try:
            return await callback_result(
                invoking,
                deadline=self.connection.deadline,
                grace=self.request.config.stop_grace,
            )
        except CallbackExpired:
            raise CodexTimedOut() from None
        except Exception:
            raise CodexFailed(failure) from None

    async def approval(self, method: str, parameters: Mapping[str, Any]) -> Mapping[str, Any]:
        handling = self.request.handling
        if handling is None:
            return approval_reply(method, CodexApprovalDecline())
        request, offered = approval_prompt(method, parameters)

        async def deciding() -> Mapping[str, Any]:
            decision = await handling(request)
            # the request tells whether a session-wide approval is possible, i.e. never for
            # a command of the user, also when Codex lists it
            if (
                isinstance(decision, CodexApprovalAccept)
                and decision.for_session
                and isinstance(request, CodexCommandApproval)
                and not request.accept_for_session
            ):
                raise ValueError("Approval decision is not available for this request")

            return approval_reply(method, decision, offered)

        return await self._calling(deciding, "Codex server request handler failed")

    async def refresh(self, parameters: Mapping[str, Any]) -> Mapping[str, Any] | None:
        credential = self.request.credential
        if not isinstance(credential, CodexChatGPTToken) or credential.refreshing is None:
            return None
        refreshing = credential.refreshing
        if (details := parsed(TokenRefreshParams, parameters)) is None:
            ctx.log_debug("Ignored a malformed Codex token refresh request")
            return None  # a malformed request is answered as an unsupported one
        reason, previous = details.reason, details.previous_account_id

        async def refreshed() -> Mapping[str, Any]:
            token = await refreshing(reason, previous)
            self.connection.hide(token.access_token)
            return {
                "accessToken": token.access_token,
                "chatgptAccountId": token.account_id,
                **({"chatgptPlanType": token.plan_type} if token.plan_type is not None else {}),
            }

        return await self._calling(refreshed, "Codex token refresh failed")


def _verify_tool_turn(turn: Turn | None, parameters: Mapping[str, Any]) -> None:
    # both identifiers are required by the protocol, a missing one is a mismatch
    if turn is None:
        raise CodexProtocolError("Tool request for an unexpected turn")
    if (scope := parsed(ToolScope, parameters)) is None:
        raise CodexProtocolError("Tool request for an unexpected thread")
    if scope.thread_id != turn.thread:
        raise CodexProtocolError("Tool request for an unexpected thread")
    if scope.turn_id != turn.turn:
        raise CodexProtocolError("Tool request for an unexpected turn")


async def _tool_result(
    request: CodexRequest,
    connection: CodexConnection,
    turn: Turn | None,
    parameters: Mapping[str, Any],
) -> Mapping[str, Any]:
    _verify_tool_turn(turn, parameters)
    call = parsed(ToolCallParams, parameters)
    if call is None or call.namespace != "draive" or call.tool not in request.tools.tools:
        return _failure("Unknown tool or invalid arguments")
    tools = request.tools

    async def calling() -> MultimodalContent | _ReportedFailure:
        try:
            return await tools.call(call.tool, arguments=call.arguments)
        except Exception as exc:
            # the toolbox raises only messages meant for the model - invalid arguments, failures
            # reported by the tool itself and the type of any other failure
            if (reported := _reported_error(exc)) is not None:
                return _ReportedFailure(str(reported))
            raise

    try:
        content = await callback_result(
            calling, deadline=connection.deadline, grace=request.config.stop_grace
        )
        if isinstance(content, _ReportedFailure):
            return _failure(content.message)
        return {"success": True, "contentItems": input_parts(content, tool_output=True)}
    except CallbackExpired:
        raise CodexTimedOut() from None
    except Exception:
        return _failure("Draive tool execution failed")


@final
class _ReportedFailure(NamedTuple):
    message: str


def _reported_error(error: BaseException) -> ToolException | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ToolException):
            return current
        seen.add(id(current))
        current = current.__cause__  # context may be an unrelated, handled failure
    return None


async def _initialize(rpc: _RPC) -> None:
    request = rpc.request
    await rpc.call(
        "initialize",
        {
            "clientInfo": {"name": "draive", "title": "Draive", "version": _CLIENT_VERSION},
            "capabilities": {
                "experimentalApi": bool(request.tools.tools)
                or isinstance(request.credential, CodexChatGPTToken)
                or request.config.experimental_api
            },
        },
        Empty,
    )
    await rpc.connection.send({"method": "initialized", "params": {}})
    credential = request.credential
    if isinstance(credential, CodexApiKey):
        auth: Mapping[str, Any] = {"type": "apiKey", "apiKey": credential.value}
    else:
        auth = {
            "type": "chatgptAuthTokens",
            "accessToken": credential.access_token,
            "chatgptAccountId": credential.account_id,
        }
        if credential.plan_type is not None:
            auth = {**auth, "chatgptPlanType": credential.plan_type}
    await rpc.call("account/login/start", auth, Empty)


@final
class _Session(NamedTuple):
    mapping: Path
    record: SessionRecord | None
    tools_hash: str
    instructions_hash: str
    stamp: SessionStamp


@final
class _Thread(NamedTuple):
    identifier: str
    model: str | None
    # the instruction-only context is a snapshot stored in the initial user message
    pending: bool


def _thread_options(
    request: CodexRequest,
    native: Mapping[str, BasicValue],
    directories: Directories,
    session: _Session | None,
    saved: SessionRecord | None,
) -> Mapping[str, Any]:
    config = request.config
    options: dict[str, Any] = {
        "cwd": directories.workspace,
        "approvalPolicy": config.approval_policy,
        "sandbox": config.sandbox.mode,
    }
    if config.model is not None:
        options["model"] = config.model
    if saved is not None:
        options["threadId"] = saved.identifier
        options["excludeTurns"] = True
    else:
        options["developerInstructions"] = request.instructions
        options["ephemeral"] = session is None
        if request.tools.tools:
            options["dynamicTools"] = [
                {
                    "type": "namespace",
                    "name": "draive",
                    "description": "Application tools provided by Draive",
                    "tools": specifications(request.tools),
                }
            ]
    options.update(config.thread_options)
    options["config"] = native
    _prefer_permissions(
        options, "sandbox", profiles=(config.thread_options,), overrides=config.thread_options
    )
    return options


def _prefer_permissions(
    options: dict[str, Any],
    sandbox_key: str,
    *,
    profiles: Sequence[Mapping[str, BasicValue]],
    overrides: Mapping[str, BasicValue],
) -> None:
    # a named permissions profile cannot be combined with the sandbox derived by Draive,
    # only a sandbox which the caller asked for explicitly is kept (and rejected natively)
    if sandbox_key not in overrides and any(
        profile.get("permissions") is not None for profile in profiles
    ):
        options.pop(sandbox_key, None)


async def _start_thread(
    rpc: _RPC,
    native: Mapping[str, BasicValue],
    directories: Directories,
    session: _Session | None,
    saved: SessionRecord | None,
) -> _Thread:
    options = _thread_options(rpc.request, native, directories, session, saved)
    try:
        started = await rpc.call(
            "thread/resume" if saved else "thread/start", options, StartedThread
        )
    except _ThreadMissing:
        if saved is None or not saved.pending:
            raise
        return await _start_thread(rpc, native, directories, session, None)
    identifier = started.thread.id
    if not identifier:
        raise CodexProtocolError("Codex did not return a thread identifier")
    if saved is not None and identifier != saved.identifier:
        raise CodexProtocolError("Codex resumed an unexpected thread", thread_id=saved.identifier)
    return _Thread(
        identifier,
        started.model or None,
        pending=session is None or saved is None or saved.pending,
    )


def _turn_policy(
    sandbox: CodexSandboxing, approval_policy: str, directories: Directories
) -> Mapping[str, BasicValue]:
    if not isinstance(sandbox, CodexWorkspaceSandbox):
        return sandbox.policy()

    # the private home is writable only when no approved command can leave the sandbox - one
    # approved to run outside of it still gets this home, and would source a planted `.zshenv` or
    # `.gitconfig` from it. The temporary directory is writable regardless, shells do not run
    # anything found within it
    return sandbox.policy(
        home=directories.shell_home if approval_policy == "never" else None,
        temporary=directories.shell_temporary,
    )


async def _start_turn(
    rpc: _RPC,
    prompt: Sequence[Mapping[str, Any]],
    native: Mapping[str, BasicValue],
    directories: Directories,
    thread: _Thread,
) -> Turn:
    config = rpc.request.config
    options: dict[str, Any] = {
        "threadId": thread.identifier,
        "input": prompt,
        "sandboxPolicy": _turn_policy(config.sandbox, config.approval_policy, directories),
        "approvalPolicy": config.approval_policy,
    }
    if config.effort is not None:
        options["effort"] = config.effort
    if config.reasoning_summary is not None:
        options["summary"] = config.reasoning_summary
    if config.output_schema is not None:
        options["outputSchema"] = config.output_schema
    options.update(config.turn_options)
    guidance = (
        await _project_guidance(
            rpc.request, native, directories.workspace, deadline=rpc.connection.deadline
        )
        if thread.pending
        else ""
    )
    if guidance:
        value = options["input"]
        if not isinstance(value, Sequence) or isinstance(value, str | bytes):
            raise ValueError("Codex turn input must be a sequence of content items")
        options["input"] = ({"type": "text", "text": guidance}, *value)
    _prefer_permissions(
        options,
        "sandboxPolicy",
        profiles=(config.turn_options, config.thread_options),
        overrides=config.turn_options,
    )
    identifier = (await rpc.call("turn/start", options, StartedTurn)).turn.id
    if not identifier:
        raise CodexProtocolError("Codex did not return a turn identifier")
    turn = Turn(thread.identifier, identifier, thread.model)
    rpc.connection.begin_turn(turn)
    return turn


class _Output:
    def __init__(self, turn: Turn, *, structured: bool, secrets: Sequence[str]) -> None:
        self.turn = turn
        self._secrets = tuple(secret for secret in secrets if secret)
        self.model = turn.model  # changes when the model is rerouted, the usage follows it
        self.structured = structured
        self.streamed: dict[str, str] = {}
        self.commentary: set[str] = set()
        self.last_item: str | None = None
        self.answer: str | None = None
        self.finished = False
        self.failure: CodexFailed | None = None
        self.thread_usage: TokenUsageBreakdown | None = None
        self.context_window: int | None = None
        self._handlers: Mapping[
            str, Callable[[Mapping[str, Any]], Sequence[MultimodalContentPart | ProcessingEvent]]
        ] = {
            "item/agentMessage/delta": self._delta,
            "item/started": partial(self._item, "item/started"),
            "item/completed": partial(self._item, "item/completed"),
            "thread/tokenUsage/updated": self._usage,
            "turn/completed": self._completed,
            "warning": partial(self._warning, "warning"),
            "configWarning": partial(self._warning, "configWarning"),
            "deprecationNotice": partial(self._warning, "deprecationNotice"),
            "mcpServer/startupStatus/updated": self._mcp_server,
            "model/rerouted": self._rerouted,
        }

    def _text(self, identifier: str, content: str) -> Sequence[TextContent]:
        if not content:
            return ()
        chunk = (
            "\n\n" + content
            if self.last_item is not None and self.last_item != identifier
            else content
        )
        self.last_item = identifier
        return (TextContent.of(chunk),)

    def _delta(self, params: Mapping[str, Any]) -> Sequence[TextContent]:
        if (delta := parsed(TextDelta, params)) is None:
            raise CodexProtocolError("Invalid Codex text delta", thread_id=self.turn.thread)
        if delta.item_id in self.commentary:
            return ()  # progress narration is reported when completed, not as an answer
        self.streamed[delta.item_id] = self.streamed.get(delta.item_id, "") + delta.delta
        return self._text(delta.item_id, delta.delta)

    def _invalid_text(self) -> CodexProtocolError:
        return CodexProtocolError("Invalid Codex text item", thread_id=self.turn.thread)

    def _completed_text(self, item: AgentMessage) -> Sequence[TextContent]:
        identifier, content = item.id, item.text
        preview = self.streamed.get(identifier, "")
        if not content.startswith(preview):
            raise CodexProtocolError(
                "Codex completed text differs from streamed text", thread_id=self.turn.thread
            )
        self.streamed[identifier] = content
        self.answer = content
        return self._text(identifier, content[len(preview) :])

    def _message(
        self, item: AgentMessage, *, completed: bool
    ) -> Sequence[TextContent | ProcessingEvent]:
        if item.phase != "commentary":
            return self._completed_text(item) if completed else ()
        identifier = item.id
        self.commentary.add(identifier)
        if not completed:
            return ()
        return (
            ProcessingEvent.of(
                "codex.commentary",
                meta={"identifier": identifier, "text": item.text},
            ),
        )

    def _unlisted(
        self, item: OtherItem, *, completed: bool
    ) -> Sequence[MultimodalContentPart | ProcessingEvent]:
        # an item which is not known, or a known one which does not match its shape
        match item.type:
            case "agentMessage":
                if completed:
                    raise self._invalid_text()
                return ()

            case "reasoning":
                return ()

            case _:
                return (
                    ProcessingEvent.of(
                        "codex.item_completed" if completed else "codex.item_started",
                        meta={
                            "tool": item.type,
                            "identifier": str(item.id),
                            "status": item.status or "",
                            "failed": item.status in ("failed", "declined"),
                        },
                    ),
                )

    def _item(
        self, method: str, params: Mapping[str, Any]
    ) -> Sequence[MultimodalContentPart | ProcessingEvent]:
        if (notification := parsed(ItemNotification, params)) is None:
            raise CodexProtocolError("Invalid Codex item")
        item = notification.item
        completed = method == "item/completed"
        match item:
            case AgentMessage():
                return self._message(item, completed=completed)

            case Reasoning():
                summary = "\n\n".join(part for part in item.summary or () if part)
                if not completed or not summary:
                    return ()
                return (
                    ProcessingEvent.of(
                        "codex.reasoning", summary, meta={"identifier": str(item.id)}
                    ),
                )

            case UserMessage():
                return ()

            case OtherItem():
                return self._unlisted(item, completed=completed)

            case _:
                return (tool_result(item) if completed else tool_use(item),)

    def _structured(self) -> ArtifactContent:
        if self.answer is None:
            raise CodexProtocolError(
                "Codex ended without a final message for the structured output",
                thread_id=self.turn.thread,
            )
        try:
            value = strict_loads_object(self.answer)
        except ValueError:
            raise CodexProtocolError(
                "Codex final message is not valid JSON", thread_id=self.turn.thread
            ) from None
        if value is None:
            raise CodexProtocolError(
                "Codex final message is not a JSON object", thread_id=self.turn.thread
            )
        return ArtifactContent.of(value, category=_STRUCTURED_OUTPUT_CATEGORY)

    def _failure(self, status: str | None, error: ErrorBody | None) -> CodexFailed | None:
        match status:
            case "completed":
                return None

            case "failed":
                return errored(
                    error,
                    self.turn.thread,
                    reason="Codex turn ended with status failed",
                )

            case "interrupted":
                return CodexErrored.of(
                    "interrupted",
                    None,
                    reason="Codex turn ended with status interrupted",
                    thread_id=self.turn.thread,
                )

            case _:
                return CodexFailed(
                    "Codex turn ended with status unknown", thread_id=self.turn.thread
                )

    def _completed(
        self, params: Mapping[str, Any]
    ) -> Sequence[MultimodalContentPart | ProcessingEvent]:
        if (completion := parsed(CompletedTurn, params)) is None:
            raise CodexProtocolError("Invalid Codex completed turn")
        result = completion.turn
        if result.id != self.turn.turn:
            raise CodexProtocolError(
                "Codex completed an unexpected turn", thread_id=self.turn.thread
            )
        self.finished = True
        self.failure = self._failure(result.status, result.error)
        if self.failure is not None:
            return ()  # only a completed turn has a result
        meta: dict[str, BasicValue] = {
            "thread": self.turn.thread,
            "turn": self.turn.turn,
            "status": str(result.status),
        }
        if result.duration_ms is not None:
            meta["duration_ms"] = result.duration_ms
        # the totals are cumulative for the thread, earlier turns of a resumed one included
        if (totals := self.thread_usage) is not None:
            for name, value in (
                ("thread_input_tokens", totals.input_tokens),
                ("thread_cached_input_tokens", totals.cached_input_tokens),
                ("thread_cache_write_input_tokens", totals.cache_write_input_tokens),
                ("thread_output_tokens", totals.output_tokens),
                ("thread_reasoning_output_tokens", totals.reasoning_output_tokens),
                ("thread_total_tokens", totals.total_tokens),
            ):
                if value is not None:
                    meta[name] = value
        if self.context_window is not None:
            meta["model_context_window"] = self.context_window
        summary = ProcessingEvent.of("codex.result", meta=meta)
        if self.structured:
            return (self._structured(), summary)
        return (summary,)

    def _usage(self, params: Mapping[str, Any]) -> Sequence[ProcessingEvent]:
        if (notification := parsed(TokenUsageNotification, params)) is None:
            raise CodexProtocolError("Invalid Codex token usage")
        usage = notification.token_usage
        self.thread_usage = usage.total
        self.context_window = usage.model_context_window
        last = usage.last
        # by the native names, which the aliases of the fields hold
        counts: Mapping[str, BasicValue] = {
            name: value for name, value in last.to_mapping().items() if value is not None
        }
        ctx.record_info(attributes={f"codex.usage.{key}": value for key, value in counts.items()})
        record_usage_metrics(
            provider="codex",
            model=self.model or "unknown",
            input_tokens=last.input_tokens,
            cached_input_tokens=last.cached_input_tokens,
            cache_write_input_tokens=last.cache_write_input_tokens,
            output_tokens=last.output_tokens,
            reasoning_output_tokens=last.reasoning_output_tokens,
        )
        return (ProcessingEvent.of("codex.usage", meta=counts),)

    def _malformed(self, method: str) -> Sequence[ProcessingEvent]:
        ctx.log_debug(f"Ignored a malformed Codex {method} notification")
        return ()

    def _warning(self, method: str, params: Mapping[str, Any]) -> Sequence[ProcessingEvent]:
        message: str
        extras: Sequence[tuple[str, str | None]] = ()
        match method:
            case "warning":
                if (warning := parsed(WarningNotice, params)) is None:
                    return self._malformed(method)
                message = warning.message

            case "configWarning":
                if (config := parsed(ConfigWarning, params)) is None:
                    return self._malformed(method)
                message, extras = (
                    config.summary,
                    (("details", config.details), ("path", config.path)),
                )

            case _:
                if (deprecation := parsed(DeprecationNotice, params)) is None:
                    return self._malformed(method)
                message, extras = deprecation.summary, (("details", deprecation.details),)
        if message in STAGED_NOTICES:
            ctx.log_debug(f"Codex {method}: {message}")
            return ()
        meta: dict[str, BasicValue] = {"source": method, "message": message}
        for key, value in extras:
            if value is not None:
                meta[key] = value
        ctx.log_warning(f"Codex {method}: {message}")
        return (ProcessingEvent.of("codex.warning", meta=meta),)

    def _mcp_server(self, params: Mapping[str, Any]) -> Sequence[ProcessingEvent]:
        if (status := parsed(McpStatus, params)) is None:
            return self._malformed("mcpServer/startupStatus/updated")
        if status.status != "failed":
            return ()
        meta: dict[str, BasicValue] = {"name": status.name, "status": "failed"}
        for key, native in (("error", status.error), ("failure_reason", status.failure_reason)):
            if native is not None:
                # the texts come from the server and can echo what it was given
                meta[key] = _redacted(native, self._secrets)
        ctx.log_warning(f"Codex MCP server {status.name} failed to start")
        return (ProcessingEvent.of("codex.mcp_server", meta=meta),)

    def _rerouted(self, params: Mapping[str, Any]) -> Sequence[ProcessingEvent]:
        if (rerouted := parsed(ModelRerouted, params)) is None:
            return self._malformed("model/rerouted")
        if not rerouted.to_model:
            return ()
        self.model = rerouted.to_model  # the usage of the model which is used now
        return (
            ProcessingEvent.of(
                "codex.model_rerouted",
                meta={
                    "to_model": rerouted.to_model,
                    "from_model": rerouted.from_model,
                    "reason": rerouted.reason,
                },
            ),
        )

    def step(
        self, notification: RpcNotification
    ) -> Sequence[MultimodalContentPart | ProcessingEvent]:
        method = notification.method
        params = notification.params
        if (scope := parsed(NotificationScope, params)) is None:
            if method in ("error", "turn/completed"):
                # these end the turn, ignoring one would leave it running
                raise CodexProtocolError(
                    f"Invalid Codex {method} notification", thread_id=self.turn.thread
                )
            return self._malformed(method)
        if not applies(scope, self.turn.thread, self.turn.turn):
            return ()
        if method == "error":
            # never ignored, it ends the turn: what does not match is reported without details
            failure = parsed(ErrorNotification, params)
            if failure is None or not failure.will_retry:
                raise errored(
                    failure.error if failure is not None else None,
                    self.turn.thread,
                    reason="Codex reported a terminal execution error",
                )
            return ()
        if method == "account/login/completed":
            login = parsed(LoginCompleted, params)
            if login is not None and not login.success:
                raise CodexUnavailable("Codex authentication failed")
            return ()
        handling = self._handlers.get(method)
        return handling(params) if handling is not None else ()


def _secrets(request: CodexRequest) -> Sequence[str]:
    credential = request.credential
    if isinstance(credential, CodexApiKey):
        return (credential.value,)
    return (credential.access_token,)


def _instructions_hash(request: CodexRequest) -> str:
    return sha256(request.instructions.encode()).hexdigest()


def _tools_hash(request: CodexRequest) -> str:
    schemas = request.config.thread_options.get("dynamicTools", specifications(request.tools))
    return sha256(json.dumps(schemas, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


async def _project_guidance(
    request: CodexRequest,
    native: Mapping[str, BasicValue],
    directory: str,
    *,
    deadline: Deadline,
) -> str:
    if not isinstance(request.config.project, CodexProjectInstructions):
        return ""
    try:
        return await within(
            project_instructions(directory, native, managed=request.config.directory is None),
            deadline=deadline,
            what="Codex timed out reading project files",
        )
    except OSError:
        raise CodexUnavailable("Unable to read Codex project instructions") from None


def _redacted(text: str, secrets: Sequence[str]) -> str:
    # secrets can overlap or contain one another, the spans are merged before anything is replaced
    spans: list[tuple[int, int]] = []
    for secret in secrets:
        start = text.find(secret)
        while start >= 0:
            spans.append((start, start + len(secret)))
            start = text.find(secret, start + 1)
    if not spans:
        return text
    spans.sort()
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:  # overlapping or adjacent
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    result: list[str] = []
    position = 0
    for start, end in merged:
        result.append(text[position:start])
        result.append("***")
        position = end
    result.append(text[position:])
    return "".join(result)


def _options(config: CodexConfig) -> CodexNativeOptions:
    native = config.native_options()
    if config.directory is not None:
        return native
    # a managed workspace is a project of its own, Codex must not search the directories above
    # it, which can belong to a host repository, for instructions and settings - the caller
    # cannot change that, neither in the staged settings nor in the thread overrides
    return CodexNativeOptions(
        settings={**native.settings, "project_root_markers": []}, secrets=native.secrets
    )


def _managed_policy(
    policy: BasicValue | None, directories: Directories, marker: SubprocessMarker
) -> BasicValue:
    # the temporary directory and the home reach every command through the policy, which
    # survives inherit "none" - the temporary directory of commands is not the one of the
    # app-server, which they must not write. Codex derives its automatic temporary root from the
    # environment of the app-server, so the policy of Draive always excludes it and grants the
    # directory of commands explicitly. zsh
    # writes heredocs to files under TMPPREFIX (/tmp/zsh by default, not writable), it points into
    # the temporary directory of commands unless the caller chose it, which is not a managed
    # variable
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise ValueError("Codex shell_environment_policy must be a table")
    variables = policy.get("set", {})
    if not isinstance(variables, Mapping):
        raise ValueError("Codex shell_environment_policy.set must be a table")
    # the marker of the process of the run reaches the commands the same way, its entries are
    # empty where the process is not marked by its environment
    reserved = ("TMPDIR", "HOME", *marker.environment)
    for name in reserved:
        if name in variables:
            raise ValueError(f"Codex shell_environment_policy.set.{name} is managed by Draive")
    return {
        **_with_managed_names(_without_secrets(policy), ("TMPPREFIX", *reserved)),
        "set": {
            "TMPPREFIX": str(Path(directories.shell_temporary) / "zsh"),
            **variables,
            **marker.environment,
            "TMPDIR": directories.shell_temporary,
            "HOME": directories.shell_home,
        },
    }


def _with_managed_names(
    policy: Mapping[str, BasicValue], names: Sequence[str]
) -> Mapping[str, BasicValue]:
    # Codex applies the include lists after "set", so a caller allowlist would remove the managed
    # variables again. An empty list is no filter for Codex and must stay one, as are exclusions
    result = dict(policy)
    included = policy.get("include_only")
    if included is not None:
        if not isinstance(included, Sequence) or isinstance(included, str):
            raise ValueError("Codex shell_environment_policy.include_only must be an array")
        if included:
            result["include_only"] = [*included, *(name for name in names if name not in included)]
    filters = policy.get("filters")
    if isinstance(filters, Mapping) and "include" in filters.values():
        # names of the caller which differ in case only are rejected by Codex as duplicates
        lowered = {name.lower() for name in names}
        result["filters"] = {
            **{key: value for key, value in filters.items() if key.lower() not in lowered},
            **dict.fromkeys(names, "include"),
        }
    return result


def _without_secrets(policy: Mapping[str, BasicValue]) -> Mapping[str, BasicValue]:
    # commands never inherit the secrets passed to the app-server, whatever the inheritance of
    # the caller is: the variables are excluded next to the exclusions of the caller, in the form
    # of the table - Codex does not accept the legacy arrays and the filters in one table
    pattern = f"{MCP_TOKEN_PREFIX}*"
    filters = policy.get("filters")
    if filters is not None:
        if not isinstance(filters, Mapping):
            raise ValueError("Codex shell_environment_policy.filters must be a table")
        # the pattern of the caller can differ in case only, which Codex rejects as a duplicate
        kept = {key: value for key, value in filters.items() if key.lower() != pattern.lower()}
        return {**policy, "filters": {**kept, pattern: "exclude"}}
    excluded = policy.get("exclude", [])
    if not isinstance(excluded, Sequence) or isinstance(excluded, str):
        raise ValueError("Codex shell_environment_policy.exclude must be an array")
    kept_patterns = [
        item for item in excluded if not (isinstance(item, str) and item.lower() == pattern.lower())
    ]
    return {**policy, "exclude": [*kept_patterns, pattern]}


async def _storage[Result](awaitable: Awaitable[Result]) -> Result:
    try:
        return await awaitable
    except TimeoutError:  # an OSError as well, it has to be told apart first
        raise CodexTimedOut("Codex timed out accessing session storage") from None
    except OSError, UnicodeError:
        raise CodexUnavailable("Unable to access Codex session storage") from None


async def _staged(
    request: CodexRequest,
    native: Mapping[str, BasicValue],
    directories: Directories,
    deadline: Deadline,
) -> tuple[Mapping[str, BasicValue], Mapping[str, str]]:
    config = request.config
    trust: BasicValue = {
        "trust_level": "trusted" if isinstance(config.project, CodexTrustedProject) else "untrusted"
    }
    settings: dict[str, BasicValue] = {
        "projects": dict.fromkeys(
            {
                directories.workspace,
                await within(
                    project_root(directories.workspace, native, managed=config.directory is None),
                    deadline=deadline,
                    what="Codex timed out reading project files",
                ),
            },
            trust,
        )
    }
    settings.update(native)
    files: dict[str, str] = {}
    if "model_catalog_json" not in native:
        features = native.get("features")
        catalog = await bundled_catalog(
            binary=request.binary,
            directories=directories,
            environment=config.environment,
            deadline=deadline,
            max_output_bytes=config.max_output_bytes,
        )
        files[CATALOG_FILE] = json.dumps(
            minimal_catalog(
                catalog,
                # file patching ships with the shell opt-in
                patching=isinstance(features, Mapping) and features.get("shell_tool") is True,
            )
        )
        settings["model_catalog_json"] = str(Path(directories.config) / CATALOG_FILE)
    return settings, files


@final
class _Prepared(NamedTuple):
    directories: Directories
    native: Mapping[str, BasicValue]
    session: _Session | None
    settings: Mapping[str, BasicValue]
    files: Mapping[str, str]
    secrets: Mapping[str, str]
    marker: SubprocessMarker


async def _prepare(
    request: CodexRequest, root: Path, mapping: Path | None, deadline: Deadline
) -> _Prepared:
    try:
        directories = await within(
            asyncio.to_thread(Directories.prepare, root, request.config.directory),
            deadline=deadline,
            what="Codex timed out preparing its workspace",
        )
    except OSError:
        raise CodexUnavailable("Unable to prepare Codex workspace") from None
    session: _Session | None = None
    if mapping is not None and request.session is not None:
        tools_hash, instructions_hash = _tools_hash(request), _instructions_hash(request)
        record = await _storage(
            read_session(
                mapping,
                tools_hash=tools_hash,
                instructions_hash=instructions_hash,
                deadline=deadline,
            )
        )
        stamp = SessionStamp.started(
            request.session.agent_uri,
            request.session.thread,
            record.stamp if record is not None else None,
        )
        session = _Session(mapping, record, tools_hash, instructions_hash, stamp)
    options, secrets = _options(request.config)
    marker = SubprocessMarker.fresh()
    # the thread overrides carry the policy as well, the one which is staged must be the same
    native = {
        **options,
        "shell_environment_policy": _managed_policy(
            options.get("shell_environment_policy"), directories, marker
        ),
    }
    settings, files = await _staged(request, native, directories, deadline)
    return _Prepared(directories, native, session, settings, files, secrets, marker)


async def _converse(
    request: CodexRequest,
    connection: CodexConnection,
    prepared: _Prepared,
    prompt: Sequence[Mapping[str, Any]],
) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    session = prepared.session
    rpc = _RPC(connection, request)
    thread_id: str | None = None
    try:
        await _initialize(rpc)
        thread = await _start_thread(
            rpc,
            prepared.native,
            prepared.directories,
            session,
            session.record if session is not None else None,
        )
        thread_id = thread.identifier
        if session is not None:
            await _storage(
                save_session(
                    session.mapping,
                    thread.identifier,
                    tools_hash=session.tools_hash,
                    instructions_hash=session.instructions_hash,
                    pending=thread.pending,
                    stamp=session.stamp,
                    deadline=connection.deadline,
                )
            )
        turn = await _start_turn(rpc, prompt, prepared.native, prepared.directories, thread)
        output = _Output(
            turn,
            structured=request.config.output_schema is not None,
            secrets=(*_secrets(request), *prepared.secrets.values()),
        )
        if session is not None:
            await _storage(
                save_session(
                    session.mapping,
                    thread.identifier,
                    tools_hash=session.tools_hash,
                    instructions_hash=session.instructions_hash,
                    stamp=session.stamp,
                    deadline=connection.deadline,
                )
            )
        yield ProcessingEvent.of("codex.started", meta={"thread": thread.identifier})
        while not output.finished:
            for chunk in output.step(await rpc.next(turn)):
                yield chunk
        if output.failure is not None:
            raise output.failure
    except CodexFailed as exc:
        if exc.thread_id is None:
            exc.thread_id = thread_id
        raise


async def run(request: CodexRequest, /) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    # an explicit turn input replaces the prompt entirely
    prompt = () if "input" in request.config.turn_options else input_parts(request.content)
    deadline = Deadline.after(request.config.timeout)
    async with _workspace(request, deadline) as (root, mapping):
        prepared = await _prepare(request, root, mapping, deadline)
        config = request.config
        async with connect(
            binary=request.binary,
            directories=prepared.directories,
            settings=prepared.settings,
            environment={**config.environment, **prepared.secrets},
            stop_grace=config.stop_grace,
            max_output_bytes=config.max_output_bytes,
            deadline=deadline,
            files=prepared.files,
            secrets=(*_secrets(request), *prepared.secrets.values()),
            marker=prepared.marker,
        ) as connection:
            conversation = _converse(request, connection, prepared, prompt)
            try:
                async for chunk in conversation:
                    yield chunk
            finally:
                await conversation.aclose()
