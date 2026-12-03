import asyncio
import json
import os
import tempfile
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any, Final, NamedTuple, cast, final
from uuid import uuid4

from haiway import BasicValue, ctx

from draive.codex._callbacks import CallbackExpired, callback_result
from draive.codex._catalog import CATALOG_FILE, minimal_catalog
from draive.codex._cleanup import remove_tree
from draive.codex._completion import completed
from draive.codex.config import (
    CodexConfig,
    CodexProjectInstructions,
    CodexSandboxing,
    CodexTrustedProject,
    CodexWorkspaceSandbox,
)
from draive.codex.credentials import CodexApiKey, CodexChatGPTToken
from draive.codex.instructions import project_instructions, project_root
from draive.codex.process import RUN_MARKER_VARIABLE, CodexConnection, bundled_catalog, connect
from draive.codex.sessions import (
    bounded_mkdir,
    pending_session,
    read_session,
    save_session,
    session_lock,
)
from draive.codex.tools import input_parts, specifications
from draive.codex.types import (
    CodexFailed,
    CodexProtocolError,
    CodexRequest,
    CodexTimedOut,
    CodexUnavailable,
)
from draive.models import record_usage_metrics
from draive.multimodal import MultimodalContent, MultimodalContentPart, TextContent
from draive.tools import ToolArgumentsException
from draive.utils import ProcessingEvent

_INVALID_PARAMS: Final[int] = -32600


@asynccontextmanager
async def _workspace(
    request: CodexRequest, deadline: float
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
                await bounded_mkdir(base / "runs", deadline=deadline)
                root = base / "runs" / identifier
                await bounded_mkdir(root, deadline=deadline)
            except TimeoutError:
                raise CodexTimedOut("Codex timed out preparing its session lock") from None
            except OSError:
                raise CodexUnavailable("Unable to prepare Codex session storage") from None
            yield root, mapping
        return
    try:
        root = Path(tempfile.mkdtemp(prefix="draive-codex-"))
    except OSError:
        raise CodexUnavailable("Unable to prepare Codex workspace") from None
    try:
        yield root, None
    finally:
        if not await completed(asyncio.create_task(asyncio.to_thread(remove_tree, root))):
            ctx.log_warning("Unable to fully remove the Codex workspace")


def _private(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    path.chmod(0o700)  # reused directories stay private as well


def _directories(root: Path, configured: str | None) -> tuple[str, str, str, str, str, str]:
    # the commands get a home and a temporary directory of their own - the app-server runs outside
    # of the sandbox and reads files of its home (git configuration, shell startup files) and of
    # its temporary directory, commands must not write them
    home, config, temporary, shell_home, shell_temporary = (
        root / name for name in ("home", "codex", "tmp", "shell-home", "shell-tmp")
    )
    # nothing of a previous run may be found in the temporary directories
    for path in (temporary, shell_temporary):
        if os.path.lexists(path) and not remove_tree(path):
            raise OSError("Unable to clear the Codex temporary directory")
    for path in (home, config, temporary, shell_home, shell_temporary):
        _private(path)
    if configured is None:
        directory = root / "workspace"
        directory.mkdir(mode=0o700, exist_ok=True)
    else:
        directory = Path(configured).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError("The Codex working directory does not exist")
    return (
        str(directory),
        str(home),
        str(config),
        str(temporary),
        str(shell_home),
        str(shell_temporary),
    )


class _ThreadMissing(CodexUnavailable):
    pass


_TOOL_ITEMS: Final[frozenset[str]] = frozenset(
    (
        "commandExecution",
        "fileChange",
        "mcpToolCall",
        "collabAgentToolCall",
        "webSearch",
        "imageView",
        "imageGeneration",
    )
)
_CLIENT_VERSION: Final[str] = version("draive")


def _default_reply(method: str) -> Mapping[str, Any] | None:
    match method:
        case "item/commandExecution/requestApproval" | "item/fileChange/requestApproval":
            return {"decision": "decline"}

        case "item/permissions/requestApproval":
            return {"permissions": {}, "scope": "turn"}

        case "item/tool/requestUserInput":
            return {"answers": {}}

        case "mcpServer/elicitation/request":
            return {"action": "cancel"}

        case _:
            return None


class _RPC:
    def __init__(self, connection: CodexConnection, request: CodexRequest) -> None:
        self.connection = connection
        self.request = request
        self.notifications: deque[Mapping[str, Any]] = deque()
        self.events: deque[ProcessingEvent] = deque()
        self.sequence = 0
        self.thread_id: str | None = None
        self.turn_id: str | None = None
        self.model: str | None = None

    async def call(self, method: str, parameters: Mapping[str, Any]) -> Mapping[str, Any]:
        self.sequence += 1
        identifier = self.sequence
        await self.connection.send({"id": identifier, "method": method, "params": parameters})
        while True:
            message = await self.connection.receive()
            if "method" in message:
                if "id" in message:
                    await self.handle(message)
                else:
                    self.notifications.append(message)
                continue
            if message.get("id") != identifier:
                raise CodexProtocolError(
                    "Unexpected Codex response identifier", thread_id=self.thread_id
                )
            if "error" in message:
                error = _object(message["error"], "error")
                if (
                    method == "thread/resume"
                    and error.get("code") == _INVALID_PARAMS
                    and str(error.get("message", "")).startswith("no rollout found for thread id ")
                ):
                    raise _ThreadMissing("Codex has no persisted state for this thread")
                # Provider messages can contain echoed requests or credentials.
                if method in ("initialize", "account/login/start", "thread/start", "thread/resume"):
                    raise CodexUnavailable(
                        f"Codex rejected {method}; check credentials and configuration"
                    )
                raise CodexFailed(f"Codex rejected {method}", thread_id=self.thread_id)
            return _object(message.get("result"), "response result")

    async def next(self) -> Mapping[str, Any]:
        while True:
            message = (
                self.notifications.popleft()
                if self.notifications
                else await self.connection.receive()
            )
            if "id" in message:
                if "method" not in message:
                    raise CodexProtocolError("Unexpected Codex response", thread_id=self.thread_id)
                await self.handle(message)
            else:
                return message

    async def handle(self, message: Mapping[str, Any]) -> None:
        method = message.get("method")
        parameters = _object(message.get("params", {}), "server request parameters")
        identifier = message["id"]
        if not isinstance(method, str) or not isinstance(identifier, str | int):
            raise CodexProtocolError("Invalid Codex server request")
        result: Mapping[str, Any] | None = None
        if method == "item/tool/call":
            result = await self.tool(parameters)
        elif self.request.handling is not None:
            handling = self.request.handling
            try:
                result = await callback_result(
                    lambda: handling(method, parameters),
                    deadline=self.connection.deadline,
                    grace=self.request.config.stop_grace,
                )
            except CallbackExpired:
                raise CodexTimedOut(thread_id=self.thread_id) from None
            except Exception:
                raise CodexFailed(
                    "Codex server request handler failed", thread_id=self.thread_id
                ) from None
        if result is None:
            result = _default_reply(method)
        if result is None:
            await self.connection.send(
                {
                    "id": identifier,
                    "error": {"code": -32601, "message": "Unsupported client request"},
                }
            )
            return
        await self.connection.send({"id": identifier, "result": result})

    async def tool(self, parameters: Mapping[str, Any]) -> Mapping[str, Any]:
        # both identifiers are required by the protocol, a missing one is a mismatch
        if self.thread_id is None or parameters.get("threadId") != self.thread_id:
            raise CodexProtocolError(
                "Tool request for an unexpected thread", thread_id=self.thread_id
            )
        if self.turn_id is None or parameters.get("turnId") != self.turn_id:
            raise CodexProtocolError(
                "Tool request for an unexpected turn", thread_id=self.thread_id
            )
        name, arguments = parameters.get("tool"), parameters.get("arguments")
        if (
            parameters.get("namespace") != "draive"
            or not isinstance(name, str)
            or name not in self.request.tools.tools
            or not isinstance(arguments, dict)
        ):
            return {
                "success": False,
                "contentItems": [
                    {"type": "inputText", "text": "Unknown tool or invalid arguments"}
                ],
            }
        meta: dict[str, BasicValue] = {
            "tool": name,
            "identifier": str(parameters.get("callId", "")),
        }
        self.events.append(
            ProcessingEvent.of(
                "codex.tool_use", meta={**meta, "status": "inProgress", "failed": False}
            )
        )
        tools = self.request.tools

        async def calling() -> MultimodalContent | _RejectedArguments:
            try:
                return await tools.call(name, arguments=_object(arguments, "tool arguments"))
            except Exception as exc:
                # argument errors describe only the invalid argument, letting the model retry
                if (rejected := _arguments_error(exc)) is not None:
                    return _RejectedArguments(str(rejected))
                raise

        try:
            content = await callback_result(
                calling,
                deadline=self.connection.deadline,
                grace=self.request.config.stop_grace,
            )
            if isinstance(content, _RejectedArguments):
                result = {
                    "success": False,
                    "contentItems": [{"type": "inputText", "text": content.message}],
                }
            else:
                result = {"success": True, "contentItems": input_parts(content, tool_output=True)}
        except CallbackExpired:
            raise CodexTimedOut(thread_id=self.thread_id) from None
        except Exception:
            result = {
                "success": False,
                "contentItems": [{"type": "inputText", "text": "Draive tool execution failed"}],
            }
        failed = not result["success"]
        self.events.append(
            ProcessingEvent.of(
                "codex.tool_result",
                meta={**meta, "status": "failed" if failed else "completed", "failed": failed},
            )
        )
        return result


@final
class _RejectedArguments(NamedTuple):
    message: str


def _arguments_error(error: BaseException) -> ToolArgumentsException | None:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ToolArgumentsException):
            return current
        seen.add(id(current))
        current = current.__cause__  # context may be an unrelated, handled failure
    return None


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise CodexProtocolError(f"Invalid Codex {label}")
    return cast(Mapping[str, Any], value)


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
    await rpc.call("account/login/start", auth)


def _thread_options(
    request: CodexRequest, directory: str, saved: str | None, mapping: Path | None
) -> Mapping[str, Any]:
    config = request.config
    options: dict[str, Any] = {
        "cwd": directory,
        "approvalPolicy": config.approval_policy,
        "sandbox": config.sandbox.mode,
    }
    if config.model is not None:
        options["model"] = config.model
    if saved is not None:
        if "developerInstructions" in config.thread_options:
            raise ValueError(
                "Codex developer instructions are fixed per native thread; "
                "start a new Draive thread"
            )
        options["threadId"] = saved
        options["excludeTurns"] = True
    else:
        options["developerInstructions"] = request.instructions
        options["ephemeral"] = mapping is None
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
    options["config"] = _options(config)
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


async def _start_thread(rpc: _RPC, directory: str, saved: str | None, mapping: Path | None) -> str:
    options = _thread_options(rpc.request, directory, saved, mapping)
    try:
        started = await rpc.call("thread/resume" if saved else "thread/start", options)
    except _ThreadMissing:
        if mapping is None or not await _storage(
            pending_session(mapping, deadline=rpc.connection.deadline)
        ):
            raise
        return await _start_thread(rpc, directory, None, mapping)
    identifier = _object(started.get("thread"), "thread").get("id")
    if not isinstance(identifier, str) or not identifier:
        raise CodexProtocolError("Codex did not return a thread identifier")
    model = started.get("model")
    rpc.model = model if isinstance(model, str) and model else None
    if saved is not None and identifier != saved:
        raise CodexProtocolError("Codex resumed an unexpected thread", thread_id=saved)
    rpc.thread_id = identifier
    if mapping is not None:
        deadline = rpc.connection.deadline
        await _storage(
            save_session(
                mapping,
                identifier,
                tools_hash=_tools_hash(rpc.request),
                instructions_hash=_instructions_hash(rpc.request),
                pending=saved is None
                or await _storage(pending_session(mapping, deadline=deadline)),
                deadline=deadline,
            )
        )
    return identifier


def _turn_policy(
    sandbox: CodexSandboxing, approval_policy: str, shell_home: str, shell_temporary: str
) -> Mapping[str, BasicValue]:
    if not isinstance(sandbox, CodexWorkspaceSandbox):
        return sandbox.policy()

    # the private home is writable only when no approved command can leave the sandbox - one
    # approved to run outside of it still gets this home, and would source a planted `.zshenv` or
    # `.gitconfig` from it. The temporary directory is writable regardless, shells do not run
    # anything found within it
    return sandbox.policy(
        home=shell_home if approval_policy == "never" else None,
        temporary=shell_temporary,
    )


async def _start_turn(
    rpc: _RPC,
    prompt: Sequence[Mapping[str, Any]],
    directory: str,
    shell_home: str,
    shell_temporary: str,
    mapping: Path | None,
) -> str:
    config = rpc.request.config
    options: dict[str, Any] = {
        "threadId": rpc.thread_id,
        "input": prompt,
        "sandboxPolicy": _turn_policy(
            config.sandbox, config.approval_policy, shell_home, shell_temporary
        ),
        "approvalPolicy": config.approval_policy,
    }
    if config.effort is not None:
        options["effort"] = config.effort
    options.update(config.turn_options)
    guidance = await _project_guidance(
        rpc.request, directory, mapping, deadline=rpc.connection.deadline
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
    turn = _object((await rpc.call("turn/start", options)).get("turn"), "turn")
    identifier = turn.get("id")
    if not isinstance(identifier, str) or not identifier:
        raise CodexProtocolError("Codex did not return a turn identifier", thread_id=rpc.thread_id)
    if rpc.thread_id is None:
        raise CodexProtocolError("Codex turn started without a thread")
    rpc.turn_id = identifier
    rpc.connection.begin_turn(rpc.thread_id, identifier)
    return identifier


class _Output:
    def __init__(self, thread: str, turn: str, model: str | None) -> None:
        self.thread = thread
        self.turn = turn
        self.model = model
        self.streamed: dict[str, str] = {}
        self.commentary: set[str] = set()
        self.last_item: str | None = None
        self.finished = False
        self.failure: str | None = None

    def _text(self, identifier: str, text: str) -> Sequence[TextContent]:
        if not text:
            return ()
        content = (
            "\n\n" + text if self.last_item is not None and self.last_item != identifier else text
        )
        self.last_item = identifier
        return (TextContent.of(content),)

    def _delta(self, params: Mapping[str, Any]) -> Sequence[TextContent]:
        identifier, delta = params.get("itemId"), params.get("delta")
        if not isinstance(identifier, str) or not isinstance(delta, str):
            raise CodexProtocolError("Invalid Codex text delta", thread_id=self.thread)
        if identifier in self.commentary:
            return ()  # progress narration is reported when completed, not as an answer
        self.streamed[identifier] = self.streamed.get(identifier, "") + delta
        return self._text(identifier, delta)

    def _completed_text(self, item: Mapping[str, Any]) -> Sequence[TextContent]:
        identifier, text = item.get("id"), item.get("text")
        if not isinstance(identifier, str) or not isinstance(text, str):
            raise CodexProtocolError("Invalid Codex text item", thread_id=self.thread)
        preview = self.streamed.get(identifier, "")
        if not text.startswith(preview):
            raise CodexProtocolError(
                "Codex completed text differs from streamed text", thread_id=self.thread
            )
        self.streamed[identifier] = text
        return self._text(identifier, text[len(preview) :])

    def _item(
        self, method: str, params: Mapping[str, Any]
    ) -> Sequence[MultimodalContentPart | ProcessingEvent]:
        item = _object(params.get("item"), "item")
        kind = item.get("type")
        if kind == "agentMessage" and item.get("phase") == "commentary":
            identifier = item.get("id")
            if not isinstance(identifier, str):
                raise CodexProtocolError("Invalid Codex text item", thread_id=self.thread)
            self.commentary.add(identifier)
            if method != "item/completed":
                return ()
            return (
                ProcessingEvent.of(
                    "codex.commentary",
                    meta={"identifier": identifier, "text": str(item.get("text", ""))},
                ),
            )
        if kind == "agentMessage" and method == "item/completed":
            return self._completed_text(item)
        if kind in ("agentMessage", "userMessage", "reasoning", "dynamicToolCall"):
            return ()
        if kind in _TOOL_ITEMS:
            name = "codex.tool_use" if method == "item/started" else "codex.tool_result"
        else:
            name = "codex.item_started" if method == "item/started" else "codex.item_completed"
        return (
            ProcessingEvent.of(
                name,
                meta={
                    "tool": str(kind),
                    "identifier": str(item.get("id")),
                    "status": str(item.get("status", "")),
                    "failed": item.get("status") in ("failed", "declined"),
                },
            ),
        )

    def _completed(self, params: Mapping[str, Any]) -> Sequence[ProcessingEvent]:
        result = _object(params.get("turn"), "completed turn")
        if result.get("id") != self.turn:
            raise CodexProtocolError("Codex completed an unexpected turn", thread_id=self.thread)
        status = result.get("status")
        self.finished = True
        if status != "completed":
            reason = status if status in ("failed", "interrupted") else "unknown"
            self.failure = f"Codex turn ended with status {reason}"
        return (
            ProcessingEvent.of(
                "codex.result",
                meta={"thread": self.thread, "turn": self.turn, "status": str(status)},
            ),
        )

    def step(
        self, notification: Mapping[str, Any]
    ) -> Sequence[MultimodalContentPart | ProcessingEvent]:
        method = notification.get("method")
        params = _object(notification.get("params", {}), "notification parameters")
        if (
            params.get("threadId", self.thread) != self.thread
            or params.get("turnId", self.turn) != self.turn
        ):
            return ()
        if method == "item/agentMessage/delta":
            return self._delta(params)
        if method in ("item/started", "item/completed"):
            return self._item(method, params)
        if method == "thread/tokenUsage/updated":
            return _usage(params, model=self.model)
        if method == "turn/completed":
            return self._completed(params)
        if method == "error" and not params.get("willRetry", False):
            raise CodexFailed("Codex reported a terminal execution error", thread_id=self.thread)
        if method == "account/login/completed" and params.get("success") is False:
            raise CodexUnavailable("Codex authentication failed")
        return ()


def _usage(params: Mapping[str, Any], *, model: str | None) -> Sequence[ProcessingEvent]:
    usage = _object(params.get("tokenUsage"), "token usage")
    last = _object(usage.get("last", {}), "last token usage")
    counts = {
        key: value
        for key, value in last.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }
    ctx.record_info(attributes={f"codex.usage.{key}": value for key, value in counts.items()})
    record_usage_metrics(
        provider="codex",
        model=model or "unknown",
        input_tokens=counts.get("inputTokens"),
        cached_input_tokens=counts.get("cachedInputTokens"),
        output_tokens=counts.get("outputTokens"),
        reasoning_output_tokens=counts.get("reasoningOutputTokens"),
    )
    return (ProcessingEvent.of("codex.usage", meta=counts),)


def _instructions_hash(request: CodexRequest) -> str:
    return sha256(request.instructions.encode()).hexdigest()


def _tools_hash(request: CodexRequest) -> str:
    schemas = request.config.thread_options.get("dynamicTools", specifications(request.tools))
    return sha256(json.dumps(schemas, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


async def _project_guidance(
    request: CodexRequest, directory: str, mapping: Path | None, *, deadline: float
) -> str:
    if not isinstance(request.config.project, CodexProjectInstructions):
        return ""
    if mapping is not None and not await _storage(pending_session(mapping, deadline=deadline)):
        return ""  # instruction-only context is a snapshot stored in the initial user message
    try:
        return await _within(
            project_instructions(
                directory, request.config.options(), managed=request.config.directory is None
            ),
            deadline=deadline,
        )
    except OSError:
        raise CodexUnavailable("Unable to read Codex project instructions") from None


async def _within[Result](awaitable: Awaitable[Result], *, deadline: float) -> Result:
    # filesystem workers cannot be interrupted; an abandoned one finishes on its own
    try:
        return await asyncio.wait_for(
            awaitable, timeout=max(0.0, deadline - asyncio.get_running_loop().time())
        )
    except TimeoutError:
        raise CodexTimedOut("Codex timed out reading project files") from None


def _options(config: CodexConfig) -> Mapping[str, BasicValue]:
    options = config.options()
    if config.directory is not None:
        return options
    # a managed workspace is a project of its own, Codex must not search the directories above
    # it, which can belong to a host repository, for instructions and settings - the caller
    # cannot change that, neither in the staged settings nor in the thread overrides
    return {**options, "project_root_markers": []}


def _marked_policy(
    policy: BasicValue | None, marker: str, shell_temporary: str, shell_home: str
) -> BasicValue:
    # the marker, the temporary directory and the home reach every command through the policy, which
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
    for name in (RUN_MARKER_VARIABLE, "TMPDIR", "HOME"):
        if name in variables:
            raise ValueError(f"Codex shell_environment_policy.set.{name} is managed by Draive")
    return {
        **policy,
        "set": {
            "TMPPREFIX": str(Path(shell_temporary) / "zsh"),
            **variables,
            RUN_MARKER_VARIABLE: marker,
            "TMPDIR": shell_temporary,
            "HOME": shell_home,
        },
    }


async def _storage[Result](awaitable: Awaitable[Result]) -> Result:
    try:
        return await awaitable
    except TimeoutError:  # an OSError as well, it has to be told apart first
        raise CodexTimedOut("Codex timed out accessing session storage") from None
    except OSError, UnicodeError:
        raise CodexUnavailable("Unable to access Codex session storage") from None


async def _staged(
    request: CodexRequest,
    *,
    directory: str,
    home: str,
    config_directory: str,
    temporary: str,
    shell_home: str,
    shell_temporary: str,
    marker: str,
    deadline: float,
) -> tuple[Mapping[str, BasicValue], Mapping[str, str]]:
    config = request.config
    options = _options(config)
    trust: BasicValue = {
        "trust_level": "trusted" if isinstance(config.project, CodexTrustedProject) else "untrusted"
    }
    settings: dict[str, BasicValue] = {
        "projects": dict.fromkeys(
            {
                directory,
                await _within(
                    project_root(directory, options, managed=config.directory is None),
                    deadline=deadline,
                ),
            },
            trust,
        )
    }
    settings.update(options)
    settings["shell_environment_policy"] = _marked_policy(
        options.get("shell_environment_policy"), marker, shell_temporary, shell_home
    )
    files: dict[str, str] = {}
    if "model_catalog_json" not in options:
        features = options.get("features")
        catalog = await bundled_catalog(
            binary=request.binary,
            home=home,
            config_directory=config_directory,
            temporary_directory=temporary,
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
        settings["model_catalog_json"] = str(Path(config_directory) / CATALOG_FILE)
    return settings, files


async def run(request: CodexRequest, /) -> AsyncGenerator[MultimodalContentPart | ProcessingEvent]:
    # an explicit turn input replaces the prompt entirely
    prompt = () if "input" in request.config.turn_options else input_parts(request.content)
    deadline = asyncio.get_running_loop().time() + request.config.timeout
    async with _workspace(request, deadline) as (root, mapping):
        try:
            (
                directory,
                home,
                config_directory,
                temporary,
                shell_home,
                shell_temporary,
            ) = await _within(
                asyncio.to_thread(_directories, root, request.config.directory),
                deadline=deadline,
            )
        except OSError:
            raise CodexUnavailable("Unable to prepare Codex workspace") from None
        saved = (
            await _storage(
                read_session(
                    mapping,
                    tools_hash=_tools_hash(request),
                    instructions_hash=_instructions_hash(request),
                    deadline=deadline,
                )
            )
            if mapping is not None
            else None
        )
        config = request.config
        marker = uuid4().hex
        settings, files = await _staged(
            request,
            directory=directory,
            home=home,
            config_directory=config_directory,
            temporary=temporary,
            shell_home=shell_home,
            shell_temporary=shell_temporary,
            marker=marker,
            deadline=deadline,
        )
        async with connect(
            binary=request.binary,
            directory=directory,
            home=home,
            config_directory=config_directory,
            temporary_directory=temporary,
            settings=settings,
            environment=config.environment,
            stop_grace=config.stop_grace,
            max_output_bytes=config.max_output_bytes,
            deadline=deadline,
            marker=marker,
            files=files,
        ) as connection:
            rpc = _RPC(connection, request)
            try:
                await _initialize(rpc)
                thread_id = await _start_thread(rpc, directory, saved, mapping)
                turn_id = await _start_turn(
                    rpc, prompt, directory, shell_home, shell_temporary, mapping
                )
                output = _Output(thread_id, turn_id, rpc.model)
                if mapping is not None:
                    await _storage(
                        save_session(
                            mapping,
                            thread_id,
                            tools_hash=_tools_hash(request),
                            instructions_hash=_instructions_hash(request),
                            deadline=deadline,
                        )
                    )
                yield ProcessingEvent.of("codex.started", meta={"thread": thread_id})
                while not output.finished:
                    notification = await rpc.next()
                    while rpc.events:
                        yield rpc.events.popleft()
                    chunks = output.step(notification)
                    if output.finished:
                        connection.end_turn()  # nothing is left to interrupt
                    for chunk in chunks:
                        yield chunk
                if output.failure is not None:
                    raise CodexFailed(output.failure, thread_id=thread_id)
            except CodexFailed as exc:
                if exc.thread_id is None:
                    exc.thread_id = rpc.thread_id
                raise
