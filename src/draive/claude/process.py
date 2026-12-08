import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Final, NamedTuple, final
from uuid import uuid4

from haiway import BasicValue, Missing, State, ctx

from draive.claude._settings import json_value
from draive.claude._storage import private_directory
from draive.claude._wire import (
    WireCanUseTool,
    WireControlCancel,
    WireControlRequest,
    WireControlResponse,
    WireEntry,
    WireErrorResult,
    WireInitialized,
    WireInitializeFailure,
    WireInitializeSuccess,
    WireMalformedPermission,
    WireMalformedResult,
    WireMessage,
    WireNamed,
    WireOther,
    WireSuccessResult,
    WireSuggestion,
    WireUnrecognized,
    WireUnsupportedControl,
    decode_message,
)
from draive.claude.config import RUN_MARKER_VARIABLE
from draive.claude.events import (
    ClaudeCodeEvent,
    ClaudeCodeFailure,
    ClaudeCodeResult,
    ClaudeCodeStarted,
    ClaudeCodeToolResult,
    ClaudeCodeToolUse,
    events_of,
)
from draive.claude.launch import ClaudeCodeLaunch
from draive.claude.permissions import (
    DENIED_WITHOUT_HANDLER,
    ClaudeCodePermissionAllow,
    ClaudeCodePermissionDeny,
    ClaudeCodePermissionHandling,
    ClaudeCodePermissionRequest,
    ClaudeCodePermissionRule,
)
from draive.claude.types import (
    ClaudeCodeEnded,
    ClaudeCodeFailed,
    ClaudeCodeHandlerFailed,
    ClaudeCodeOutputTooLarge,
    ClaudeCodeTimedOut,
    ClaudeCodeUnavailable,
    ClaudeCodeUnfinished,
)
from draive.utils._files import remove_tree, removed
from draive.utils._pipes import OutputPipe, StderrTail, output_pipe
from draive.utils._tasks import abandon, completed, threaded
from draive.utils.processes import ProcessReaper, signal_group

__all__ = ("run_process",)

# the output of a process which exited is complete after this time, whoever else holds its pipe
_OUTPUT_DRAIN: Final[float] = 1.0
# the turn ended by an interrupt - reported as a failed result
_INTERRUPTED: Final[tuple[str, ...]] = ("aborted_streaming", "aborted_tools")
# a sandbox which could not start is reported by the result of the run when it is missing, when it
# is broken every command fails with this text as its whole result instead
_SANDBOX_FAILURES: Final[tuple[str, ...]] = (
    "Sandbox is required but failed to initialize",
    "Sandbox is enabled but failed to initialize",
)
_SANDBOX_REASON_LIMIT: Final[int] = 300


def _drained_within(
    grace: float,
    /,
) -> float:
    # whoever waits for a process to exit or flush waits at least for its output to drain, also
    # when there is no grace to stop it
    return max(grace, _OUTPUT_DRAIN)


@final
class _Observed(State):
    """What was seen of a run so far, the only source of its session and its result."""

    started: str | None = None
    result: ClaudeCodeResult | None = None
    commands: Sequence[str] = ()  # identifiers of the uses of `Bash`

    @property
    def session_id(self) -> str | None:
        return (self.result.session_id if self.result is not None else None) or self.started

    def after(
        self,
        event: ClaudeCodeEvent,
        /,
    ) -> _Observed:
        match event:
            case ClaudeCodeStarted():
                return self.updating(started=event.session_id)

            case ClaudeCodeResult():
                return self.updating(result=event)

            case ClaudeCodeToolUse(identifier=identifier, tool="Bash"):
                return self.updating(commands=(*self.commands, identifier))

            case _:
                return self


def _credential_pipe(
    credential: str,
    /,
) -> int:
    # the size of a credential is bounded by its type to fit the capacity of a pipe
    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, credential.encode())

    except BaseException:
        os.close(read_fd)  # the descriptor would not be closed by dropping its number
        raise

    finally:
        os.close(write_fd)

    return read_fd


async def _spawn(
    launch: ClaudeCodeLaunch,
    /,
) -> _Spawned:
    environment: dict[str, str] = {**launch.environment, RUN_MARKER_VARIABLE: launch.marker}
    inherited: tuple[int, ...] = ()
    pipes: list[int] = []
    outputs: list[OutputPipe] = []
    try:
        if launch.credential is not Missing:
            descriptor: int = _credential_pipe(launch.credential.value)
            inherited = (descriptor,)
            environment[launch.credential.descriptor] = str(descriptor)

        for _ in range(2):  # the output and the error output
            # tool results are reported within a single output line, `StreamReader` would refuse
            # lines above its limit - 64 KiB by default
            output, write_fd = await output_pipe(launch.max_output_bytes)
            outputs.append(output)
            pipes.append(write_fd)

        stdout, stderr = outputs
        process: asyncio.subprocess.Process = await asyncio.create_subprocess_exec(
            launch.binary,
            *launch.arguments,
            stdin=asyncio.subprocess.PIPE,
            stdout=pipes[0],
            stderr=pipes[1],
            cwd=launch.workspace.directory,
            env=environment,
            start_new_session=True,  # own process group, stopped together with its children
            pass_fds=inherited,
        )
        return _Spawned(process, stdout, stderr)

    except OSError as exc:
        _close_outputs(outputs)
        raise ClaudeCodeUnavailable(
            f"failed to start '{launch.binary}' - {type(exc).__name__}: {exc.strerror or exc}"
        ) from exc

    except BaseException:
        _close_outputs(outputs)
        raise

    finally:
        for descriptor in (*inherited, *pipes):
            os.close(descriptor)


@final
class _Spawned:
    """The process and the readers of its output, released together."""

    __slots__ = ("process", "stderr", "stdout")

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        stdout: OutputPipe,
        stderr: OutputPipe,
        /,
    ) -> None:
        self.process: asyncio.subprocess.Process = process
        self.stdout: OutputPipe = stdout
        self.stderr: OutputPipe = stderr


def _close_outputs(
    outputs: Sequence[OutputPipe],
    /,
) -> None:
    for output in outputs:
        output.close()


def _write_files(
    launch: ClaudeCodeLaunch,
    /,
) -> str:
    # readable by the user only, a file of an earlier run which was left is replaced
    directory: Path = Path(launch.workspace.launch_directory)
    try:
        private_directory(directory)
        for name, content in launch.files.items():
            path: Path = directory / name
            with suppress(FileNotFoundError):
                path.unlink()

            descriptor: int = os.open(
                path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(descriptor, "wb") as file:
                file.write(content.encode())

    except OSError as exc:
        remove_tree(directory)
        raise ClaudeCodeUnavailable(
            f"Claude Code could not prepare the files of its launch: {exc.strerror}"
        ) from None

    return str(directory)


def _remove_files(
    directory: str,
    /,
) -> None:
    remove_tree(Path(directory))


@final
class _Lines:
    """Lines of the output of the run, which is limited as a whole."""

    __slots__ = ("_limit", "_read", "_stdout")

    def __init__(
        self,
        stdout: OutputPipe,
        /,
        *,
        limit: int,
    ) -> None:
        self._stdout: OutputPipe = stdout
        self._limit: int = limit
        self._read: int = 0

    async def next(
        self,
        observed: _Observed,
        /,
    ) -> bytes:
        try:
            line: bytes = await self._stdout.reader.readline()

        except ValueError as exc:  # a line above the limit
            raise ClaudeCodeOutputTooLarge(session_id=observed.session_id) from exc

        self._read += len(line)
        if self._read > self._limit:
            raise ClaudeCodeOutputTooLarge(session_id=observed.session_id)

        return line


async def _exit_code(
    process: asyncio.subprocess.Process,
    timeout: float,
    /,
) -> int | None:
    try:
        return await asyncio.wait_for(process.wait(), timeout)

    except TimeoutError:
        return None  # still running


@final
class _Input:
    """The only writer of the input of the process, one line at a time."""

    __slots__ = ("_closed", "_grace", "_lock", "_stdin")

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        /,
        *,
        grace: float,
    ) -> None:
        assert process.stdin is not None  # nosec: B101
        self._stdin: asyncio.StreamWriter = process.stdin
        self._grace: float = _drained_within(grace)
        self._lock: asyncio.Lock = asyncio.Lock()
        self._closed: bool = False

    async def send(
        self,
        payload: Mapping[str, BasicValue],
        /,
    ) -> None:
        # escaped to ASCII, text which can not be encoded - a lone surrogate - would not be sent
        await self.line(json.dumps(payload, default=json_value))

    async def line(
        self,
        line: str,
        /,
    ) -> None:
        # lines are written in order, none is dropped while it waits for the ones before it
        async with self._lock:
            if self._closed:
                return

            try:
                self._stdin.write(line.encode() + b"\n")
                # only the flush is bounded - a process which does not read must not hold back
                # whoever is stopping it, the line stays buffered for when it does
                await asyncio.wait_for(self._stdin.drain(), self._grace)

            except TimeoutError:
                pass

            except BrokenPipeError, ConnectionResetError:
                self.close()  # the process ended already, its output tells why

    async def interrupt(self) -> None:
        await self.send(
            {
                "type": "control_request",
                "request_id": f"draive-interrupt-{uuid4().hex}",
                "request": {"subtype": "interrupt"},
            }
        )

    async def respond(
        self,
        request_id: str,
        /,
        *,
        response: Mapping[str, BasicValue] | None = None,
        error: str | None = None,
    ) -> None:
        body: dict[str, BasicValue] = {"request_id": request_id}
        if error is None:
            body["subtype"] = "success"
            body["response"] = response if response is not None else {}

        else:
            body["subtype"] = "error"
            body["error"] = error

        await self.send({"type": "control_response", "response": body})

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True  # idempotent, the end of the input is what lets the process exit
        self._stdin.close()


def _session_rules(
    rules: Sequence[ClaudeCodePermissionRule],
    /,
) -> list[BasicValue]:
    # the only updates ever sent, bound to the session - never to the settings files
    grouped: dict[str, list[BasicValue]] = {}
    for rule in rules:
        value: dict[str, BasicValue] = {"toolName": rule.tool}
        if rule.content is not None:
            value["ruleContent"] = rule.content

        grouped.setdefault(rule.behavior, []).append(value)

    return [
        {"type": "addRules", "rules": values, "behavior": behavior, "destination": "session"}
        for behavior, values in grouped.items()
    ]


def _suggested_rules(
    suggestions: Sequence[WireSuggestion | WireUnrecognized],
    /,
) -> Sequence[ClaudeCodePermissionRule]:
    rules: list[ClaudeCodePermissionRule] = []
    for suggestion in suggestions:
        if not isinstance(suggestion, WireSuggestion):
            continue  # other updates are not offered

        for rule in suggestion.rules:
            if isinstance(rule, WireUnrecognized) or not rule.tool_name:
                continue

            rules.append(
                ClaudeCodePermissionRule(
                    tool=rule.tool_name,
                    content=rule.rule_content,
                    behavior=suggestion.behavior,
                )
            )

    return tuple(rules)


def _permission_response(
    decision: ClaudeCodePermissionAllow | ClaudeCodePermissionDeny,
    /,
) -> Mapping[str, BasicValue]:
    match decision:
        case ClaudeCodePermissionAllow():
            allowed: dict[str, BasicValue] = {"behavior": "allow"}
            if decision.updated_input is not Missing:
                allowed["updatedInput"] = dict(decision.updated_input)

            if updates := _session_rules(decision.session_rules):
                allowed["updatedPermissions"] = updates

            return allowed

        case ClaudeCodePermissionDeny():
            denied: dict[str, BasicValue] = {"behavior": "deny", "message": decision.message}
            if decision.interrupt:
                denied["interrupt"] = True

            return denied


def _permission_request(
    request: WireCanUseTool,
    /,
) -> ClaudeCodePermissionRequest | None:
    if not request.tool_name:
        return None

    return ClaudeCodePermissionRequest(
        tool_name=request.tool_name,
        input=request.input,
        tool_use_id=request.tool_use_id,
        description=request.description,
        decision_reason=request.decision_reason,
        blocked_path=request.blocked_path,
        title=request.title,
        display_name=request.display_name,
        agent_id=request.agent_id,
        suggested_rules=(
            ()
            if request.suppress_always_allow_rule
            else _suggested_rules(request.permission_suggestions)
        ),
    )


@final
class _Handlers:
    """Permission requests in flight, each decided by the handler in its own task."""

    __slots__ = ("_grace", "_handling", "_input", "_stop_run", "_stopped", "_tasks", "failure")

    def __init__(
        self,
        handling: ClaudeCodePermissionHandling | Missing,
        input: _Input,  # noqa: A002
        /,
        *,
        grace: float,
        stop_run: Callable[[], None],
    ) -> None:
        self._handling: ClaudeCodePermissionHandling | Missing = handling
        self._input: _Input = input
        self._grace: float = grace
        # ends the turn once a handler failed
        self._stop_run: Callable[[], None] = stop_run
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._stopped: bool = False
        self.failure: str | None = None

    async def request(
        self,
        request_id: str,
        wire: WireCanUseTool | None,
        /,
    ) -> None:
        request: ClaudeCodePermissionRequest | None = (
            None if wire is None else _permission_request(wire)
        )
        if request is None:
            await self._input.respond(request_id, error="Malformed permission request")
            return

        ctx.record_info(
            event="claude_code.permission.requested",
            attributes={
                "claude_code.tool": request.tool_name,
                "claude_code.tool_use_id": request.tool_use_id,
            },
        )
        handling: ClaudeCodePermissionHandling | Missing = self._handling
        if self._stopped or handling is Missing:  # a request buffered before the stop
            await self._decided(
                request_id,
                request,
                ClaudeCodePermissionDeny(message=DENIED_WITHOUT_HANDLER),
            )
            return

        task: asyncio.Task[None] = asyncio.create_task(self._decide(handling, request_id, request))
        self._tasks[request_id] = task
        task.add_done_callback(partial(self._finished, request_id))

    def _finished(
        self,
        request_id: str,
        task: asyncio.Task[None],
        /,
    ) -> None:
        if self._tasks.get(request_id) is task:
            del self._tasks[request_id]

    async def _decide(
        self,
        handling: ClaudeCodePermissionHandling,
        request_id: str,
        request: ClaudeCodePermissionRequest,
        /,
    ) -> None:
        async with ctx.scope("claude_code.permission"):
            failure: str
            try:
                decision = await handling(request)

            except Exception as exc:
                # errors of a handler can carry secrets, only the type may be kept
                failure = type(exc).__name__

            else:
                match decision:
                    case ClaudeCodePermissionAllow() | ClaudeCodePermissionDeny():
                        try:
                            await self._decided(request_id, request, decision)

                        except Exception as exc:
                            # an answer which can not be sent leaves the process waiting for it
                            failure = type(exc).__name__

                        else:
                            return

                    case _:  # a handler returning anything else
                        failure = "InvalidDecision"

        self.failure = self.failure or failure
        self._stop_run()

    async def _decided(
        self,
        request_id: str,
        request: ClaudeCodePermissionRequest,
        decision: ClaudeCodePermissionAllow | ClaudeCodePermissionDeny,
        /,
    ) -> None:
        ctx.record_info(
            event="claude_code.permission.decided",
            attributes={
                "claude_code.tool": request.tool_name,
                "claude_code.tool_use_id": request.tool_use_id,
                "claude_code.decision": decision.type,
            },
        )
        await self._input.respond(request_id, response=_permission_response(decision))

    def withdraw(
        self,
        request_id: str,
        /,
    ) -> None:
        if (task := self._tasks.get(request_id)) is not None and not task.cancelling():
            task.cancel()

    def cancel(self) -> None:
        for task in tuple(self._tasks.values()):
            if not task.cancelling():  # a second cancellation would cut its cleanup short
                task.cancel()

    def stop(self) -> None:
        """The turn is being stopped, nothing is to be approved anymore."""
        self._stopped = True
        self.cancel()

    async def abandon(self) -> None:
        await abandon(tuple(self._tasks.values()), grace=self._grace)


@final
class _Stopper:
    """Limit of the duration of a run and the way to stop it.

    The turn is interrupted first - the session stays resumable - then the input is closed and
    the process terminated and killed, each step after the grace period. A result arriving
    ends the escalation, the run ends on its own then.
    """

    __slots__ = (
        "_escalation",
        "_grace",
        "_input",
        "_on_stop",
        "_process",
        "_reaper",
        "_timer",
        "expired",
        "settled",
    )

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        input: _Input,  # noqa: A002
        reaper: ProcessReaper,
        /,
        *,
        timeout: float,
        grace: float,
        on_stop: Callable[[], None],
    ) -> None:
        self._process: asyncio.subprocess.Process = process
        self._input: _Input = input
        self._reaper: ProcessReaper = reaper
        self._grace: float = grace
        self._on_stop: Callable[[], None] = on_stop
        self.expired: bool = False
        self.settled: bool = False
        self._escalation: asyncio.Task[None] | None = None
        self._timer: asyncio.TimerHandle = asyncio.get_running_loop().call_later(
            timeout, self._expire
        )

    def _expire(self) -> None:
        self.expired = True
        self.stop()

    def stop(self) -> None:
        """Begin stopping the turn, once."""
        if self._escalation is not None or self.settled:
            return

        self._on_stop()
        self._escalation = asyncio.create_task(self._escalate())

    async def _escalate(self) -> None:
        await self._reaper.snapshot()
        await self._input.interrupt()
        await asyncio.sleep(self._grace)
        await _terminate(self._process, self._input, self._reaper, self._grace)

    def settle(self) -> None:
        """The result is there, nothing is to be stopped anymore."""
        self.settled = True
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()

    async def release(self) -> None:
        """The cleanup takes over, a late signal could hit a group which was reused."""
        self._timer.cancel()
        if self._escalation is not None:
            self._escalation.cancel()
            await asyncio.gather(self._escalation, return_exceptions=True)


async def _terminate(
    process: asyncio.subprocess.Process,
    input: _Input,  # noqa: A002
    reaper: ProcessReaper,
    grace: float,
    /,
) -> None:
    # the end of the input is the polite way, signals follow one grace period each - the
    # descendants are taken before each of them, while the process still is their parent
    await reaper.snapshot()
    input.close()
    if await _exit_code(process, grace) is not None:
        return

    await reaper.snapshot()
    signal_group(process, signal.SIGTERM)
    if await _exit_code(process, grace) is not None:
        return

    await reaper.snapshot()
    signal_group(process, signal.SIGKILL)
    await process.wait()


async def _ended(
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    handlers: _Handlers,
    observed: _Observed,
    exit_code: int | None,
    stderr_task: asyncio.Task[None],
    stderr_tail: StderrTail,
    /,
) -> ClaudeCodeFailed | ClaudeCodeUnavailable:
    if handlers.failure is not None:
        return ClaudeCodeHandlerFailed(error=handlers.failure, session_id=observed.session_id)

    if stopper.expired:
        return ClaudeCodeTimedOut(timeout=launch.timeout, session_id=observed.session_id)

    if exit_code is None:  # the output was closed but the process kept running
        return ClaudeCodeUnfinished(
            stderr=stderr_tail.text,
            session_id=observed.session_id,
        )

    # the error output has ended with the process, let the tail be complete
    try:
        await asyncio.wait_for(asyncio.shield(stderr_task), _OUTPUT_DRAIN)

    except TimeoutError:
        pass  # held open by a child, what was read is what there is

    stderr: str = stderr_tail.text
    return ClaudeCodeEnded(exit_code=exit_code, stderr=stderr, session_id=observed.session_id)


async def _begun(
    launch: ClaudeCodeLaunch,
    input: _Input,  # noqa: A002
    lines: _Lines,
    observed: _Observed,
    stopper: _Stopper,
    handlers: _Handlers,
    process: asyncio.subprocess.Process,
    stderr_task: asyncio.Task[None],
    stderr_tail: StderrTail,
    /,
) -> list[WireMessage]:
    # initialization first, the prompt only when its settings were applied - the messages the
    # process wrote meanwhile are returned last first
    initialized: _Initialized = await _initialized(
        launch, input, lines, observed, stopper, handlers, process, stderr_task, stderr_tail
    )
    _check_initialization_timeout(launch, stopper, observed)
    if initialized.confirmed:  # otherwise the run ended already, with no prompt to answer
        await input.line(launch.prompt)  # the user message of the turn

    return list(reversed(initialized.pending))


async def _next_message(
    pending: list[WireMessage],
    lines: _Lines,
    observed: _Observed,
    /,
) -> WireMessage | Missing | None:
    # what was read before the prompt goes first, ``Missing`` is the end of the output
    if pending:
        return pending.pop()

    if line := await lines.next(observed):
        return decode_message(line)

    return Missing


def _unconfirmed(
    detail: str,
    /,
) -> ClaudeCodeUnavailable:
    return ClaudeCodeUnavailable(
        "Claude Code did not confirm it applied the initialization settings of the run, "
        f"the prompt was not sent: {detail[:_SANDBOX_REASON_LIMIT]}"
    )


def _check_initialization_timeout(
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    observed: _Observed,
    /,
) -> None:
    if stopper.expired:
        raise ClaudeCodeTimedOut(timeout=launch.timeout, session_id=observed.session_id)


def _check_initialization_message(message: WireMessage | None, /) -> None:
    match message:
        case (
            WireSuccessResult(is_error=False)
            | WireControlRequest()
            | WireMalformedPermission()
            | WireUnsupportedControl()
            | WireOther(type="control_request")
        ):
            raise _unconfirmed("the process started before confirming initialization")

        case _:
            pass


def _reported(
    subagents: Mapping[str, BasicValue],
    agents: Sequence[WireNamed | WireEntry],
    /,
) -> bool:
    # no flag confirms the subagents, the process lists the ones it knows
    known: set[str] = {agent.name for agent in agents if isinstance(agent, WireNamed)}
    return all(name in known for name in subagents)


class _Initialized(NamedTuple):
    # whether the process applied the rules, and what it wrote before it answered - when it
    # ended the run instead, i.e. refused to start, the result is the last of them
    confirmed: bool
    pending: Sequence[WireMessage]


async def _initialized(
    launch: ClaudeCodeLaunch,
    input: _Input,  # noqa: A002
    lines: _Lines,
    observed: _Observed,
    stopper: _Stopper,
    handlers: _Handlers,
    process: asyncio.subprocess.Process,
    stderr_task: asyncio.Task[None],
    stderr_tail: StderrTail,
    /,
) -> _Initialized:
    # The process waits for initialization before it does anything. The settings, MCP servers,
    # subagents, instructions, file-tool rules and additional directories can be too large for
    # arguments or carry credentials; the prompt follows only after the process confirms they
    # were applied.
    request_id: str = f"draive-initialize-{uuid4().hex}"
    pending: list[WireMessage] = []
    await input.send(
        {
            "type": "control_request",
            "request_id": request_id,
            "request": launch.initialize_request(),
        }
    )
    while line := await lines.next(observed):
        _check_initialization_timeout(launch, stopper, observed)
        message: WireMessage | None = decode_message(line)
        _check_initialization_message(message)
        match message:
            case None:
                continue

            case WireControlResponse(
                response=WireInitializeSuccess(
                    request_id=answered,
                    response=WireInitialized(
                        disallowed_tools_applied=True,
                        additional_directories_applied=True,
                        settings_applied=True,
                        plugins_applied=plugins_applied,
                        mcp_servers_applied=mcp_servers_applied,
                        agents=agents,
                    ),
                )
            ) if (
                answered == request_id
                and (plugins_applied is True or not launch.plugin_directories)
                and (mcp_servers_applied is True or not launch.mcp_servers)
                and _reported(launch.subagents, agents)
            ):
                return _Initialized(True, pending)

            case WireControlResponse(response=WireInitializeSuccess(request_id=answered)) if (
                answered == request_id
            ):
                raise _unconfirmed("the response reports initialization settings as not applied")

            case WireControlResponse(response=WireInitializeFailure(request_id=answered)) if (
                answered == request_id
            ):
                raise _unconfirmed("the request was refused")

            case WireOther(type="control_response"):  # not the shape it should have
                raise _unconfirmed("the response is malformed")

            case WireControlResponse():  # an answer to another request
                continue

            case WireSuccessResult() | WireErrorResult() | WireMalformedResult():
                # the run ended before the process read the request, i.e. it refused to start -
                # the result is the one of the run, which is never given a prompt
                pending.append(message)
                return _Initialized(False, pending)

            case _:
                pending.append(message)  # reported in its order once the run goes on

    # the output ended before the answer
    exit_code: int | None = await _exit_code(process, _drained_within(launch.grace))
    failure: ClaudeCodeFailed | ClaudeCodeUnavailable = await _ended(
        launch, stopper, handlers, observed, exit_code, stderr_task, stderr_tail
    )
    if isinstance(failure, ClaudeCodeEnded | ClaudeCodeUnfinished):
        raise _unconfirmed("the process ended before confirming initialization") from None

    raise failure


def _verify_sandbox(
    event: ClaudeCodeEvent,
    observed: _Observed,
    /,
) -> None:
    # the text is the whole result of a command which was refused, whatever a command printed
    # follows the exit code of it instead - results of the other tools are theirs
    if (
        not isinstance(event, ClaudeCodeToolResult)
        or not event.failed
        or event.identifier not in observed.commands
    ):
        return

    content: str = event.content.strip()
    if any(content.startswith(failure) for failure in _SANDBOX_FAILURES):
        raise ClaudeCodeUnavailable(
            f"the sandbox of Claude Code failed to start: {content[:_SANDBOX_REASON_LIMIT]}"
        )


def _interrupted(
    result: ClaudeCodeResult,
    /,
) -> bool:
    match result.outcome:
        case ClaudeCodeFailure(terminal_reason=reason):
            return reason in _INTERRUPTED

        case _:
            return False


async def _control(
    message: WireControlRequest
    | WireMalformedPermission
    | WireUnsupportedControl
    | WireControlCancel,
    input: _Input,  # noqa: A002
    handlers: _Handlers,
    /,
) -> None:
    match message:
        case WireControlCancel():
            handlers.withdraw(message.request_id)

        case WireControlRequest():
            await handlers.request(message.request_id, message.request)

        case WireMalformedPermission():
            await handlers.request(message.request_id, None)

        case WireUnsupportedControl():  # a control request this integration does not know
            await input.respond(message.request_id, error="Unsupported control request")


async def _concluded(
    result: ClaudeCodeResult,
    launch: ClaudeCodeLaunch,
    stopper: _Stopper,
    handlers: _Handlers,
    reaper: ProcessReaper,
    input: _Input,  # noqa: A002
    /,
) -> None:
    stopper.settle()
    handlers.cancel()  # nothing is asked anymore, the turn is over
    if handlers.failure is not None:
        raise ClaudeCodeHandlerFailed(error=handlers.failure, session_id=result.session_id)

    if stopper.expired and _interrupted(result):
        raise ClaudeCodeTimedOut(timeout=launch.timeout, session_id=result.session_id)

    # taken while the process is the parent of what its tools left behind
    await reaper.snapshot()
    input.close()  # nothing follows the turn, the process exits


def _controls(
    launch: ClaudeCodeLaunch,
    process: asyncio.subprocess.Process,
    input: _Input,  # noqa: A002
    reaper: ProcessReaper,
    /,
) -> tuple[_Stopper, _Handlers]:
    # a stopping run stops its handlers and a failing handler stops the run, each is given what
    # stops the other when it is made
    def stop_handlers() -> None:
        handlers.stop()

    stopper: _Stopper = _Stopper(
        process,
        input,
        reaper,
        timeout=launch.budget,
        grace=launch.grace,
        on_stop=stop_handlers,
    )
    handlers: _Handlers = _Handlers(
        launch.handling, input, grace=launch.grace, stop_run=stopper.stop
    )
    return stopper, handlers


async def run_process(
    launch: ClaudeCodeLaunch,
    /,
) -> AsyncGenerator[ClaudeCodeEvent]:
    """Run the Claude Code process and stream the events of its output.

    The process runs in its own session with the credential handed over through a file
    descriptor only. The prompt is sent as a message of the ``stream-json`` input, which stays
    open for the single turn and carries the control channel: approvals of tool uses are decided
    by the permission handler of the launch - denied without one - and requests the integration
    does not know are answered with an error. The output is read line by line and the error
    output kept as a bounded tail.

    Stopping the run - closing the stream, cancellation, the deadline or a failing handler -
    interrupts the turn, which keeps the session resumable, and waits for its result for up to
    the grace period. Then the input is closed and the process terminated and killed, each step
    after another grace period, and what its tools left running is killed.

    Parameters
    ----------
    launch
        Prepared launch of the process.

    Yields
    ------
    ClaudeCodeEvent
        Events in the order of the output, the result is the last one.

    Raises
    ------
    ClaudeCodeUnavailable
        When the process can not be started or its sandbox can not start, or it did not confirm
        that it applied the initialization settings (it answered otherwise, with an error, or
        ended before answering) - the prompt is never sent then.
    ClaudeCodeTimedOut
        When the budget of the run expired, also while initialization was not confirmed yet.
    ClaudeCodeOutputTooLarge
        When the output of the process exceeded its limit.
    ClaudeCodeFailed
        When the process timed out, its permission handler failed, it ended without reporting a
        result or its output was not readable.

    Notes
    -----
    A process which ends the run before it reads the request of the denied tools, i.e. it refuses
    to start, reports a result - which is yielded as the result of the run, no prompt is sent.
    """
    if sys.platform == "win32":
        raise ClaudeCodeUnavailable("Claude Code runs require a POSIX platform")

    await threaded(partial(_write_files, launch), cleanup=_remove_files)
    try:
        spawned: _Spawned = await _spawn(launch)

    except BaseException:
        await removed(Path(launch.workspace.launch_directory))
        raise

    process: asyncio.subprocess.Process = spawned.process
    stderr_tail: StderrTail = StderrTail(launch.redactions)
    stderr_task: asyncio.Task[None] = asyncio.create_task(stderr_tail.drain(spawned.stderr.reader))
    exit_task: asyncio.Task[None] = asyncio.create_task(_end_output_after_exit(spawned))
    input: _Input = _Input(process, grace=launch.grace)  # noqa: A001
    reaper: ProcessReaper = ProcessReaper(process.pid, marker=(RUN_MARKER_VARIABLE, launch.marker))

    stopper, handlers = _controls(launch, process, input, reaper)
    observed: _Observed = _Observed()
    lines: _Lines = _Lines(spawned.stdout, limit=launch.max_output_bytes)
    try:
        pending: list[WireMessage] = await _begun(
            launch, input, lines, observed, stopper, handlers, process, stderr_task, stderr_tail
        )
        while (message := await _next_message(pending, lines, observed)) is not Missing:
            match message:
                case None:
                    continue

                case (
                    WireControlRequest()
                    | WireMalformedPermission()
                    | WireUnsupportedControl()
                    | WireControlCancel()
                ):
                    await _control(message, input, handlers)
                    continue

                case _:
                    pass

            for reported in events_of(message):
                event: ClaudeCodeEvent = _redacted(reported, launch.redactions)
                observed = observed.after(event)
                _verify_sandbox(event, observed)
                if isinstance(event, ClaudeCodeResult):
                    await _concluded(event, launch, stopper, handlers, reaper, input)

                yield event

            if observed.result is not None:
                break  # nothing follows the result, children keeping the output open do not matter

        # a process which closed its output exits right after, unless it is stuck - which is not
        # to hold the run back until its deadline, also when there is no grace to stop it. The
        # cleanup kills what did not exit
        exit_code: int | None = await _exit_code(process, _drained_within(launch.grace))
        if observed.result is None:
            raise await _ended(
                launch,
                stopper,
                handlers,
                observed,
                exit_code,
                stderr_task,
                stderr_tail,
            )

    finally:
        # cleanup has to complete however the run ended, cancellation included
        await completed(
            asyncio.create_task(
                _dispose(
                    launch, spawned, (stderr_task, exit_task), input, reaper, stopper, handlers
                )
            )
        )


def _redacted(
    event: ClaudeCodeEvent,
    secrets: Sequence[str],
    /,
) -> ClaudeCodeEvent:
    # the descriptions of the load errors are display text of Claude Code, which can echo the
    # configuration it failed to load
    if not isinstance(event, ClaudeCodeStarted) or not secrets:
        return event

    def hidden(text: str) -> str:
        for secret in secrets:
            text = text.replace(secret, "***")

        return text

    return event.updating(
        mcp_server_errors=tuple(
            error.updating(message=hidden(error.message)) for error in event.mcp_server_errors
        ),
        plugin_errors=tuple(
            error.updating(message=hidden(error.message)) for error in event.plugin_errors
        ),
    )


async def _end_output_after_exit(
    spawned: _Spawned,
    /,
) -> None:
    # a child of the process which inherited its output keeps the pipe open after the exit,
    # the reader would wait for it - and for the deadline of the run - without an end
    await spawned.process.wait()
    await asyncio.sleep(_OUTPUT_DRAIN)
    spawned.stdout.close()
    spawned.stderr.close()


async def _result_seen(
    spawned: _Spawned,
    /,
) -> None:
    # nobody reads the output anymore, the result of an interrupted turn is waited for here
    while line := await spawned.stdout.reader.readline():
        match decode_message(line):
            case WireSuccessResult() | WireErrorResult() | WireMalformedResult():
                return

            case _:
                pass


async def _dispose(
    launch: ClaudeCodeLaunch,
    spawned: _Spawned,
    tasks: Sequence[asyncio.Task[None]],
    input: _Input,  # noqa: A002
    reaper: ProcessReaper,
    stopper: _Stopper,
    handlers: _Handlers,
    /,
) -> None:
    process: asyncio.subprocess.Process = spawned.process
    await stopper.release()
    handlers.cancel()
    await handlers.abandon()
    if process.returncode is None:
        if not stopper.settled:
            # the turn is still running, ended gracefully the session stays resumable
            await reaper.snapshot()
            await input.interrupt()
            with suppress(TimeoutError, ValueError):
                await asyncio.wait_for(_result_seen(spawned), launch.grace)

        await _terminate(process, input, reaper, launch.grace)

    # whatever the process left running, i.e. children of its tools - its group only while it
    # is not reaped, its identifier could be someone else's afterwards, the reaper verifies
    if process.returncode is None:
        signal_group(process, signal.SIGKILL)

    await reaper.kill()
    input.close()
    spawned.stdout.close()
    spawned.stderr.close()
    for task in tasks:
        task.cancel()

    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.to_thread(remove_tree, Path(launch.workspace.launch_directory))
